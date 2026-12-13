"""Derived execution summaries built from normalized JSONL telemetry and manifests."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

SUMMARY_SCHEMA_VERSION = 1


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _nonneg_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    return float(value)


def _parse_iso(timestamp: str | None) -> datetime | None:
    if not isinstance(timestamp, str) or not timestamp:
        return None
    try:
        return datetime.fromisoformat(timestamp)
    except ValueError:
        return None


def _duration_between_ms(start_ts: str | None, end_ts: str | None) -> float | None:
    start_dt = _parse_iso(start_ts)
    end_dt = _parse_iso(end_ts)
    if start_dt is None or end_dt is None:
        return None
    delta = (end_dt - start_dt).total_seconds() * 1000.0
    if delta < 0:
        return None
    return round(delta, 3)


def _executions_root(state_root: str | Path) -> Path:
    return Path(state_root) / "telemetry" / "executions"


def _read_manifest(manifest_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not manifest_path.exists():
        return None, None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, "manifest is not a JSON object"
        return data, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _read_events(events_path: Path, execution_id: str) -> dict[str, Any]:
    """Read, validate, and deduplicate events from events.jsonl without mutating it."""
    if not events_path.exists():
        return {
            "events": [],
            "events_present": False,
            "duplicate_events_skipped": 0,
            "malformed_lines": 0,
            "sequence_gaps": 0,
            "sequence_gap_errors": [],
            "trailing_incomplete_line": False,
            "read_error": None,
        }
    try:
        raw_lines = events_path.read_bytes().splitlines(keepends=True)
    except OSError as exc:
        return {
            "events": [],
            "events_present": True,
            "duplicate_events_skipped": 0,
            "malformed_lines": 0,
            "sequence_gaps": 0,
            "sequence_gap_errors": [],
            "trailing_incomplete_line": False,
            "read_error": f"{type(exc).__name__}: {exc}",
        }

    events: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    seen_seq_seg: set[tuple[int, str | None]] = set()
    duplicates = 0
    malformed = 0
    sequence_gaps = 0
    sequence_gap_errors: list[str] = []
    expected_seq = 1
    trailing_incomplete = False

    for index, line in enumerate(raw_lines):
        final = index == len(raw_lines) - 1
        if not line.endswith((b"\n", b"\r")):
            if final:
                trailing_incomplete = True
                break
            malformed += 1
            continue
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if final:
                trailing_incomplete = True
                break
            malformed += 1
            continue
        if not isinstance(record, dict) or not isinstance(record.get("event_type"), str):
            malformed += 1
            continue
        rec_exec = record.get("execution_id")
        if rec_exec is not None and rec_exec != execution_id:
            malformed += 1
            continue

        event_id = record.get("event_id")
        seq = record.get("sequence_number")
        seg = record.get("segment_id")
        if isinstance(event_id, str) and event_id:
            if event_id in seen_event_ids:
                duplicates += 1
                continue
            seen_event_ids.add(event_id)
        elif isinstance(seq, int) and not isinstance(seq, bool):
            key = (seq, seg if isinstance(seg, str) else None)
            if key in seen_seq_seg:
                duplicates += 1
                continue
            seen_seq_seg.add(key)

        if isinstance(seq, int) and not isinstance(seq, bool):
            if seq != expected_seq:
                sequence_gaps += 1
                sequence_gap_errors.append(f"sequence gap: expected {expected_seq}, got {seq}")
            expected_seq = max(expected_seq + 1, seq + 1)

        events.append(record)

    return {
        "events": events,
        "events_present": True,
        "duplicate_events_skipped": duplicates,
        "malformed_lines": malformed,
        "sequence_gaps": sequence_gaps,
        "sequence_gap_errors": sequence_gap_errors,
        "trailing_incomplete_line": trailing_incomplete,
        "read_error": None,
    }


def _extract_llm_tokens(payload: dict[str, Any]) -> tuple[str, int | None, int | None, int | None, int | None]:
    """Return (provenance, input_tokens, output_tokens, total_tokens, estimated_tokens)."""
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None

    if usage is not None:
        if usage.get("usage_available") is True:
            inp = _nonneg_int(usage.get("input_tokens"))
            out = _nonneg_int(usage.get("output_tokens"))
            tot = _nonneg_int(usage.get("total_tokens"))
            if inp is not None and out is not None:
                return "provider_reported", inp, out, tot if tot is not None else inp + out, None
        est = _nonneg_int(usage.get("estimated_tokens"))
        if est is not None:
            return "estimated", None, None, None, est
        return "unavailable", None, None, None, None

    source = payload.get("token_measurement_source")
    if source == "provider_reported" or payload.get("usage_available") is True:
        inp = _nonneg_int(payload.get("input_tokens"))
        out = _nonneg_int(payload.get("output_tokens"))
        tot = _nonneg_int(payload.get("total_tokens"))
        if inp is not None and out is not None:
            return "provider_reported", inp, out, tot if tot is not None else inp + out, None
        return "unavailable", None, None, None, None

    if source == "estimated":
        est = _nonneg_int(payload.get("estimated_tokens"))
        return "estimated", None, None, None, est

    return "unavailable", None, None, None, None


def _classify_outcome(
    events: list[dict[str, Any]],
    verification_statuses: list[str],
    telemetry_incomplete: bool,
    *,
    diagnostic: str | None = None,
    planning_only_success: bool | None = None,
) -> tuple[str, str, bool | None, str | None]:
    """Return (status, outcome_classification, verified, final_event_status).

    Completion is never inferred from a final event alone; independent
    verification evidence is required.
    """
    if not events:
        return "unknown", "unknown", None, None

    # Identify final execution_completed (prefer round_number is None if present, else last).
    exec_completed = [e for e in events if e.get("event_type") == "execution_completed"]
    terminal_event = next(
        (e for e in reversed(exec_completed) if e.get("round_number") is None),
        exec_completed[-1] if exec_completed else None,
    )
    final_raw = (
        str(terminal_event.get("payload", {}).get("status")).lower()
        if terminal_event and isinstance(terminal_event.get("payload"), dict) and terminal_event["payload"].get("status")
        else None
    )

    verified_count = sum(1 for s in verification_statuses if s == "verified")
    last_verification = verification_statuses[-1] if verification_statuses else None

    if terminal_event is None:
        # Older planning-only diagnostics stored their final result in the
        # manifest before emitting lifecycle events.
        if diagnostic == "planning_only" and isinstance(planning_only_success, bool):
            return (
                ("completed", "planning_only_completed", None, "planning_only")
                if planning_only_success
                else ("failed", "planning_only_failed", None, "planning_only")
            )
        return "interrupted", "interrupted", False if verification_statuses else None, None

    if diagnostic == "planning_only" and final_raw == "planning_only":
        success = terminal_event.get("payload", {}).get("success") is True
        return (
            ("completed", "planning_only_completed", None, final_raw)
            if success else ("failed", "planning_only_failed", None, final_raw)
        )

    if final_raw == "completed":
        if verified_count > 0 and last_verification == "verified":
            return "completed", "verified_completion", True, final_raw
        # Final event claims completed without independent verification evidence.
        return "unknown", "unknown", False, final_raw

    if final_raw == "blocked":
        if verified_count > 0:
            return "partial", "partial_completion", False, final_raw
        return "blocked", "blocked", False, final_raw

    if final_raw == "budget_exhausted":
        if verified_count > 0:
            return "partial", "partial_completion", False, final_raw
        return "budget_exhausted", "budget_exhausted", False, final_raw

    if final_raw == "failed":
        if verified_count > 0:
            return "partial", "partial_completion", False, final_raw
        return "failed", "failed", False, final_raw

    if telemetry_incomplete:
        return "unknown", "unknown", None, final_raw
    return "unknown", "unknown", None, final_raw


def build_execution_summary(state_root: str | Path, execution_id: str) -> dict[str, Any]:
    """Build a normalized, recovery-aware summary dict from persisted telemetry."""
    root = _executions_root(state_root) / execution_id
    manifest, manifest_error = _read_manifest(root / "manifest.json")
    stream = _read_events(root / "events.jsonl", execution_id)
    events: list[dict[str, Any]] = stream["events"]

    errors: list[str] = []
    if manifest is None and manifest_error is None:
        errors.append("manifest: missing manifest.json")
    if manifest_error:
        errors.append(f"manifest: {manifest_error}")
    if not stream["events_present"] and stream["read_error"] is None:
        errors.append("events: missing events.jsonl")
    if stream["read_error"]:
        errors.append(f"events: {stream['read_error']}")
    for gap_err in stream["sequence_gap_errors"]:
        errors.append(gap_err)
    if manifest and isinstance(manifest.get("telemetry_errors"), list):
        for err in manifest["telemetry_errors"]:
            if isinstance(err, str) and err not in errors:
                errors.append(err)

    manifest_incomplete = bool(manifest.get("telemetry_incomplete")) if manifest else False
    incomplete = (
        manifest_incomplete
        or manifest is None
        or manifest_error is not None
        or not stream["events_present"]
        or stream["read_error"] is not None
        or stream["malformed_lines"] > 0
        or stream["sequence_gaps"] > 0
    )

    task_id: str | None = manifest.get("task_id") if manifest else None
    if task_id is None:
        for ev in events:
            if isinstance(ev.get("task_id"), str) and ev["task_id"]:
                task_id = ev["task_id"]
                break

    # Segment aggregation preserving order of appearance.
    segments_by_id: dict[str, dict[str, Any]] = {}
    segment_order: list[str] = []
    round_numbers: set[int] = set()
    round_started_count = 0

    planning_calls = 0
    planning_completed_by_round: dict[int | None, int] = {}
    for item in events:
        if item.get("event_type") == "planning_completed":
            rnum = item.get("round_number")
            if not isinstance(rnum, int) or isinstance(rnum, bool):
                rnum = None
            planning_completed_by_round[rnum] = planning_completed_by_round.get(rnum, 0) + 1
    # Preserve planner-phase counts (including deterministic planners), while
    # using provider invocation events as the fallback for failed initial plans
    # and as the count for replans. A successful initial plan emits both event
    # types, so consume its matching phase event instead of double-counting it.
    planning_calls = sum(planning_completed_by_round.values())
    replan_count = 0
    replan_successes = 0
    replan_failures = 0
    tool_started = 0
    tool_completed = 0
    tool_succeeded = 0
    tool_failed = 0
    verification_statuses: list[str] = []
    recovery_attempts = 0
    recovery_successes = 0
    recovery_failures = 0
    checkpoints_created = 0

    llm_calls = 0
    reported_input = 0
    reported_output = 0
    reported_total = 0
    has_reported_tokens = False
    estimated_total = 0
    has_estimated_tokens = False
    has_unavailable_tokens = False
    llm_duration_ms = 0.0
    has_llm_duration = False

    for ev in events:
        etype = ev.get("event_type")
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        ts = ev.get("timestamp_utc") or ev.get("timestamp")
        seq = ev.get("sequence_number") if isinstance(ev.get("sequence_number"), int) and not isinstance(ev.get("sequence_number"), bool) else None
        seg_id_raw = ev.get("segment_id")
        if isinstance(seg_id_raw, str) and seg_id_raw:
            seg_id = seg_id_raw
        else:
            seg_id = "unknown"
            incomplete = True
            if "missing segment_id on one or more events" not in errors:
                errors.append("missing segment_id on one or more events")
        elapsed = _nonneg_number(ev.get("elapsed_ms"))
        rnum = ev.get("round_number")
        if isinstance(rnum, int) and not isinstance(rnum, bool) and rnum >= 1:
            round_numbers.add(rnum)

        seg = segments_by_id.get(seg_id)
        if seg is None:
            seg = {
                "segment_id": seg_id,
                "first_sequence": seq,
                "last_sequence": seq,
                "event_count": 0,
                "started_at_utc": ts if isinstance(ts, str) else None,
                "ended_at_utc": ts if isinstance(ts, str) else None,
                "duration_ms": elapsed,
                "event_types": [],
                "_seen_types": set(),
            }
            segments_by_id[seg_id] = seg
            segment_order.append(seg_id)
        seg["event_count"] += 1
        if seq is not None:
            if seg["first_sequence"] is None or seq < seg["first_sequence"]:
                seg["first_sequence"] = seq
            if seg["last_sequence"] is None or seq > seg["last_sequence"]:
                seg["last_sequence"] = seq
        if isinstance(ts, str):
            if seg["started_at_utc"] is None:
                seg["started_at_utc"] = ts
            seg["ended_at_utc"] = ts
        if elapsed is not None:
            if seg["duration_ms"] is None or elapsed > seg["duration_ms"]:
                seg["duration_ms"] = elapsed
        if isinstance(etype, str) and etype not in seg["_seen_types"]:
            seg["_seen_types"].add(etype)
            seg["event_types"].append(etype)

        if etype == "round_started":
            round_started_count += 1
        elif etype == "replanning_completed":
            replan_count += 1
            if payload.get("success") is True:
                replan_successes += 1
            else:
                replan_failures += 1
        elif etype == "tool_action_started":
            tool_started += 1
        elif etype == "tool_action_completed":
            tool_completed += 1
            if payload.get("success") is True:
                tool_succeeded += 1
            else:
                tool_failed += 1
        elif etype == "verification_completed":
            vstatus = payload.get("status")
            if isinstance(vstatus, str) and vstatus:
                verification_statuses.append(vstatus)
        elif etype == "recovery_started":
            recovery_attempts += 1
        elif etype == "recovery_completed":
            if payload.get("success") is True:
                recovery_successes += 1
            else:
                recovery_failures += 1
        elif etype == "checkpoint_created":
            checkpoints_created += 1
        elif etype == "llm_invocation_completed":
            llm_calls += 1
            if payload.get("role") in {"planning", "planner"}:
                if payload.get("phase") == "replanning" or payload.get("stage") == "replanning":
                    planning_calls += 1
                else:
                    rnum = ev.get("round_number")
                    if not isinstance(rnum, int) or isinstance(rnum, bool):
                        rnum = None
                    if planning_completed_by_round.get(rnum, 0) > 0:
                        planning_completed_by_round[rnum] -= 1
                    else:
                        planning_calls += 1
            loc_dur = _nonneg_number(payload.get("local_duration_ms"))
            if loc_dur is not None:
                llm_duration_ms += loc_dur
                has_llm_duration = True
            prov, inp, out, tot, est = _extract_llm_tokens(payload)
            if prov == "provider_reported" and inp is not None and out is not None and tot is not None:
                has_reported_tokens = True
                reported_input += inp
                reported_output += out
                reported_total += tot
            elif prov == "estimated":
                has_estimated_tokens = True
                if est is not None:
                    estimated_total += est
            else:
                has_unavailable_tokens = True

    segments = [
        {k: v for k, v in segments_by_id[sid].items() if k != "_seen_types"}
        for sid in segment_order
    ]

    started_at_utc: str | None = None
    for ev in events:
        ts = ev.get("timestamp_utc") or ev.get("timestamp")
        if isinstance(ts, str) and ts:
            started_at_utc = ts
            break

    metadata = manifest.get("metadata") if isinstance(manifest, dict) else None
    diagnostic = metadata.get("diagnostic") if isinstance(metadata, dict) else None
    planning_only_success = metadata.get("request_success") if isinstance(metadata, dict) else None
    status, classification, verified, final_event_status = _classify_outcome(
        events, verification_statuses, incomplete,
        diagnostic=diagnostic if isinstance(diagnostic, str) else None,
        planning_only_success=planning_only_success if isinstance(planning_only_success, bool) else None,
    )

    completed_at_utc: str | None = None
    if status not in {"interrupted", "unknown"} or final_event_status is not None:
        exec_completed = [e for e in events if e.get("event_type") == "execution_completed"]
        if exec_completed:
            ts = exec_completed[-1].get("timestamp_utc") or exec_completed[-1].get("timestamp")
            if isinstance(ts, str) and ts:
                completed_at_utc = ts
        elif diagnostic == "planning_only" and events:
            ts = events[-1].get("timestamp_utc") or events[-1].get("timestamp")
            if isinstance(ts, str) and ts:
                completed_at_utc = ts

    active_execution_duration_ms: float | None = None
    if segments and all(seg["duration_ms"] is not None for seg in segments):
        active_execution_duration_ms = round(sum(seg["duration_ms"] for seg in segments), 3)
    if diagnostic == "planning_only" and has_llm_duration:
        # Legacy diagnostics started the collector after the provider call, so
        # event elapsed time only covered persistence. Include their measured
        # planner invocation duration in the run duration.
        active_execution_duration_ms = max(
            active_execution_duration_ms or 0.0, round(llm_duration_ms, 3),
        )

    elapsed_wall_clock_ms: float | None = None
    if completed_at_utc is not None:
        elapsed_wall_clock_ms = _duration_between_ms(started_at_utc, completed_at_utc)

    inter_segment_downtime_ms: float | None = None
    if len(segments) == 1 and elapsed_wall_clock_ms is not None:
        inter_segment_downtime_ms = 0.0
    elif len(segments) > 1:
        gap_total = 0.0
        gaps_valid = True
        for idx in range(len(segments) - 1):
            gap = _duration_between_ms(segments[idx]["ended_at_utc"], segments[idx + 1]["started_at_utc"])
            if gap is None:
                gaps_valid = False
                break
            gap_total += gap
        if gaps_valid:
            inter_segment_downtime_ms = round(gap_total, 3)

    duration_ms: float | None = active_execution_duration_ms
    duration_source = "locally_measured" if active_execution_duration_ms is not None else "unavailable"

    if has_reported_tokens and has_estimated_tokens:
        token_provenance = "mixed"
    elif has_reported_tokens:
        token_provenance = "provider_reported"
    elif has_estimated_tokens:
        token_provenance = "estimated"
    elif has_unavailable_tokens or llm_calls > 0:
        token_provenance = "unavailable"
    else:
        token_provenance = "unavailable"

    rounds = max(round_started_count, len(round_numbers))

    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "task_id": task_id,
        "execution_id": execution_id,
        "started_at_utc": started_at_utc,
        "completed_at_utc": completed_at_utc,
        "duration_ms": duration_ms,
        "active_execution_duration_ms": active_execution_duration_ms,
        "elapsed_wall_clock_ms": elapsed_wall_clock_ms,
        "inter_segment_downtime_ms": inter_segment_downtime_ms,
        "duration_source": duration_source,
        "status": status,
        "outcome": {
            "classification": classification,
            "verified": verified,
            "final_event_status": final_event_status,
            "verification_statuses": verification_statuses,
        },
        "telemetry": {
            "complete": not incomplete,
            "incomplete": incomplete,
            "errors": errors,
            "event_count": len(events),
            "duplicate_events_skipped": stream["duplicate_events_skipped"],
            "malformed_lines": stream["malformed_lines"],
            "sequence_gaps": stream["sequence_gaps"],
            "trailing_incomplete_line": stream["trailing_incomplete_line"],
            "manifest_present": manifest is not None,
            "events_present": stream["events_present"],
        },
        "segments": segments,
        "activity": {
            "rounds": rounds,
            "planning_calls": planning_calls,
            "replan_count": replan_count,
            "replan_successes": replan_successes,
            "replan_failures": replan_failures,
            "tool_actions_started": tool_started,
            "tool_actions_completed": tool_completed,
            "tool_actions_succeeded": tool_succeeded,
            "tool_actions_failed": tool_failed,
            "verification_attempts": len(verification_statuses),
            "verification_verified": sum(1 for s in verification_statuses if s == "verified"),
            "verification_rejected": sum(1 for s in verification_statuses if s == "rejected"),
            "recovery_attempts": recovery_attempts,
            "recovery_successes": recovery_successes,
            "recovery_failures": recovery_failures,
            "checkpoints_created": checkpoints_created,
        },
        "resource_usage": {
            "llm_calls": llm_calls,
            "provider_reported_input_tokens": reported_input if has_reported_tokens else None,
            "provider_reported_output_tokens": reported_output if has_reported_tokens else None,
            "provider_reported_total_tokens": reported_total if has_reported_tokens else None,
            "estimated_tokens": estimated_total if (has_estimated_tokens and estimated_total > 0) else None,
            "token_provenance": token_provenance,
            "provider_call_duration_ms": round(llm_duration_ms, 3) if has_llm_duration else None,
            "provider_call_duration_source": "locally_measured" if has_llm_duration else "unavailable",
            "total_execution_duration_ms": active_execution_duration_ms,
            "active_execution_duration_ms": active_execution_duration_ms,
            "elapsed_wall_clock_ms": elapsed_wall_clock_ms,
            "tool_actions": tool_completed if tool_completed else tool_started,
        },
    }
    if any(isinstance(event.get("payload"), dict)
           and event["payload"].get("context_mode") == "adaptive" for event in events):
        tiers = [event["payload"].get("adaptive_tier") for event in events
                 if isinstance(event.get("payload"), dict)
                 and event["payload"].get("adaptive_tier") in {0, 1, 2}]
        summary["adaptive_tiers_used"] = sorted(set(tiers))
        summary["adaptive_max_tier"] = max(tiers) if tiers else 0
    return summary


def write_execution_summary(
    state_root: str | Path,
    execution_id: str,
    *,
    summary: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Atomically persist summary.json; never raises or alters agent decisions."""
    root = _executions_root(state_root) / execution_id
    summary_path = root / "summary.json"
    temporary = root / f".summary.{uuid4().hex}.tmp"
    try:
        payload = summary if summary is not None else build_execution_summary(state_root, execution_id)
        root.mkdir(parents=True, exist_ok=True)
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, summary_path)
        return payload, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def get_execution_summary(
    state_root: str | Path,
    execution_id: str,
    *,
    regenerate: bool = False,
) -> dict[str, Any] | None:
    """Retrieve a summary by execution_id, building from persisted events if needed."""
    root = _executions_root(state_root) / execution_id
    if not root.exists():
        return None
    summary_path = root / "summary.json"
    if not regenerate and summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema_version") == SUMMARY_SCHEMA_VERSION:
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return build_execution_summary(state_root, execution_id)


def list_execution_summaries(
    state_root: str | Path,
    *,
    regenerate: bool = False,
) -> list[dict[str, Any]]:
    """List execution summaries under state_root, sorted by start time then execution_id."""
    root = _executions_root(state_root)
    if not root.exists():
        return []
    summaries: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        item = get_execution_summary(state_root, entry.name, regenerate=regenerate)
        if item is not None:
            summaries.append(item)
    summaries.sort(key=lambda item: (item.get("started_at_utc") or "", item.get("execution_id") or ""))
    return summaries


def get_execution_segments(state_root: str | Path, execution_id: str) -> list[dict[str, Any]]:
    """Return ordered segment summaries for an execution, or [] if unavailable."""
    summary = get_execution_summary(state_root, execution_id)
    if summary is None:
        return []
    segments = summary.get("segments")
    return list(segments) if isinstance(segments, list) else []
