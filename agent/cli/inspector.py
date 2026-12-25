"""Read-only telemetry status and deep execution inspection readers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ..artifacts import default_state_dir
from ..telemetry.summary import (
    SUMMARY_SCHEMA_VERSION,
    _executions_root,
    _extract_llm_tokens,
    _read_events,
    _read_manifest,
    build_execution_summary,
)
from .config_io import ConfigError, resolve_agent_config
from .dashboard import format_verification_badge


class InspectionError(ValueError):
    """Raised when an execution cannot be found or resolved unambiguously."""


def resolve_state_root(
    workspace: str | Path = ".",
    state_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> Path:
    """Resolve the state root directory matching Orchestrator conventions."""
    ws = Path(workspace).resolve()
    if state_dir is not None:
        return (ws / Path(state_dir)).resolve()
    try:
        cfg, _ = resolve_agent_config(ws, config_path=config_path)
        return (ws / Path(cfg.state_dir)).resolve()
    except ConfigError:
        if config_path is not None:
            raise
        return (ws / Path(default_state_dir())).resolve()


def _safe_read_summary(state_root: Path, execution_id: str) -> dict[str, Any]:
    exec_root = _executions_root(state_root) / execution_id
    summary_path = exec_root / "summary.json"
    if summary_path.is_file():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema_version") == SUMMARY_SCHEMA_VERSION:
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return build_execution_summary(state_root, execution_id)


def _compute_token_and_event_details(events: list[dict[str, Any]]) -> dict[str, Any]:
    stages: dict[str, dict[str, Any]] = {
        name: {"calls": 0, "input_tokens": None, "output_tokens": None, "total_tokens": 0}
        for name in ("planning", "replanning", "execution", "other")
    }
    roles: dict[str, dict[str, Any]] = {
        name: {"calls": 0, "input_tokens": None, "output_tokens": None, "total_tokens": 0}
        for name in ("planner", "executor")
    }
    context_mode: str | None = None
    planner_model: str | None = None
    executor_model: str | None = None
    host_test_status: str | None = None
    static_check_passed: bool | None = None
    stop_reason: str | None = None
    error: str | None = None
    ave_count = 0
    tiers: list[int] = []

    for ev in events:
        etype = ev.get("event_type")
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}

        if isinstance(payload.get("context_mode"), str) and context_mode is None:
            context_mode = payload["context_mode"]
        tier = payload.get("adaptive_tier")
        if tier in {0, 1, 2}:
            tiers.append(tier)

        if etype == "action_validation_failed":
            ave_count += 1
        elif etype == "verification_completed":
            if payload.get("host_test_status") is not None:
                host_test_status = str(payload["host_test_status"])
            if isinstance(payload.get("static_check_passed"), bool):
                static_check_passed = payload["static_check_passed"]
        elif etype == "round_completed":
            if payload.get("host_test_status") is not None:
                host_test_status = str(payload["host_test_status"])
            if isinstance(payload.get("static_check_passed"), bool):
                static_check_passed = payload["static_check_passed"]
        elif etype == "budget_exhausted":
            stop_reason = f"budget_exhausted:{payload.get('dimension', 'unknown')}"
        elif etype == "execution_completed":
            if isinstance(payload.get("error"), str) and payload["error"]:
                error = payload["error"]

        if etype == "llm_invocation_completed":
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            stage = payload.get("stage") or payload.get("phase")
            role = payload.get("role")
            stage_str = stage if isinstance(stage, str) else ""
            role_str = role if isinstance(role, str) else ""
            if stage_str not in stages:
                if role_str in {"planning", "planner"} or usage.get("purpose") == "planning":
                    stage_str = "replanning" if payload.get("phase") == "replanning" else "planning"
                elif role_str in {"action", "executor"} or usage.get("purpose") == "action":
                    stage_str = "execution"
                else:
                    stage_str = "other"

            norm_role = {"planning": "planner", "action": "executor"}.get(role_str, role_str)
            model_val = payload.get("model")
            if isinstance(model_val, str) and model_val:
                if norm_role == "planner":
                    planner_model = planner_model or model_val
                elif norm_role == "executor":
                    executor_model = executor_model or model_val

            _, inp, out, tot, est = _extract_llm_tokens(payload)
            added = tot if tot is not None else est

            stages[stage_str]["calls"] += 1
            if added is not None:
                stages[stage_str]["total_tokens"] += added
            if inp is not None:
                stages[stage_str]["input_tokens"] = (stages[stage_str]["input_tokens"] or 0) + inp
            if out is not None:
                stages[stage_str]["output_tokens"] = (stages[stage_str]["output_tokens"] or 0) + out

            if norm_role in roles:
                roles[norm_role]["calls"] += 1
                if added is not None:
                    roles[norm_role]["total_tokens"] += added
                if inp is not None:
                    roles[norm_role]["input_tokens"] = (roles[norm_role]["input_tokens"] or 0) + inp
                if out is not None:
                    roles[norm_role]["output_tokens"] = (roles[norm_role]["output_tokens"] or 0) + out

    return {
        "stages": stages,
        "roles": roles,
        "context_mode": context_mode,
        "planner_model": planner_model,
        "executor_model": executor_model,
        "host_test_status": host_test_status,
        "static_check_passed": static_check_passed,
        "stop_reason": stop_reason,
        "error": error,
        "ave_count": ave_count,
        "adaptive_tiers_used": sorted(set(tiers)),
        "adaptive_max_tier": max(tiers) if tiers else None,
    }


def list_executions(state_root: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """Return read-only execution summary rows sorted most-recent-first."""
    exec_root = _executions_root(state_root)
    if not exec_root.is_dir():
        return []

    rows: list[dict[str, Any]] = []
    for entry in sorted(exec_root.iterdir()):
        if not entry.is_dir():
            continue
        execution_id = entry.name
        try:
            summary = _safe_read_summary(state_root, execution_id)
            manifest, _ = _read_manifest(entry / "manifest.json")
            stream = _read_events(entry / "events.jsonl", execution_id)
            details = _compute_token_and_event_details(stream["events"])
        except Exception:
            continue

        resource = summary.get("resource_usage") if isinstance(summary.get("resource_usage"), dict) else {}
        activity = summary.get("activity") if isinstance(summary.get("activity"), dict) else {}
        outcome = summary.get("outcome") if isinstance(summary.get("outcome"), dict) else {}
        metadata = manifest.get("metadata") if isinstance(manifest, dict) and isinstance(manifest.get("metadata"), dict) else {}

        reported_total = resource.get("provider_reported_total_tokens")
        estimated_total = resource.get("estimated_tokens")
        total_tokens = reported_total if reported_total is not None else estimated_total
        provenance = resource.get("token_provenance") or "unavailable"
        max_tier = summary.get("adaptive_max_tier")
        if max_tier is None:
            max_tier = details["adaptive_max_tier"]

        rows.append({
            "execution_id": execution_id,
            "short_execution_id": execution_id[:12],
            "task_id": summary.get("task_id") or (manifest.get("task_id") if manifest else None),
            "started_at_utc": summary.get("started_at_utc") or (manifest.get("created_at_utc") if manifest else None),
            "completed_at_utc": summary.get("completed_at_utc"),
            "status": summary.get("status") or "unknown",
            "rounds": activity.get("rounds", 0),
            "total_tokens": total_tokens,
            "token_provenance": provenance,
            "max_adaptive_tier": max_tier,
            "duration_ms": summary.get("duration_ms"),
            "internal_verified": outcome.get("verified") is True,
            "host_test_status": details["host_test_status"],
            "ave_count": details["ave_count"],
            "provider": metadata.get("provider"),
            "model": metadata.get("model"),
        })

    rows.sort(
        key=lambda item: (item.get("started_at_utc") or "", item.get("execution_id") or ""),
        reverse=True,
    )
    if limit >= 0:
        return rows[:limit]
    return rows


def find_execution_id(
    state_root: Path,
    execution_id: str | None = None,
    *,
    latest: bool = False,
) -> str:
    """Resolve an execution_id by --latest, exact match, or unique prefix match."""
    exec_root = _executions_root(state_root)
    if latest:
        rows = list_executions(state_root, limit=1)
        if not rows:
            raise InspectionError(f"No executions found under {state_root}")
        return rows[0]["execution_id"]

    if not execution_id or not execution_id.strip():
        raise InspectionError("Specify EXECUTION_ID or pass --latest.")

    target = execution_id.strip()
    if not exec_root.is_dir():
        raise InspectionError(f"Execution '{target}' not found (no telemetry directory at {exec_root})")

    candidates = sorted(entry.name for entry in exec_root.iterdir() if entry.is_dir())
    if target in candidates:
        return target
    matches = [name for name in candidates if name.startswith(target)]
    if not matches:
        raise InspectionError(f"No execution found matching '{target}' under {exec_root}")
    if len(matches) > 1:
        preview = ", ".join(matches[:5])
        raise InspectionError(f"Ambiguous execution prefix '{target}'; matches: {preview}")
    return matches[0]


def _format_event_detail(ev: dict[str, Any]) -> str:
    etype = ev.get("event_type", "")
    payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
    bits: list[str] = []
    if etype == "round_started":
        bits.append(f"pending_reqs={payload.get('pending_requirements')}")
    elif etype == "planning_completed":
        bits.append(f"model={payload.get('model')}")
        if payload.get("adaptive_tier") is not None:
            bits.append(f"tier={payload.get('adaptive_tier')} ({payload.get('adaptive_reason', '')})")
    elif etype == "llm_invocation_completed":
        stage = payload.get("stage") or payload.get("phase") or "-"
        role = payload.get("role") or "-"
        bits.append(f"{role}/{stage}")
        if payload.get("model"):
            bits.append(f"model={payload['model']}")
        _, inp, out, tot, est = _extract_llm_tokens(payload)
        if tot is not None:
            bits.append(f"tokens={tot} (in={inp}, out={out})")
        elif est is not None:
            bits.append(f"est_tokens={est}")
        if payload.get("adaptive_tier") is not None:
            bits.append(f"tier={payload['adaptive_tier']}")
    elif etype in {"tool_action_started", "tool_action_completed"}:
        bits.append(f"action={payload.get('action_type')}")
        if payload.get("step_id"):
            bits.append(f"step={payload['step_id']}")
        if payload.get("path"):
            bits.append(f"path={payload['path']}")
        if "success" in payload:
            bits.append(f"ok={payload['success']}")
    elif etype == "action_validation_failed":
        bits.append(f"step={payload.get('step_id')}")
        if payload.get("error"):
            bits.append(f"err={str(payload['error'])[:80]}")
    elif etype == "replanning_completed":
        bits.append(f"ok={payload.get('success')}")
        if payload.get("version") is not None:
            bits.append(f"v{payload['version']}")
        if payload.get("error"):
            bits.append(f"err={str(payload['error'])[:80]}")
    elif etype == "verification_completed":
        bits.append(f"status={payload.get('status')}")
        bits.append(f"host_test={payload.get('host_test_status')}")
        bits.append(f"static_ok={payload.get('static_check_passed')}")
    elif etype == "round_completed":
        bits.append(f"status={payload.get('status')}")
        bits.append(f"verify={payload.get('verification_result')}")
    elif etype == "budget_exhausted":
        bits.append(f"dim={payload.get('dimension')}")
    elif etype == "execution_completed":
        bits.append(f"status={payload.get('status')}")
        if payload.get("error"):
            bits.append(f"err={str(payload['error'])[:80]}")
    elif payload:
        for key in list(payload)[:3]:
            bits.append(f"{key}={payload[key]}")
    return ", ".join(bits) if bits else "-"


def inspect_execution(
    state_root: Path,
    execution_id: str | None = None,
    *,
    latest: bool = False,
) -> dict[str, Any]:
    """Read and assemble overview, stage/role token attribution, and timeline."""
    resolved_id = find_execution_id(state_root, execution_id, latest=latest)
    exec_root = _executions_root(state_root) / resolved_id
    manifest, manifest_err = _read_manifest(exec_root / "manifest.json")
    stream = _read_events(exec_root / "events.jsonl", resolved_id)
    summary = _safe_read_summary(state_root, resolved_id)
    events: list[dict[str, Any]] = stream["events"]
    details = _compute_token_and_event_details(events)

    metadata = manifest.get("metadata") if isinstance(manifest, dict) and isinstance(manifest.get("metadata"), dict) else {}
    outcome = summary.get("outcome") if isinstance(summary.get("outcome"), dict) else {}
    resource = summary.get("resource_usage") if isinstance(summary.get("resource_usage"), dict) else {}
    telemetry_info = summary.get("telemetry") if isinstance(summary.get("telemetry"), dict) else {}
    activity = summary.get("activity") if isinstance(summary.get("activity"), dict) else {}

    errors = list(telemetry_info.get("errors") or [])
    if manifest_err and f"manifest: {manifest_err}" not in errors:
        errors.append(f"manifest: {manifest_err}")

    internal_verified = outcome.get("verified") is True
    overview = {
        "execution_id": resolved_id,
        "task_id": summary.get("task_id") or (manifest.get("task_id") if manifest else None),
        "status": summary.get("status") or "unknown",
        "classification": outcome.get("classification") or "unknown",
        "started_at_utc": summary.get("started_at_utc"),
        "completed_at_utc": summary.get("completed_at_utc"),
        "duration_ms": summary.get("duration_ms"),
        "rounds": activity.get("rounds", 0),
        "provider": metadata.get("provider"),
        "model": metadata.get("model"),
        "planner_model": details["planner_model"] or metadata.get("model"),
        "executor_model": details["executor_model"] or metadata.get("model"),
        "context_mode": details["context_mode"],
        "adaptive_tiers_used": summary.get("adaptive_tiers_used", details["adaptive_tiers_used"]),
        "adaptive_max_tier": summary.get("adaptive_max_tier", details["adaptive_max_tier"]),
        "internal_verified": internal_verified,
        "host_test_status": details["host_test_status"],
        "static_check_passed": details["static_check_passed"],
        "verification_badge": format_verification_badge(internal_verified, details["host_test_status"]),
        "ave_count": details["ave_count"],
        "replan_count": activity.get("replan_count", 0),
        "stop_reason": details["stop_reason"],
        "error": details["error"],
        "telemetry_complete": bool(telemetry_info.get("complete", False)),
        "telemetry_errors": errors,
    }

    token_attribution = {
        "token_provenance": resource.get("token_provenance") or "unavailable",
        "stages": details["stages"],
        "roles": details["roles"],
        "totals": {
            "llm_calls": resource.get("llm_calls", 0),
            "provider_input_tokens": resource.get("provider_reported_input_tokens"),
            "provider_output_tokens": resource.get("provider_reported_output_tokens"),
            "provider_total_tokens": resource.get("provider_reported_total_tokens"),
            "estimated_tokens": resource.get("estimated_tokens"),
        },
    }

    timeline = [
        {
            "sequence": ev.get("sequence_number"),
            "round": ev.get("round_number"),
            "elapsed_ms": ev.get("elapsed_ms"),
            "event_type": ev.get("event_type"),
            "detail": _format_event_detail(ev),
        }
        for ev in events
    ]

    return {
        "overview": overview,
        "token_attribution": token_attribution,
        "timeline": timeline,
    }


def render_status_table(console: Console, rows: list[dict[str, Any]], state_root: Path) -> None:
    """Render a Rich table of recent executions."""
    if not rows:
        console.print(f"No executions found in {state_root}")
        return

    table = Table(title=f"Executions ({state_root})", box=box.ASCII)
    table.add_column("Exec ID", style="cyan", no_wrap=True)
    table.add_column("Task ID", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Rounds", justify="right")
    table.add_column("Tokens (Source)", justify="right")
    table.add_column("Max Tier", justify="right")
    table.add_column("Duration", justify="right")
    table.add_column("Internal Verified")

    for row in rows:
        tok_val = row.get("total_tokens")
        tok_str = f"{tok_val} ({row['token_provenance']})" if tok_val is not None else f"- ({row['token_provenance']})"
        tier_str = str(row["max_adaptive_tier"]) if row.get("max_adaptive_tier") is not None else "-"
        dur = row.get("duration_ms")
        dur_str = f"{dur:.1f}ms" if isinstance(dur, (int, float)) else "-"
        if row["internal_verified"]:
            ver_str = "True"
        elif row.get("host_test_status") == "env_unavailable":
            ver_str = "False (env_unavailable)"
        else:
            ver_str = "False"

        table.add_row(
            str(row.get("short_execution_id") or "-"),
            str(row.get("task_id") or "-")[:12],
            str(row.get("status") or "unknown"),
            str(row.get("rounds", 0)),
            tok_str,
            tier_str,
            dur_str,
            ver_str,
        )
    console.print(table)


def render_inspection(console: Console, data: dict[str, Any]) -> None:
    """Render Overview panel, Stage/Role Token Attribution table, and Timeline table."""
    ov = data["overview"]
    tok = data["token_attribution"]
    timeline = data["timeline"]

    ov_table = Table(show_header=False, box=box.ASCII, expand=False)
    ov_table.add_column("Field", style="bold cyan", no_wrap=True)
    ov_table.add_column("Value")
    ov_table.add_row("Execution ID", str(ov["execution_id"]))
    ov_table.add_row("Task ID", str(ov.get("task_id") or "-"))
    ov_table.add_row("Status", f"{ov['status']} ({ov['classification']})")
    ov_table.add_row(
        "Provider / Models",
        f"{ov.get('provider') or '-'} | primary={ov.get('model') or '-'} "
        f"| planner={ov.get('planner_model') or '-'} | executor={ov.get('executor_model') or '-'}",
    )
    ov_table.add_row(
        "Context / Adaptive",
        f"{ov.get('context_mode') or '-'} | tiers={ov.get('adaptive_tiers_used') or []} "
        f"(max={ov.get('adaptive_max_tier') if ov.get('adaptive_max_tier') is not None else '-'})",
    )
    ov_table.add_row("Verification", str(ov["verification_badge"]))
    ov_table.add_row("Static Check", str(ov.get("static_check_passed")))
    ov_table.add_row("Rounds / Replans / AVEs", f"{ov.get('rounds', 0)} / {ov.get('replan_count', 0)} / {ov.get('ave_count', 0)}")
    dur = ov.get("duration_ms")
    ov_table.add_row("Duration", f"{dur:.1f}ms" if isinstance(dur, (int, float)) else "-")
    if ov.get("stop_reason"):
        ov_table.add_row("Stop Reason", str(ov["stop_reason"]))
    if ov.get("error"):
        ov_table.add_row("Error", str(ov["error"]))
    if ov.get("telemetry_errors"):
        ov_table.add_row("Telemetry Warnings", "; ".join(ov["telemetry_errors"]))

    console.print(Panel(ov_table, title="Execution Overview", border_style="blue", box=box.ASCII))

    tok_table = Table(
        title=f"Stage & Role Token Attribution (source={tok['token_provenance']})",
        box=box.ASCII,
    )
    tok_table.add_column("Scope", style="bold")
    tok_table.add_column("Calls", justify="right")
    tok_table.add_column("Input", justify="right")
    tok_table.add_column("Output", justify="right")
    tok_table.add_column("Total", justify="right")

    for stage_name in ("planning", "replanning", "execution", "other"):
        s = tok["stages"][stage_name]
        if s["calls"] == 0 and stage_name == "other":
            continue
        tok_table.add_row(
            f"stage:{stage_name}",
            str(s["calls"]),
            str(s["input_tokens"]) if s["input_tokens"] is not None else "-",
            str(s["output_tokens"]) if s["output_tokens"] is not None else "-",
            str(s["total_tokens"]),
        )
    for role_name in ("planner", "executor"):
        r = tok["roles"][role_name]
        tok_table.add_row(
            f"role:{role_name}",
            str(r["calls"]),
            str(r["input_tokens"]) if r["input_tokens"] is not None else "-",
            str(r["output_tokens"]) if r["output_tokens"] is not None else "-",
            str(r["total_tokens"]),
        )
    totals = tok["totals"]
    tot_display = (
        totals["provider_total_tokens"]
        if totals["provider_total_tokens"] is not None
        else (f"~{totals['estimated_tokens']}" if totals["estimated_tokens"] is not None else "-")
    )
    tok_table.add_row(
        "TOTAL",
        str(totals["llm_calls"]),
        str(totals["provider_input_tokens"]) if totals["provider_input_tokens"] is not None else "-",
        str(totals["provider_output_tokens"]) if totals["provider_output_tokens"] is not None else "-",
        str(tot_display),
    )
    console.print(tok_table)

    ev_table = Table(title="Round & Event Timeline", box=box.ASCII)
    ev_table.add_column("Seq", justify="right", no_wrap=True)
    ev_table.add_column("Round", justify="right", no_wrap=True)
    ev_table.add_column("Elapsed", justify="right", no_wrap=True)
    ev_table.add_column("Event", style="cyan", no_wrap=True)
    ev_table.add_column("Detail")

    if not timeline:
        ev_table.add_row("-", "-", "-", "(no events)", "-")
    else:
        for item in timeline:
            el = item.get("elapsed_ms")
            ev_table.add_row(
                str(item["sequence"]) if item["sequence"] is not None else "-",
                str(item["round"]) if item["round"] is not None else "-",
                f"{el:.1f}ms" if isinstance(el, (int, float)) else "-",
                str(item["event_type"]),
                str(item["detail"]),
            )
    console.print(ev_table)
