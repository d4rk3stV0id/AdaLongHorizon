"""Validate and compare paired SWE-bench trial cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import statistics
from typing import Any, Iterable


_TRIAL_FIELDS = [
    "experiment_id", "treatment", "instance_id", "trial_index", "provider", "llm_model",
    "context_mode",
    "dataset_revision", "base_commit", "git_commit", "git_dirty", "budget_enforcement",
    "run_status", "telemetry_status", "failure_category", "internal_verified", "patch_non_empty",
    "patch_sha256", "official_graded", "official_resolved", "patch_successfully_applied",
    "fail_to_pass_passed", "fail_to_pass_failed", "pass_to_pass_passed", "pass_to_pass_failed",
    "regression_count", "token_provenance", "provider_input_tokens", "provider_output_tokens",
    "provider_total_tokens", "estimated_tokens", "llm_calls", "tool_actions", "rounds",
    "replan_count", "recovery_attempts", "duration_ms", "integrity_warnings",
    "stage_tokens",
]


class ExperimentAnalysisError(ValueError):
    """Raised for unreadable or structurally invalid experiment input."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentAnalysisError(f"could not read JSON from {path}: {exc}") from exc


def _read_optional_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(value, dict):
        return None, "JSON value is not an object"
    return value, None


def _inside(root: Path, relative: Any, fallback: Path) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        return fallback
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        return fallback
    return candidate


def _first_int(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _first_number(*values: Any) -> float | None:
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
            return float(value)
    return None


def _telemetry_summary(trial_dir: Path, expected_task_id: Any) -> tuple[dict[str, Any] | None, str | None]:
    state_root = trial_dir / "agent-state"
    candidates = sorted(state_root.glob("**/summary.json")) if state_root.is_dir() else []
    if not candidates:
        return None, None
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for path in candidates:
        value, error = _read_optional_object(path)
        if value is not None:
            loaded.append((path, value))
    if isinstance(expected_task_id, str):
        matches = [(path, value) for path, value in loaded if value.get("task_id") == expected_task_id]
        if matches:
            return matches[0][1], None
    if len(loaded) == 1:
        return loaded[0][1], None
    if not loaded:
        return None, "telemetry summary files were unreadable"
    return None, "multiple telemetry summaries could not be matched to the run task id"


def _stage_token_attribution(trial_dir: Path) -> dict[str, Any]:
    """Aggregate token usage from invocation events, tolerating legacy M7 records."""
    stages = {name: [] for name in ("planning", "replanning", "execution", "other")}
    roles = {name: [] for name in ("planner", "executor")}
    paths = sorted((trial_dir / "agent-state").glob("**/events.jsonl"))
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict) or event.get("event_type") != "llm_invocation_completed":
                continue
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else event
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else payload
            stage = payload.get("stage") or payload.get("phase")
            role = payload.get("role")
            stage = stage if isinstance(stage, str) else None
            role = role if isinstance(role, str) else None
            if stage not in stages:
                if stage == "planning":
                    pass
                elif stage == "replanning":
                    pass
                elif role in {"planning", "planner"} or usage.get("purpose") == "planning":
                    stage = "replanning" if payload.get("phase") == "replanning" else "planning"
                elif role in {"action", "executor"} or usage.get("purpose") == "action":
                    stage = "execution"
                else:
                    stage = "other"
            input_tokens = _first_int(usage.get("input_tokens"), payload.get("input_tokens"))
            output_tokens = _first_int(usage.get("output_tokens"), payload.get("output_tokens"))
            total = _first_int(usage.get("total_tokens"), payload.get("total_tokens"))
            if total is None and (input_tokens is not None or output_tokens is not None):
                total = (input_tokens or 0) + (output_tokens or 0)
            if total is None:
                total = _first_int(usage.get("estimated_tokens"), payload.get("estimated_tokens"))
            if total is None:
                continue
            record = {"total_tokens": total, "input_tokens": input_tokens, "output_tokens": output_tokens}
            stages[stage].append(record)
            normalized_role = {"planning": "planner", "action": "executor"}.get(role, role)
            if normalized_role in roles:
                roles[normalized_role].append(record)
    def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
        total_values = [row["total_tokens"] for row in records]
        input_values = [row["input_tokens"] for row in records if row["input_tokens"] is not None]
        output_values = [row["output_tokens"] for row in records if row["output_tokens"] is not None]
        return {"calls": len(records), "total_tokens": sum(total_values),
                "mean_tokens": _mean(total_values),
                "input_tokens": sum(input_values) if input_values else None,
                "output_tokens": sum(output_values) if output_values else None}
    return {"stages": {key: aggregate(value) for key, value in stages.items()},
            "roles": {key: aggregate(value) for key, value in roles.items()}}


def _official_record(report: dict[str, Any] | None, instance_id: Any) -> dict[str, Any] | None:
    if not isinstance(report, dict) or not isinstance(instance_id, str):
        return None
    value = report.get(instance_id)
    return value if isinstance(value, dict) else None


def _load_evaluation_reports(evaluation_root: Path) -> dict[str, Any]:
    """Load aggregate and per-instance reports from standard SWE-bench layouts."""
    reports: dict[str, Any] = {}
    # The harness writes one root-level model/run summary in addition to
    # per-instance report.json files. It is sufficient to grade resolution
    # even when an instance has an empty patch and no per-instance report.
    for path in sorted(evaluation_root.glob("*.json")):
        if path.name.lower() == "report.json":
            continue
        try:
            value = _read_json(path)
        except ExperimentAnalysisError:
            continue
        if not isinstance(value, dict):
            continue
        categories = (
            ("resolved_ids", {"resolved": True, "patch_successfully_applied": True}),
            ("unresolved_ids", {"resolved": False}),
            ("error_ids", {"resolved": False}),
            ("empty_patch_ids", {"resolved": False, "patch_successfully_applied": False}),
        )
        for key, record in categories:
            ids = value.get(key)
            if isinstance(ids, list):
                for instance_id in ids:
                    if isinstance(instance_id, str):
                        if instance_id not in reports or key == "empty_patch_ids":
                            reports[instance_id] = dict(record)
    for path in sorted(evaluation_root.rglob("report.json")):
        try:
            value = _read_json(path)
        except ExperimentAnalysisError:
            continue
        if not isinstance(value, dict):
            continue
        if isinstance(value.get("resolved"), bool):
            instance_id = value.get("instance_id")
            if not isinstance(instance_id, str):
                # SWE-bench stores each instance report beneath its instance directory;
                # the model directory may be NTFS-escaped and is deliberately ignored.
                instance_id = path.parent.name
            reports[instance_id] = value
            continue
        for instance_id, record in value.items():
            if isinstance(instance_id, str) and isinstance(record, dict):
                reports[instance_id] = record
    return reports


def _test_count(report: dict[str, Any] | None, suite: str, result: str) -> int | None:
    if report is None:
        return None
    tests = report.get("tests_status")
    statuses = tests.get(suite) if isinstance(tests, dict) else None
    values = statuses.get(result) if isinstance(statuses, dict) else None
    if not isinstance(values, list):
        return None
    return len(values)


def _failure_category(run_status: Any, telemetry: dict[str, Any] | None, official_graded: bool | None) -> str:
    candidates: list[str] = []
    if isinstance(run_status, str):
        candidates.append(run_status.strip().lower().replace(" ", "_"))
    if isinstance(telemetry, dict):
        candidates.extend(str(telemetry.get(key, "")).strip().lower().replace(" ", "_") for key in ("status",))
        outcome = telemetry.get("outcome")
        if isinstance(outcome, dict):
            candidates.append(str(outcome.get("classification", "")).strip().lower().replace(" ", "_"))
    joined = " ".join(candidates)
    if "budget" in joined and ("exhaust" in joined or "budget_exhausted" in joined):
        return "budget_exhausted"
    if "blocked" in joined:
        return "blocked"
    if any(value in joined for value in ("failed", "failure", "error")):
        return "error"
    if any(value in joined for value in ("incomplete", "unavailable")):
        return "incomplete"
    if any(value in joined for value in ("completed", "resolved", "verified_completion")):
        if official_graded is False:
            return "ungraded"
        return "completed"
    if official_graded is False:
        return "ungraded"
    return "incomplete"


def _trial_record(
    root: Path,
    manifest: dict[str, Any],
    entry: Any,
    report: dict[str, Any] | None,
    evaluation_requested: bool,
) -> dict[str, Any]:
    entry = entry if isinstance(entry, dict) else {}
    spec = manifest.get("experiment_spec") if isinstance(manifest.get("experiment_spec"), dict) else {}
    instance_id = entry.get("instance_id")
    trial_index = entry.get("trial_index")
    trial_rel = entry.get("output_dir")
    trial_dir = _inside(root, trial_rel, root)
    run_path = _inside(root, entry.get("run_json"), trial_dir / "run.json")
    run, run_error = _read_optional_object(run_path)
    warnings: list[str] = []
    if run is None:
        warnings.append("run_json_missing" if run_error is None else "run_json_invalid")
    elif run_error:
        warnings.append("run_json_invalid")

    telemetry, telemetry_problem = _telemetry_summary(trial_dir, run.get("agent_task_id") if run else None)
    if telemetry is None:
        warnings.append("telemetry_summary_missing")
        if telemetry_problem:
            warnings.append("telemetry_summary_invalid_or_ambiguous")
    telemetry_meta = telemetry.get("telemetry") if isinstance(telemetry, dict) and isinstance(telemetry.get("telemetry"), dict) else {}
    telemetry_usage = telemetry.get("resource_usage") if isinstance(telemetry, dict) and isinstance(telemetry.get("resource_usage"), dict) else {}
    activity = telemetry.get("activity") if isinstance(telemetry, dict) and isinstance(telemetry.get("activity"), dict) else {}
    stage_tokens = _stage_token_attribution(trial_dir)
    if telemetry is not None:
        if telemetry_meta.get("complete") is False:
            warnings.append("telemetry_incomplete")
        if (_first_int(telemetry_meta.get("sequence_gaps")) or 0) > 0:
            warnings.append("telemetry_sequence_gaps")
        if (_first_int(telemetry_meta.get("malformed_lines")) or 0) > 0:
            warnings.append("telemetry_malformed_lines")

    agent_config = run.get("agent_configuration") if run and isinstance(run.get("agent_configuration"), dict) else {}
    run_status = (run or {}).get("run_status", entry.get("run_status"))
    provider = agent_config.get("provider", spec.get("provider"))
    llm_model = agent_config.get("llm_model", spec.get("llm_model"))
    context_mode = agent_config.get("context_mode", manifest.get("context_mode", spec.get("context_mode", "baseline")))
    dataset_revision = (run or {}).get("dataset_revision", manifest.get("dataset_revision", spec.get("dataset_revision")))
    expected_revision = manifest.get("dataset_revision", spec.get("dataset_revision"))
    if expected_revision is not None and dataset_revision != expected_revision:
        warnings.append("dataset_revision_mismatch")
    git_dirty = (run or {}).get("git_dirty", manifest.get("git_dirty"))
    if git_dirty is True:
        warnings.append("git_dirty")

    token_provenance = telemetry_usage.get("token_provenance", "unavailable")
    if token_provenance != "provider_reported":
        warnings.append("token_provenance_not_provider_reported")

    official = _official_record(report, instance_id) if evaluation_requested else None
    official_resolved = official.get("resolved") if official and isinstance(official.get("resolved"), bool) else None
    official_graded = bool(official is not None and official_resolved is not None) if evaluation_requested else None
    if evaluation_requested and official is None:
        warnings.append("official_report_missing")
    if evaluation_requested and official is not None and official_resolved is None:
        warnings.append("official_report_invalid")

    patch_path = _inside(root, entry.get("model_patch"), trial_dir / "model.patch")
    patch_non_empty = patch_path.is_file() and patch_path.stat().st_size > 0
    patch_sha256 = (run or {}).get("patch_sha256")
    if patch_path.is_file():
        import hashlib
        patch_sha256 = hashlib.sha256(patch_path.read_bytes()).hexdigest()

    telemetry_status = telemetry.get("status") if telemetry is not None else "missing"
    category = _failure_category(run_status, telemetry, official_graded)
    fail_passed = _test_count(official, "FAIL_TO_PASS", "success")
    fail_failed = _test_count(official, "FAIL_TO_PASS", "failure")
    pass_passed = _test_count(official, "PASS_TO_PASS", "success")
    pass_failed = _test_count(official, "PASS_TO_PASS", "failure")

    return {
        "experiment_id": manifest.get("experiment_id", spec.get("experiment_id")),
        "treatment": manifest.get("treatment", spec.get("treatment")),
        "instance_id": instance_id,
        "trial_index": trial_index,
        "provider": provider,
        "llm_model": llm_model,
        "context_mode": context_mode,
        "dataset_revision": dataset_revision,
        "base_commit": (run or {}).get("base_commit"),
        "git_commit": (run or {}).get("git_commit", manifest.get("git_commit")),
        "git_dirty": git_dirty,
        "budget_enforcement": (run or {}).get("budget_enforcement", manifest.get("budget_enforcement")),
        "run_status": run_status or "unknown",
        "telemetry_status": telemetry_status,
        "failure_category": category,
        "internal_verified": ((run or {}).get("internal_verification", {}).get("verified")
                               if isinstance((run or {}).get("internal_verification"), dict) else
                               (telemetry.get("outcome", {}).get("verified") if telemetry and isinstance(telemetry.get("outcome"), dict) else None)),
        "patch_non_empty": bool(patch_non_empty),
        "patch_sha256": patch_sha256,
        "official_graded": official_graded,
        "official_resolved": official_resolved,
        "patch_successfully_applied": official.get("patch_successfully_applied") if official else None,
        "fail_to_pass_passed": fail_passed,
        "fail_to_pass_failed": fail_failed,
        "pass_to_pass_passed": pass_passed,
        "pass_to_pass_failed": pass_failed,
        "regression_count": pass_failed,
        "token_provenance": token_provenance,
        "provider_input_tokens": _first_int(telemetry_usage.get("provider_reported_input_tokens")),
        "provider_output_tokens": _first_int(telemetry_usage.get("provider_reported_output_tokens")),
        "provider_total_tokens": _first_int(telemetry_usage.get("provider_reported_total_tokens")),
        "estimated_tokens": _first_int(telemetry_usage.get("estimated_tokens")),
        "llm_calls": _first_int(telemetry_usage.get("llm_calls")),
        "tool_actions": _first_int(telemetry_usage.get("tool_actions")),
        "rounds": _first_int(activity.get("rounds")),
        "replan_count": _first_int(activity.get("replan_count")),
        "recovery_attempts": _first_int(activity.get("recovery_attempts")),
        "duration_ms": _first_number(telemetry.get("duration_ms") if telemetry else None,
                                      telemetry.get("active_execution_duration_ms") if telemetry else None),
        "stage_tokens": stage_tokens,
        "integrity_warnings": sorted(set(warnings)),
    }


def _audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for record in records:
        for warning in record["integrity_warnings"]:
            counts[warning] = counts.get(warning, 0) + 1
    return {
        "trial_count": len(records),
        "trials_with_warnings": sum(bool(record["integrity_warnings"]) for record in records),
        "warning_count": sum(counts.values()),
        "warning_counts": dict(sorted(counts.items())),
    }


def load_and_validate_experiment(
    experiment_dir: str | Path,
    evaluation_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Join a batch manifest to run, telemetry, patch, and optional harness results."""
    root = Path(experiment_dir).expanduser().resolve()
    manifest_path = root / "experiment_manifest.json"
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("trials"), list):
        raise ExperimentAnalysisError("experiment_manifest.json must contain a trials array")
    eval_root = Path(evaluation_dir).expanduser().resolve() if evaluation_dir is not None else None
    report = _load_evaluation_reports(eval_root) if eval_root is not None and eval_root.is_dir() else None
    records = [
        _trial_record(root, manifest, entry, report, eval_root is not None)
        for entry in manifest["trials"]
    ]
    metadata = {
        "experiment_id": manifest.get("experiment_id", (manifest.get("experiment_spec") or {}).get("experiment_id")
                                      if isinstance(manifest.get("experiment_spec"), dict) else None),
        "treatment": manifest.get("treatment", (manifest.get("experiment_spec") or {}).get("treatment")
                                   if isinstance(manifest.get("experiment_spec"), dict) else None),
        "context_mode": manifest.get("context_mode", (manifest.get("experiment_spec") or {}).get("context_mode", "baseline")
                                    if isinstance(manifest.get("experiment_spec"), dict) else "baseline"),
        "dataset_revision": manifest.get("dataset_revision", (manifest.get("experiment_spec") or {}).get("dataset_revision")
                                          if isinstance(manifest.get("experiment_spec"), dict) else None),
        "git_commit": manifest.get("git_commit"),
        "git_dirty": manifest.get("git_dirty"),
        "budget_enforcement": manifest.get("budget_enforcement"),
        "experiment_dir": str(root),
        "evaluation_dir": str(eval_root) if eval_root is not None else None,
    }
    return {"experiment": metadata, "trials": records, "audit": _audit(records)}


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return round(statistics.mean(items), 6) if items else None


def _median(values: Iterable[float]) -> float | None:
    items = list(values)
    return round(statistics.median(items), 6) if items else None


def _treatment_summary(result: dict[str, Any]) -> dict[str, Any]:
    records = result.get("trials", [])
    graded = [row for row in records if row.get("official_graded") is True]
    resolved = sum(row.get("official_resolved") is True for row in graded)
    internal_known = [row for row in records if isinstance(row.get("internal_verified"), bool)]
    provider_tokens = [row["provider_total_tokens"] for row in records
                       if row.get("token_provenance") == "provider_reported"
                       and isinstance(row.get("provider_total_tokens"), (int, float))]
    runtimes = [row["duration_ms"] for row in records if isinstance(row.get("duration_ms"), (int, float))]
    categories: dict[str, int] = {}
    for row in records:
        category = row.get("failure_category", "unknown")
        categories[category] = categories.get(category, 0) + 1
    stage_aggregates: dict[str, Any] = {}
    role_aggregates: dict[str, Any] = {}
    for section, output in (("stages", stage_aggregates), ("roles", role_aggregates)):
        names = ("planning", "replanning", "execution", "other") if section == "stages" else ("planner", "executor")
        for name in names:
            values = [row.get("stage_tokens", {}).get(section, {}).get(name, {}) for row in records]
            calls = sum(value.get("calls", 0) for value in values)
            total = sum(value.get("total_tokens", 0) for value in values)
            input_values = [value.get("input_tokens") for value in values if isinstance(value.get("input_tokens"), int)]
            output_values = [value.get("output_tokens") for value in values if isinstance(value.get("output_tokens"), int)]
            output[name] = {"calls": calls, "total_tokens": total,
                            "mean_tokens": round(total / calls, 6) if calls else None,
                            "input_tokens": sum(input_values) if input_values else None,
                            "output_tokens": sum(output_values) if output_values else None}
    return {
        "experiment_id": result.get("experiment", {}).get("experiment_id"),
        "treatment": result.get("experiment", {}).get("treatment"),
        "n_total": len(records),
        "n_graded": len(graded),
        "n_resolved": resolved,
        "resolution_rate": round(resolved / len(graded), 6) if graded else None,
        "internal_verified_rate": round(sum(row.get("internal_verified") is True for row in internal_known) / len(records), 6) if records else None,
        "mean_provider_total_tokens": _mean(provider_tokens),
        "median_provider_total_tokens": _median(provider_tokens),
        "n_provider_reported_token_runs": len(provider_tokens),
        "mean_runtime_ms": _mean(runtimes),
        "median_runtime_ms": _median(runtimes),
        "total_regressions": sum(row.get("regression_count") or 0 for row in records),
        "failure_category_counts": dict(sorted(categories.items())),
        "stage_tokens": {"stages": stage_aggregates, "roles": role_aggregates},
    }


def _bootstrap_mean_ci(values: list[float], *, seed: int = 20261208, iterations: int = 2000) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(iterations)]
    means.sort()
    lower = means[int(0.025 * iterations)]
    upper = means[min(iterations - 1, int(0.975 * iterations))]
    return [round(lower, 6), round(upper, 6)]


def compare_experiments(baseline_result: dict[str, Any], optimized_result: dict[str, Any]) -> dict[str, Any]:
    """Aggregate each treatment and compare aligned instance/repeat pairs."""
    baseline = baseline_result.get("trials", [])
    optimized = optimized_result.get("trials", [])
    baseline_by_key = {(row.get("instance_id"), row.get("trial_index", 1)): row for row in baseline}
    optimized_by_key = {(row.get("instance_id"), row.get("trial_index", 1)): row for row in optimized}
    keys = sorted((key for key in baseline_by_key.keys() & optimized_by_key.keys()), key=lambda key: (str(key[0]), str(key[1])))
    both = baseline_only = optimized_only = neither = 0
    paired_graded = 0
    token_reductions: list[float] = []
    token_absolute_savings: list[float] = []
    token_percent_reductions: list[float] = []
    for key in keys:
        base = baseline_by_key[key]
        opt = optimized_by_key[key]
        if base.get("official_graded") is True and opt.get("official_graded") is True:
            paired_graded += 1
            b_resolved = base.get("official_resolved") is True
            o_resolved = opt.get("official_resolved") is True
            if b_resolved and o_resolved:
                both += 1
            elif b_resolved:
                baseline_only += 1
            elif o_resolved:
                optimized_only += 1
            else:
                neither += 1
        b_tokens, o_tokens = base.get("provider_total_tokens"), opt.get("provider_total_tokens")
        if (base.get("token_provenance") == "provider_reported" and opt.get("token_provenance") == "provider_reported"
                and isinstance(b_tokens, (int, float)) and isinstance(o_tokens, (int, float))):
            saving = float(b_tokens - o_tokens)
            token_absolute_savings.append(saving)
            token_reductions.append(float(o_tokens - b_tokens))
            if b_tokens > 0:
                token_percent_reductions.append(100.0 * saving / float(b_tokens))

    n_matched = len(keys)
    resolution_delta = ((optimized_only - baseline_only) / paired_graded) if paired_graded else None
    ci = _bootstrap_mean_ci(token_percent_reductions) if len(token_percent_reductions) >= 2 else None
    warnings: list[str] = []
    if n_matched < 10:
        warnings.append("matched sample size is below 10; statistical generalization is limited")
    all_rows = baseline + optimized
    if any(row.get("token_provenance") != "provider_reported" for row in all_rows):
        warnings.append("non-provider-reported token telemetry is present")
    if any(row.get("official_graded") is not True for row in all_rows):
        warnings.append("ungraded or unavailable official verdicts are present")
    return {
        "baseline": _treatment_summary(baseline_result),
        "optimized": _treatment_summary(optimized_result),
        "paired": {
            "n_matched": n_matched,
            "n_paired_graded": paired_graded,
            "both_resolved": both,
            "baseline_only": baseline_only,
            "optimized_only": optimized_only,
            "neither_resolved": neither,
            "resolution_rate_delta": round(resolution_delta, 6) if resolution_delta is not None else None,
            "n_provider_reported_token_pairs": len(token_absolute_savings),
            "n_token_percent_pairs": len(token_percent_reductions),
            "mean_token_delta_optimized_minus_baseline": _mean(token_reductions),
            "mean_tokens_saved_baseline_minus_optimized": _mean(token_absolute_savings),
            "mean_token_reduction_percent": _mean(token_percent_reductions),
            "token_reduction_percent_95_ci": ci,
            "bootstrap_seed": 20261208 if ci is not None else None,
            "bootstrap_iterations": 2000 if ci is not None else 0,
        },
        "warnings": warnings,
    }


def _claim_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir).expanduser().resolve()
    if path.exists():
        if not path.is_dir():
            raise ExperimentAnalysisError(f"output path is not a directory: {path}")
        if any(path.iterdir()):
            raise ExperimentAnalysisError(f"output directory already contains files: {path}")
    else:
        path.mkdir(parents=True, exist_ok=False)
    return path


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_trials_csv(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_TRIAL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["integrity_warnings"] = json.dumps(row.get("integrity_warnings", []), ensure_ascii=False)
            writer.writerow(row)


def _comparison_markdown(comparison: dict[str, Any]) -> str:
    base = comparison["baseline"]
    opt = comparison["optimized"]
    paired = comparison["paired"]
    lines = [
        "# Paired SWE-bench comparison", "",
        "## Treatment summary", "",
        "| Treatment | Total | Graded | Resolved | Resolution rate | Mean provider tokens | Mean runtime (ms) | Regressions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in (base, opt):
        rate = "n/a" if row["resolution_rate"] is None else f"{row['resolution_rate']:.1%}"
        lines.append(f"| {row.get('treatment') or 'unknown'} | {row['n_total']} | {row['n_graded']} | {row['n_resolved']} | {rate} | {row['mean_provider_total_tokens'] if row['mean_provider_total_tokens'] is not None else 'n/a'} | {row['mean_runtime_ms'] if row['mean_runtime_ms'] is not None else 'n/a'} | {row['total_regressions']} |")
    lines.extend([
        "", "## Stage token attribution", "",
        "| Treatment | Stage | Calls | Total tokens | Mean tokens | Input tokens | Output tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for treatment, row in (("baseline", base), ("optimized", opt)):
        for stage, stats in row.get("stage_tokens", {}).get("stages", {}).items():
            lines.append(f"| {treatment} | {stage} | {stats['calls']} | {stats['total_tokens']} | "
                         f"{stats['mean_tokens'] if stats['mean_tokens'] is not None else 'n/a'} | "
                         f"{stats['input_tokens'] if stats['input_tokens'] is not None else 'n/a'} | "
                         f"{stats['output_tokens'] if stats['output_tokens'] is not None else 'n/a'} |")
    lines.extend([
        "", "## Paired outcomes", "",
        f"Matched pairs: **{paired['n_matched']}**; both resolved: **{paired['both_resolved']}**; baseline only: **{paired['baseline_only']}**; optimized only: **{paired['optimized_only']}**; neither: **{paired['neither_resolved']}**.",
        f"Resolution-rate delta (optimized - baseline): **{paired['resolution_rate_delta'] if paired['resolution_rate_delta'] is not None else 'n/a'}**.",
        f"Mean token reduction: **{paired['mean_token_reduction_percent'] if paired['mean_token_reduction_percent'] is not None else 'n/a'}%**; 95% bootstrap CI: **{paired['token_reduction_percent_95_ci'] or 'n/a'}**.",
        "", "## Warnings", "",
    ])
    lines.extend([f"- {warning}" for warning in comparison["warnings"]] or ["- None"])
    return "\n".join(lines) + "\n"


def _main() -> int:
    parser = argparse.ArgumentParser(description="Validate and compare SWE-bench experiment cohorts.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    summarize = subparsers.add_parser("summarize", help="validate one experiment cohort")
    summarize.add_argument("--experiment", required=True)
    summarize.add_argument("--evaluation")
    summarize.add_argument("--output", required=True)
    compare = subparsers.add_parser("compare", help="compare paired baseline and optimized cohorts")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--optimized", required=True)
    compare.add_argument("--baseline-eval")
    compare.add_argument("--optimized-eval")
    compare.add_argument("--output", required=True)
    args = parser.parse_args()
    output = _claim_output_dir(args.output)
    if args.command == "summarize":
        result = load_and_validate_experiment(args.experiment, args.evaluation)
        _write_json(output / "trials.json", result["trials"])
        _write_trials_csv(output / "trials.csv", result["trials"])
        _write_json(output / "summary.json", {"experiment": result["experiment"], "audit": result["audit"], "treatment": _treatment_summary(result)})
    else:
        baseline = load_and_validate_experiment(args.baseline, args.baseline_eval)
        optimized = load_and_validate_experiment(args.optimized, args.optimized_eval)
        result = compare_experiments(baseline, optimized)
        _write_json(output / "comparison.json", result)
        (output / "comparison.md").write_text(_comparison_markdown(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
