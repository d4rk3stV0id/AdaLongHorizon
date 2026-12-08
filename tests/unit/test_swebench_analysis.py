"""Offline validation and paired cohort aggregation tests."""

import csv
import json
from pathlib import Path
import sys

import pytest

from agent.benchmarks import analysis


REVISION = "pinned-data-revision"


def _write_experiment(root: Path, treatment: str, trials: list[dict], *, dirty=False, context_mode="baseline") -> Path:
    entries = []
    for index, trial in enumerate(trials, start=1):
        instance_id = trial["instance_id"]
        trial_index = trial.get("trial_index", 1)
        relative = Path("trials") / instance_id / f"trial_{trial_index}"
        trial_dir = root / relative
        trial_dir.mkdir(parents=True, exist_ok=True)
        run = {
            "instance_id": instance_id,
            "run_status": trial.get("run_status", "completed"),
            "dataset_revision": trial.get("run_revision", REVISION),
            "base_commit": "b" * 40,
            "git_commit": "c" * 40,
            "git_dirty": trial.get("git_dirty", dirty),
            "budget_enforcement": "post_call_soft_cap",
            "agent_configuration": {"provider": "ollama", "llm_model": "mock-model", "context_mode": context_mode},
            "agent_task_id": f"task-{instance_id}-{trial_index}",
            "internal_verification": {"verified": trial.get("internal_verified", False)},
        }
        (trial_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
        (trial_dir / "model.patch").write_text(trial.get("patch", "diff --git a/a b/a\n"), encoding="utf-8")
        if trial.get("summary", True):
            execution = trial_dir / "agent-state" / "instance" / "telemetry" / "executions" / "exec-1"
            execution.mkdir(parents=True)
            summary = {
                "task_id": f"task-{instance_id}-{trial_index}",
                "status": trial.get("telemetry_status", "completed"),
                "outcome": {"classification": "verified_completion", "verified": True},
                "telemetry": {
                    "complete": trial.get("telemetry_complete", True),
                    "sequence_gaps": trial.get("sequence_gaps", 0),
                    "malformed_lines": trial.get("malformed_lines", 0),
                },
                "resource_usage": {
                    "token_provenance": trial.get("token_provenance", "provider_reported"),
                    "provider_reported_input_tokens": trial.get("input_tokens", 40),
                    "provider_reported_output_tokens": trial.get("output_tokens", 60),
                    "provider_reported_total_tokens": trial.get("tokens", 100),
                    "estimated_tokens": trial.get("estimated_tokens"),
                    "llm_calls": 4,
                    "tool_actions": 3,
                },
                "activity": {"rounds": 2, "replan_count": 1, "recovery_attempts": 0},
                "duration_ms": trial.get("duration_ms", 500),
            }
            (execution / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        entries.append({
            "instance_id": instance_id,
            "trial_index": trial_index,
            "output_dir": relative.as_posix(),
            "run_json": (relative / "run.json").as_posix(),
            "model_patch": (relative / "model.patch").as_posix(),
            "predictions_jsonl": (relative / "predictions.jsonl").as_posix(),
            "run_status": trial.get("run_status", "completed"),
        })
    manifest = {
        "experiment_id": f"exp-{treatment}",
        "treatment": treatment,
        "context_mode": context_mode,
        "dataset_revision": REVISION,
        "git_commit": "c" * 40,
        "git_dirty": dirty,
        "budget_enforcement": "post_call_soft_cap",
        "experiment_spec": {
            "experiment_id": f"exp-{treatment}",
            "treatment": treatment,
            "provider": "ollama",
            "llm_model": "mock-model",
            "context_mode": context_mode,
            "dataset_revision": REVISION,
        },
        "trials": entries,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "experiment_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _write_report(root: Path, values: dict[str, dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps(values), encoding="utf-8")
    return root


def _verdict(resolved, *, regressions=0, patch_applied=True):
    return {
        "resolved": resolved,
        "patch_successfully_applied": patch_applied,
        "tests_status": {
            "FAIL_TO_PASS": {"success": ["test_fix"], "failure": []},
            "PASS_TO_PASS": {"success": ["test_old"], "failure": [f"test_regression_{i}" for i in range(regressions)]},
        },
        # A gold patch field must never be copied into normalized output.
        "patch": "GOLD PATCH MUST NOT LEAK",
    }


def test_join_keeps_internal_and_official_verdicts_separate(tmp_path):
    experiment = _write_experiment(tmp_path / "exp", "baseline", [
        {"instance_id": "org__repo-1", "internal_verified": False},
    ])
    evaluation = _write_report(tmp_path / "eval", {"org__repo-1": _verdict(True, regressions=2)})

    result = analysis.load_and_validate_experiment(experiment, evaluation)
    row = result["trials"][0]
    assert row["internal_verified"] is False
    assert row["context_mode"] == "baseline"
    assert row["official_graded"] is True
    assert row["official_resolved"] is True
    assert row["patch_successfully_applied"] is True
    assert row["fail_to_pass_passed"] == 1
    assert row["pass_to_pass_failed"] == row["regression_count"] == 2
    assert row["provider_total_tokens"] == 100
    assert row["duration_ms"] == 500
    assert "GOLD PATCH" not in json.dumps(result)


def test_reports_compact_context_mode_in_trial_and_experiment_metadata(tmp_path):
    experiment = _write_experiment(tmp_path / "exp", "compact-test", [
        {"instance_id": "org__repo-compact"},
    ], context_mode="compact")
    result = analysis.load_and_validate_experiment(experiment)
    assert result["experiment"]["context_mode"] == "compact"
    assert result["trials"][0]["context_mode"] == "compact"


def test_discovers_nested_instance_report_under_escaped_model_directory(tmp_path):
    experiment = _write_experiment(tmp_path / "exp", "baseline", [
        {"instance_id": "org__repo-1"},
    ])
    evaluation = tmp_path / "eval"
    report_dir = (evaluation / "logs" / "run_evaluation" / "run-42"
                  / "gemini\uf03agemini-3.6-flash" / "org__repo-1")
    report_dir.mkdir(parents=True)
    (report_dir / "report.json").write_text(json.dumps(_verdict(True)), encoding="utf-8")

    result = analysis.load_and_validate_experiment(experiment, evaluation)
    row = result["trials"][0]
    assert row["official_graded"] is True
    assert row["official_resolved"] is True


def test_top_level_empty_patch_summary_marks_trials_graded_and_unresolved(tmp_path):
    experiment = _write_experiment(tmp_path / "exp", "ollama-check-01-baseline", [
        {"instance_id": "astropy__astropy-14309"},
        {"instance_id": "sympy__sympy-20590"},
    ])
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    (evaluation / "ollama__qwen3__8b.ollama-check-01-baseline.json").write_text(json.dumps({
        "resolved_ids": [],
        "unresolved_ids": [],
        "empty_patch_ids": ["astropy__astropy-14309", "sympy__sympy-20590"],
        "error_ids": [],
    }), encoding="utf-8")

    result = analysis.load_and_validate_experiment(experiment, evaluation)
    assert all(row["official_graded"] is True for row in result["trials"])
    assert all(row["official_resolved"] is False for row in result["trials"])
    assert all(row["patch_successfully_applied"] is False for row in result["trials"])
    assert all("official_report_missing" not in row["integrity_warnings"] for row in result["trials"])
    assert analysis._treatment_summary(result)["resolution_rate"] == 0.0


def test_per_instance_report_overrides_top_level_summary(tmp_path):
    experiment = _write_experiment(tmp_path / "exp", "precedence", [
        {"instance_id": "org__repo-1"},
    ])
    evaluation = tmp_path / "eval"
    aggregate = {"resolved_ids": [], "unresolved_ids": [], "empty_patch_ids": ["org__repo-1"], "error_ids": []}
    evaluation.mkdir()
    (evaluation / "model.run.json").write_text(json.dumps(aggregate), encoding="utf-8")
    report_dir = evaluation / "logs" / "run_evaluation" / "run-1" / "model" / "org__repo-1"
    report_dir.mkdir(parents=True)
    (report_dir / "report.json").write_text(json.dumps(_verdict(True)), encoding="utf-8")

    row = analysis.load_and_validate_experiment(experiment, evaluation)["trials"][0]
    assert row["official_resolved"] is True
    assert row["patch_successfully_applied"] is True


def test_preserves_error_budget_and_ungraded_trials_with_integrity_warnings(tmp_path):
    experiment = _write_experiment(tmp_path / "exp", "optimized", [
        {"instance_id": "org__repo-1", "run_status": "error", "summary": False, "git_dirty": True},
        {"instance_id": "org__repo-2", "run_status": "budget_exhausted", "token_provenance": "estimated",
         "telemetry_complete": False, "sequence_gaps": 2, "malformed_lines": 1,
         "run_revision": "different-revision"},
        {"instance_id": "org__repo-3", "run_status": "completed"},
    ])
    # Evaluation exists but omits repo-1 and repo-3: both must remain ungraded.
    evaluation = _write_report(tmp_path / "eval", {"org__repo-2": _verdict(False)})

    result = analysis.load_and_validate_experiment(experiment, evaluation)
    rows = result["trials"]
    assert len(rows) == 3
    assert [row["failure_category"] for row in rows] == ["error", "budget_exhausted", "ungraded"]
    assert "telemetry_summary_missing" in rows[0]["integrity_warnings"]
    assert "git_dirty" in rows[0]["integrity_warnings"]
    for warning in ("telemetry_incomplete", "telemetry_sequence_gaps", "telemetry_malformed_lines",
                    "token_provenance_not_provider_reported", "dataset_revision_mismatch"):
        assert warning in rows[1]["integrity_warnings"]
    assert "official_report_missing" in rows[0]["integrity_warnings"]
    assert rows[2]["official_graded"] is False
    assert result["audit"]["trial_count"] == 3
    assert result["audit"]["trials_with_warnings"] == 3


def test_paired_comparison_counts_deltas_regressions_and_bootstrap_deterministically(tmp_path):
    cases = [
        ("org__repo-1", True, True),
        ("org__repo-2", True, False),
        ("org__repo-3", False, True),
        ("org__repo-4", False, False),
    ]
    baseline_rows, optimized_rows = [], []
    baseline_report, optimized_report = {}, {}
    for instance_id, baseline_resolved, optimized_resolved in cases:
        baseline_rows.append({"instance_id": instance_id, "tokens": 100, "duration_ms": 700})
        optimized_rows.append({"instance_id": instance_id, "tokens": 80, "duration_ms": 600})
        baseline_report[instance_id] = _verdict(baseline_resolved, regressions=1)
        optimized_report[instance_id] = _verdict(optimized_resolved, regressions=2)
    baseline_dir = _write_experiment(tmp_path / "base", "baseline", baseline_rows)
    optimized_dir = _write_experiment(tmp_path / "opt", "optimized", optimized_rows)
    baseline_eval = _write_report(tmp_path / "base-eval", baseline_report)
    optimized_eval = _write_report(tmp_path / "opt-eval", optimized_report)

    baseline = analysis.load_and_validate_experiment(baseline_dir, baseline_eval)
    optimized = analysis.load_and_validate_experiment(optimized_dir, optimized_eval)
    result = analysis.compare_experiments(baseline, optimized)
    paired = result["paired"]
    assert (paired["both_resolved"], paired["baseline_only"], paired["optimized_only"], paired["neither_resolved"]) == (1, 1, 1, 1)
    assert paired["resolution_rate_delta"] == 0
    assert paired["mean_tokens_saved_baseline_minus_optimized"] == 20
    assert paired["mean_token_reduction_percent"] == 20
    assert paired["token_reduction_percent_95_ci"] == analysis.compare_experiments(baseline, optimized)["paired"]["token_reduction_percent_95_ci"]
    assert result["baseline"]["total_regressions"] == 4
    assert result["optimized"]["total_regressions"] == 8


def test_cli_writes_all_artifacts_and_refuses_existing_output(tmp_path, monkeypatch):
    baseline = _write_experiment(tmp_path / "baseline", "baseline", [{"instance_id": "org__repo-1"}])
    optimized = _write_experiment(tmp_path / "optimized", "optimized", [{"instance_id": "org__repo-1"}])
    baseline_eval = _write_report(tmp_path / "baseline-eval", {"org__repo-1": _verdict(True)})
    optimized_eval = _write_report(tmp_path / "optimized-eval", {"org__repo-1": _verdict(False)})

    summarize_out = tmp_path / "summary-out"
    monkeypatch.setattr(sys, "argv", ["analysis", "summarize", "--experiment", str(baseline),
                                       "--evaluation", str(baseline_eval), "--output", str(summarize_out)])
    assert analysis._main() == 0
    records = json.loads((summarize_out / "trials.json").read_text(encoding="utf-8"))
    assert len(records) == 1
    with (summarize_out / "trials.csv").open(newline="", encoding="utf-8") as stream:
        assert next(csv.DictReader(stream))["instance_id"] == "org__repo-1"
    assert json.loads((summarize_out / "summary.json").read_text(encoding="utf-8"))["audit"]["trial_count"] == 1

    compare_out = tmp_path / "compare-out"
    monkeypatch.setattr(sys, "argv", ["analysis", "compare", "--baseline", str(baseline), "--optimized", str(optimized),
                                       "--baseline-eval", str(baseline_eval), "--optimized-eval", str(optimized_eval),
                                       "--output", str(compare_out)])
    assert analysis._main() == 0
    assert json.loads((compare_out / "comparison.json").read_text(encoding="utf-8"))["paired"]["n_matched"] == 1
    assert "Paired outcomes" in (compare_out / "comparison.md").read_text(encoding="utf-8")
    markdown = (compare_out / "comparison.md").read_text(encoding="utf-8")
    assert "Resolution-rate delta (optimized - baseline)" in markdown
    assert "−" not in markdown

    with pytest.raises(analysis.ExperimentAnalysisError, match="already contains files"):
        analysis._claim_output_dir(compare_out)
