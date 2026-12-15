"""Offline unit tests for Milestone C (`agent.cli`) and TelemetryCollector callback hooks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent.benchmarks import analysis, trials
from agent.cli import app
from agent.cli.config_io import (
    PRESETS,
    ConfigError,
    resolve_agent_config,
    write_config_toml,
)
from agent.models import AgentConfig, IssueSpec, RunEvent, ToolResult
from agent.orchestrator import Orchestrator
from agent.telemetry.collector import TelemetryCollector
from agent.tools.repository import RepositoryAdapter

runner = CliRunner()


def _init_git_repo(root: Path, *, with_passing_test: bool) -> Path:
    (root / "src").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    if with_passing_test:
        (root / "tests" / "test_smoke.py").write_text(
            "def test_smoke():\n    assert True\n", encoding="utf-8"
        )
    (root / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n"
        "testpaths = ['tests']\n"
        "pythonpath = ['.']\n"
        "addopts = '-p no:cacheprovider --basetemp=.pytest_tmp'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "cli-test@test.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "CLI Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "--", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=root, check=True)
    return root


# ---------------------------------------------------------------------------
# 1. TelemetryCollector & Orchestrator on_event hook
# ---------------------------------------------------------------------------

def test_telemetry_collector_on_event_receives_events_and_isolates_errors(tmp_path: Path):
    received: list[RunEvent] = []

    def flaky_callback(event: RunEvent) -> None:
        received.append(event)
        if event.event_type == "round_started":
            raise RuntimeError("boom inside UI callback")

    collector = TelemetryCollector(
        tmp_path, "task-cb-1", execution_id="exec-cb-1", on_event=flaky_callback
    )
    ev1 = collector.emit("execution_started", {"provider": "deterministic"})
    ev2 = collector.emit("round_started", {"pending_requirements": 1}, round_number=1)
    ev3 = collector.emit("execution_completed", {"status": "COMPLETED"}, round_number=1)

    assert ev1 is not None and ev2 is not None and ev3 is not None
    assert [e.event_type for e in received] == [
        "execution_started",
        "round_started",
        "execution_completed",
    ]
    assert [e.sequence_number for e in received] == [1, 2, 3]
    assert collector.incomplete is False
    assert collector.errors == []

    persisted_lines = collector.path.read_text(encoding="utf-8").splitlines()
    assert len(persisted_lines) == 3
    assert [json.loads(line)["event_type"] for line in persisted_lines] == [
        "execution_started",
        "round_started",
        "execution_completed",
    ]


def test_orchestrator_run_persistent_forwards_on_event(tmp_path: Path):
    repo_root = _init_git_repo(tmp_path, with_passing_test=True)
    events: list[RunEvent] = []

    cfg = AgentConfig(
        workspace=str(repo_root),
        state_dir=str(repo_root / ".agent-state"),
        provider="deterministic",
    )
    orch = Orchestrator(cfg, on_event=events.append)
    issue = IssueSpec(
        title="Add multiply function",
        description="Add a multiply(a, b) function and unit test.",
        acceptance_criteria=["multiply function works"],
    )
    progress, _ = orch.run_persistent(issue)
    assert progress.status.value == "completed"
    types = [e.event_type for e in events]
    assert "execution_started" in types
    assert "round_started" in types
    assert "planning_completed" in types
    assert "verification_completed" in types
    assert "round_completed" in types
    assert "execution_completed" in types


# ---------------------------------------------------------------------------
# 2. config_io: TOML round-trip, presets, 4-layer precedence & redaction
# ---------------------------------------------------------------------------

def test_toml_write_no_bom_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ADA_AGENT_STATE_DIR", raising=False)
    monkeypatch.delenv("ADA_AGENT_PROVIDER", raising=False)

    toml_path = tmp_path / "ada.toml"
    write_config_toml(
        toml_path,
        {
            "provider": "gemini",
            "llm_model": "gemini-3.5-flash-lite",
            "context_mode": "adaptive",
            "planner_thinking": "low",
            "executor_thinking": "high",
            "max_token_estimate": 55000,
            "max_rounds": 5,
            "max_replans": 1,
            "temperature": 0.1,
        },
    )
    raw = toml_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")

    cfg, prov = resolve_agent_config(tmp_path, config_path=toml_path)
    assert cfg.provider == "gemini"
    assert cfg.llm_model == "gemini-3.5-flash-lite"
    assert cfg.context_mode == "adaptive"
    assert cfg.planner_thinking == "low"
    assert cfg.executor_thinking == "high"
    assert cfg.max_token_estimate == 55000
    assert cfg.max_rounds == 5
    assert cfg.max_replans == 1
    assert cfg.temperature == 0.1
    assert prov["provider"] == "file"
    assert prov["context_mode"] == "file"
    assert prov["max_safe_retries"] == "default"


@pytest.mark.parametrize("preset_name", list(PRESETS.keys()))
def test_all_named_presets_resolve_cleanly(tmp_path: Path, preset_name: str):
    cfg, prov = resolve_agent_config(tmp_path, preset=preset_name)
    for key, expected in PRESETS[preset_name].items():
        assert getattr(cfg, key) == expected
        assert prov[key] == "cli"


def test_config_precedence_cli_over_env_over_file_over_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("ADA_AGENT_STATE_DIR", raising=False)
    (tmp_path / "ada.toml").write_text(
        'provider = "ollama"\n'
        'llm_model = "qwen3:8b"\n'
        'context_mode = "compact"\n'
        "max_rounds = 9\n"
        "max_token_estimate = 40000\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ADA_AGENT_MAX_ROUNDS", "7")
    monkeypatch.setenv("ADA_CONTEXT_MODE", "adaptive")

    cfg, prov = resolve_agent_config(
        tmp_path,
        cli_overrides={"max_rounds": 4, "max_replans": 1},
    )
    assert cfg.max_rounds == 4 and prov["max_rounds"] == "cli"
    assert cfg.max_replans == 1 and prov["max_replans"] == "cli"
    assert cfg.context_mode == "adaptive" and prov["context_mode"] == "env"
    assert cfg.max_token_estimate == 40000 and prov["max_token_estimate"] == "file"
    assert cfg.no_progress_threshold == 2 and prov["no_progress_threshold"] == "default"


def test_invalid_configs_are_rejected(tmp_path: Path):
    missing_res = runner.invoke(
        app, ["config", "validate", "--workspace", str(tmp_path), "--config", str(tmp_path / "nope.toml")]
    )
    assert missing_res.exit_code == 1

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text('unknown_key = "oops"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown config field"):
        resolve_agent_config(tmp_path, config_path=bad_toml)

    bad_mode = tmp_path / "bad_mode.toml"
    bad_mode.write_text('context_mode = "aggressive"\n', encoding="utf-8")
    res_mode = runner.invoke(
        app, ["config", "validate", "--workspace", str(tmp_path), "--config", str(bad_mode)]
    )
    assert res_mode.exit_code == 1

    bad_budget = tmp_path / "bad_budget.toml"
    bad_budget.write_text("max_rounds = 0\n", encoding="utf-8")
    res_budget = runner.invoke(
        app, ["config", "validate", "--workspace", str(tmp_path), "--config", str(bad_budget)]
    )
    assert res_budget.exit_code == 1


def test_gemini_api_key_is_never_printed_in_config_show_or_validate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    secret = "secret-canary-key-999"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("ADA_AGENT_PROVIDER", "gemini")

    res_table = runner.invoke(app, ["config", "show", "--workspace", str(tmp_path)])
    assert res_table.exit_code == 0
    assert secret not in res_table.stdout
    assert "set" in res_table.stdout

    res_json = runner.invoke(app, ["config", "show", "--workspace", str(tmp_path), "--json"])
    assert res_json.exit_code == 0
    assert secret not in res_json.stdout
    parsed = json.loads(res_json.stdout)
    assert parsed["environment"]["gemini_api_key"] == "set"

    res_val = runner.invoke(app, ["config", "validate", "--workspace", str(tmp_path)])
    assert res_val.exit_code == 0
    assert secret not in res_val.stdout


# ---------------------------------------------------------------------------
# 3. config wizard interactive flow
# ---------------------------------------------------------------------------

def test_config_wizard_generates_valid_utf8_toml_without_bom(tmp_path: Path):
    out_toml = tmp_path / "ada.toml"
    # Prompts for preset="compact-ll" (gemini):
    # 1. preset -> compact-ll
    # 2. provider -> gemini
    # 3. primary llm_model -> gemini-3.5-flash-lite
    # 4. default gemini thinking -> medium
    # 5. configure separate roles? -> y
    # 6. planner model -> ""
    # 7. executor model -> ""
    # 8. planner thinking -> low
    # 9. executor thinking -> high
    # 10. context mode -> compact
    # 11. max token estimate -> 60000
    # 12. max rounds -> 6
    # 13. max replans -> 2
    # 14. write file? -> y
    wizard_input = "\n".join([
        "compact-ll",
        "gemini",
        "gemini-3.5-flash-lite",
        "medium",
        "y",
        "",
        "",
        "low",
        "high",
        "compact",
        "60000",
        "6",
        "2",
        "y",
    ]) + "\n"

    res = runner.invoke(
        app,
        ["config", "wizard", "--workspace", str(tmp_path), "--output", str(out_toml)],
        input=wizard_input,
    )
    assert res.exit_code == 0, res.stdout
    assert out_toml.is_file()
    assert not out_toml.read_bytes().startswith(b"\xef\xbb\xbf")

    val_res = runner.invoke(
        app,
        ["config", "validate", "--workspace", str(tmp_path), "--config", str(out_toml), "--json"],
    )
    assert val_res.exit_code == 0, val_res.stdout
    assert json.loads(val_res.stdout)["valid"] is True

    cfg, _ = resolve_agent_config(tmp_path, config_path=out_toml)
    assert cfg.provider == "gemini"
    assert cfg.planner_thinking == "low"
    assert cfg.executor_thinking == "high"


# ---------------------------------------------------------------------------
# 4. run command & LiveRunDashboard
# ---------------------------------------------------------------------------

def test_run_dry_run_resolves_preset_and_cli_overrides_without_executing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def explode(*args, **kwargs):
        raise AssertionError("Orchestrator should not be constructed during --dry-run")

    monkeypatch.setattr(sys.modules["agent.cli.app"], "Orchestrator", explode)
    res = runner.invoke(
        app,
        [
            "run",
            "Dry run test objective",
            "--workspace",
            str(tmp_path),
            "--preset",
            "compact-ll",
            "--max-tokens",
            "45000",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert payload["config"]["provider"] == "gemini"
    assert payload["config"]["llm_model"] == "gemini-3.5-flash-lite"
    assert payload["config"]["max_token_estimate"] == 45000
    assert payload["provenance"]["max_token_estimate"] == "cli"


def test_run_deterministic_offline_passes_and_verifies(tmp_path: Path):
    repo_root = _init_git_repo(tmp_path, with_passing_test=True)
    res = runner.invoke(
        app,
        [
            "run",
            "Add a utility function multiply(a, b) and tests",
            "--workspace",
            str(repo_root),
            "--preset",
            "deterministic",
            "--state-dir",
            ".agent-state",
            "--no-live",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    summary = json.loads(res.stdout)
    assert summary["success"] is True
    assert summary["internal_verified"] is True
    assert summary["host_test_status"] == "passed"
    assert summary["provider"] == "deterministic"


def test_run_honestly_reports_env_unavailable_as_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo_root = _init_git_repo(tmp_path, with_passing_test=False)

    def fake_run_command(self, command, timeout=None):
        return ToolResult(
            operation="run_command",
            success=False,
            stdout="============================= test session starts =============================\ncollected 0 items\n",
            stderr="",
            exit_code=5,
        )

    monkeypatch.setattr(RepositoryAdapter, "run_command", fake_run_command)
    res = runner.invoke(
        app,
        [
            "run",
            "Add a utility function multiply(a, b)",
            "--workspace",
            str(repo_root),
            "--preset",
            "deterministic",
            "--state-dir",
            ".agent-state",
            "--no-live",
            "--json",
        ],
    )
    assert res.exit_code == 1
    summary = json.loads(res.stdout)
    assert summary["success"] is False
    assert summary["internal_verified"] is False
    assert summary["host_test_status"] == "env_unavailable"
    assert "ENV_UNAVAILABLE" in summary["verification_badge"]


# ---------------------------------------------------------------------------
# 5. status & inspect commands
# ---------------------------------------------------------------------------

def _populate_synthetic_execution(state_root: Path, execution_id: str, *, env_unavail: bool = False) -> None:
    collector = TelemetryCollector(
        state_root,
        f"task-{execution_id}",
        execution_id=execution_id,
        metadata={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
    )
    collector.emit("execution_started", {"provider": "gemini", "context_mode": "adaptive"})
    collector.emit("round_started", {"pending_requirements": 1}, round_number=1)
    collector.emit(
        "planning_completed",
        {
            "success": True,
            "role": "planner",
            "stage": "planning",
            "model": "gemini-3.5-flash-lite",
            "context_mode": "adaptive",
            "adaptive_tier": 0,
            "adaptive_reason": "initial_context",
        },
        round_number=1,
    )
    collector.emit(
        "llm_invocation_completed",
        {
            "role": "planner",
            "stage": "planning",
            "model": "gemini-3.5-flash-lite",
            "context_mode": "adaptive",
            "adaptive_tier": 0,
            "usage": {
                "usage_available": True,
                "input_tokens": 120,
                "output_tokens": 40,
                "total_tokens": 160,
            },
        },
        round_number=1,
    )
    collector.emit(
        "action_validation_failed",
        {"step_id": "step-1", "error": "edit old_text mismatch"},
        round_number=1,
    )
    collector.emit(
        "llm_invocation_completed",
        {
            "role": "planner",
            "stage": "replanning",
            "model": "gemini-3.5-flash-lite",
            "context_mode": "adaptive",
            "adaptive_tier": 1,
            "usage": {
                "usage_available": True,
                "input_tokens": 90,
                "output_tokens": 30,
                "total_tokens": 120,
            },
        },
        round_number=1,
    )
    collector.emit("replanning_completed", {"success": True, "version": 2}, round_number=1)
    collector.emit(
        "llm_invocation_completed",
        {
            "role": "executor",
            "stage": "execution",
            "model": "gemini-3.5-flash-lite",
            "context_mode": "adaptive",
            "adaptive_tier": 1,
            "usage": {
                "usage_available": True,
                "input_tokens": 200,
                "output_tokens": 50,
                "total_tokens": 250,
            },
        },
        round_number=1,
    )
    if env_unavail:
        collector.emit(
            "verification_completed",
            {"status": "rejected", "host_test_status": "env_unavailable", "static_check_passed": True},
            round_number=1,
        )
        collector.emit(
            "round_completed",
            {"status": "BLOCKED", "verification_result": "rejected", "host_test_status": "env_unavailable"},
            round_number=1,
        )
        collector.emit("execution_completed", {"status": "blocked"})
    else:
        collector.emit(
            "verification_completed",
            {"status": "verified", "host_test_status": "passed", "static_check_passed": True},
            round_number=1,
        )
        collector.emit(
            "round_completed",
            {"status": "COMPLETED", "verification_result": "verified", "host_test_status": "passed"},
            round_number=1,
        )
        collector.emit("execution_completed", {"status": "completed"})
    collector.write_summary()


def test_status_and_inspect_empty_and_populated_state_dir(tmp_path: Path):
    empty_state = tmp_path / "empty-state"
    empty_status = runner.invoke(
        app, ["status", "--workspace", str(tmp_path), "--state-dir", str(empty_state)]
    )
    assert empty_status.exit_code == 0
    assert "No executions found" in empty_status.stdout

    empty_inspect = runner.invoke(
        app, ["inspect", "--latest", "--workspace", str(tmp_path), "--state-dir", str(empty_state)]
    )
    assert empty_inspect.exit_code == 1

    state_root = tmp_path / "state"
    _populate_synthetic_execution(state_root, "exec-alpha-1111", env_unavail=False)
    _populate_synthetic_execution(state_root, "exec-beta-2222", env_unavail=True)

    # Partial/corrupt execution directory should not crash status
    broken_dir = state_root / "telemetry" / "executions" / "exec-broken-0000"
    broken_dir.mkdir(parents=True, exist_ok=True)
    (broken_dir / "manifest.json").write_text("{bad json", encoding="utf-8")

    st_res = runner.invoke(
        app, ["status", "--workspace", str(tmp_path), "--state-dir", str(state_root), "--json"]
    )
    assert st_res.exit_code == 0
    rows = json.loads(st_res.stdout)["executions"]
    assert len(rows) == 3
    by_id = {row["execution_id"]: row for row in rows}
    assert by_id["exec-alpha-1111"]["internal_verified"] is True
    assert by_id["exec-beta-2222"]["internal_verified"] is False
    assert by_id["exec-beta-2222"]["host_test_status"] == "env_unavailable"

    insp_prefix = runner.invoke(
        app,
        ["inspect", "exec-alpha", "--workspace", str(tmp_path), "--state-dir", str(state_root), "--json"],
    )
    assert insp_prefix.exit_code == 0, insp_prefix.stdout
    report = json.loads(insp_prefix.stdout)
    assert report["overview"]["execution_id"] == "exec-alpha-1111"
    assert report["overview"]["ave_count"] == 1
    assert report["overview"]["adaptive_max_tier"] == 1
    assert report["token_attribution"]["stages"]["planning"]["total_tokens"] == 160
    assert report["token_attribution"]["stages"]["replanning"]["total_tokens"] == 120
    assert report["token_attribution"]["stages"]["execution"]["total_tokens"] == 250

    insp_latest = runner.invoke(
        app, ["inspect", "--latest", "--workspace", str(tmp_path), "--state-dir", str(state_root)]
    )
    assert insp_latest.exit_code == 0
    assert "Execution Overview" in insp_latest.stdout
    assert "Stage & Role Token Attribution" in insp_latest.stdout
    assert "Round & Event Timeline" in insp_latest.stdout


# ---------------------------------------------------------------------------
# 6. benchmark wrappers
# ---------------------------------------------------------------------------

def test_benchmark_list_and_mocked_delegations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bench_root = tmp_path / "benchmarks" / "swebench"
    (bench_root / "specs").mkdir(parents=True)
    (bench_root / "experiments" / "exp-01").mkdir(parents=True)
    (bench_root / "evaluations" / "eval-01").mkdir(parents=True)
    spec_file = bench_root / "specs" / "demo-spec.json"
    spec_file.write_text(
        json.dumps({
            "experiment_id": "exp-01",
            "treatment": "compact",
            "instance_ids": ["repo__proj-1"],
            "provider": "gemini",
            "llm_model": "gemini-3.5-flash-lite",
            "max_token_estimate": 60000,
            "max_rounds": 6,
            "max_replans": 2,
        }),
        encoding="utf-8",
    )

    list_res = runner.invoke(
        app, ["benchmark", "list", "--artifacts-dir", str(tmp_path), "--json"]
    )
    assert list_res.exit_code == 0, list_res.stdout
    listed = json.loads(list_res.stdout)
    assert listed["specs"] == ["demo-spec.json"]
    assert listed["experiments"] == ["exp-01"]
    assert listed["evaluations"] == ["eval-01"]

    called: dict[str, object] = {}

    def fake_run_batch(spec, output=None):
        called["run"] = (spec.experiment_id, spec.allow_dirty_repo, output)
        out = tmp_path / "run-out"
        out.mkdir(exist_ok=True)
        manifest = out / "experiment_manifest.json"
        manifest.write_text("{}", encoding="utf-8")
        return manifest

    monkeypatch.setattr(trials, "run_experiment_batch", fake_run_batch)
    run_res = runner.invoke(
        app,
        ["benchmark", "run", "--spec", str(spec_file), "--output", str(tmp_path / "run-out"), "--allow-dirty"],
    )
    assert run_res.exit_code == 0, run_res.stdout
    assert called["run"] == ("exp-01", True, str(tmp_path / "run-out"))

    def fake_load_validate(exp_dir, eval_dir=None):
        called.setdefault("loaded", []).append((exp_dir, eval_dir))
        return {"experiment": {"experiment_id": "exp-01"}, "audit": {"ok": True}, "trials": []}

    monkeypatch.setattr(analysis, "load_and_validate_experiment", fake_load_validate)
    monkeypatch.setattr(analysis, "_treatment_summary", lambda res: {"n_total": 0})
    sum_out = tmp_path / "sum-out"
    sum_res = runner.invoke(
        app,
        [
            "benchmark",
            "summarize",
            "--experiment",
            str(bench_root / "experiments" / "exp-01"),
            "--output",
            str(sum_out),
        ],
    )
    assert sum_res.exit_code == 0, sum_res.stdout
    assert (sum_out / "summary.json").is_file()

    def fake_compare(base, opt):
        called["compared"] = (base, opt)
        return {
            "baseline": {"treatment": "base", "n_total": 0, "n_graded": 0, "n_resolved": 0,
                         "resolution_rate": None, "mean_provider_total_tokens": None,
                         "mean_runtime_ms": None, "total_regressions": 0, "stage_tokens": {"stages": {}}},
            "optimized": {"treatment": "opt", "n_total": 0, "n_graded": 0, "n_resolved": 0,
                          "resolution_rate": None, "mean_provider_total_tokens": None,
                          "mean_runtime_ms": None, "total_regressions": 0, "stage_tokens": {"stages": {}}},
            "paired": {"n_matched": 0, "both_resolved": 0, "baseline_only": 0, "optimized_only": 0,
                       "neither_resolved": 0, "resolution_rate_delta": None,
                       "mean_token_reduction_percent": None, "token_reduction_percent_95_ci": None},
            "warnings": [],
        }

    monkeypatch.setattr(analysis, "compare_experiments", fake_compare)
    cmp_out = tmp_path / "cmp-out"
    cmp_res = runner.invoke(
        app,
        [
            "benchmark",
            "compare",
            "--baseline",
            "b-dir",
            "--optimized",
            "o-dir",
            "--output",
            str(cmp_out),
        ],
    )
    assert cmp_res.exit_code == 0, cmp_res.stdout
    assert (cmp_out / "comparison.json").is_file()
    assert (cmp_out / "comparison.md").is_file()
