"""Focused regression tests for derived execution summaries and retrieval."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest

from agent.llm.base import LLMResponse
from agent.llm.provider import DeterministicProvider
from agent.models import AgentConfig, BudgetLedger, IssueSpec, Lifecycle
from agent.orchestrator import Orchestrator
from agent.recovery import repository_identity
from agent.state.store import StateStore
from agent.telemetry import (
    SUMMARY_SCHEMA_VERSION,
    TelemetryCollector,
    build_execution_summary,
    get_execution_segments,
    get_execution_summary,
    list_execution_summaries,
    write_execution_summary,
)
from agent.tools.repository import RepositoryAdapter


def _demo_issue() -> IssueSpec:
    return IssueSpec(
        title="Add normalize_whitespace",
        description="Add a function to normalize whitespace in strings and tests",
        acceptance_criteria=["function exists", "pytest passes"],
    )


def _setup_repo(git_repo: Path) -> None:
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Normal completed execution
# ---------------------------------------------------------------------------

def test_summary_generated_from_completed_execution(git_repo: Path):
    _setup_repo(git_repo)
    state, _ = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider()).run(_demo_issue())
    assert state.status == Lifecycle.COMPLETED

    state_dir = git_repo / ".agent-state"
    summaries = list_execution_summaries(state_dir)
    assert len(summaries) == 1
    summary = summaries[0]
    exec_id = summary["execution_id"]

    assert (state_dir / "telemetry" / "executions" / exec_id / "summary.json").exists()
    assert summary["schema_version"] == SUMMARY_SCHEMA_VERSION
    assert summary["task_id"] == state.task_id
    assert summary["status"] == "completed"
    assert summary["outcome"]["classification"] == "verified_completion"
    assert summary["outcome"]["verified"] is True
    assert summary["telemetry"]["complete"] is True
    assert summary["telemetry"]["incomplete"] is False
    assert summary["activity"]["planning_calls"] == 1
    assert summary["activity"]["tool_actions_completed"] == 2
    assert summary["activity"]["tool_actions_succeeded"] == 2
    assert summary["activity"]["verification_verified"] == 1
    assert summary["activity"]["checkpoints_created"] >= 1
    assert len(summary["segments"]) == 1
    assert summary["duration_ms"] is not None


# ---------------------------------------------------------------------------
# 2. Multi-round aggregation
# ---------------------------------------------------------------------------

def test_summary_aggregates_multiple_execution_rounds(git_repo: Path):
    (git_repo / "src").mkdir()
    (git_repo / "tests").mkdir()
    (git_repo / "tests" / "test_smoke.py").write_text("def test_smoke():\n    assert True\n", encoding="utf-8")
    (git_repo / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npythonpath = ['.']\n",
        encoding="utf-8",
    )

    class MeasuredTwoRoundProvider:
        def __init__(self):
            self.plan_count = 0

        def propose_plan(self, issue, snapshot, state, budget, response_schema):
            self.plan_count += 1
            req = "R1" if "Current round requirement (R1)" in issue.description else "R2"
            path = f"src/{req.lower()}.py"
            return LLMResponse(
                content={"steps": [{
                    "step_id": "implementation", "objective": f"Implement {req}",
                    "dependencies": [], "expected_files": [path], "action_type": "write_file",
                    "acceptance_checks": [f"{req} exists"], "risk_level": "low", "estimated_cost": 1,
                }]},
                prompt_tokens=10 * self.plan_count, output_tokens=3, total_tokens=10 * self.plan_count + 3,
                duration_ms=100.0, provider="test-provider", model="test-model", usage_available=True,
            )

        def propose_action(self, issue, step, snapshot, state):
            path = step.expected_files[0]
            return LLMResponse(
                content={"type": "write_file", "path": path, "content": f"value = {path!r}\n"},
                prompt_tokens=5, output_tokens=2, total_tokens=7, duration_ms=50.0,
                provider="test-provider", model="test-model", usage_available=True,
            )

    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama"), MeasuredTwoRoundProvider())
    progress, _ = orchestrator.run_persistent(IssueSpec("Write files", "Implement two files", ["A exists", "B exists"]))
    assert progress.status.value == "completed"

    summaries = list_execution_summaries(git_repo / ".agent-state")
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["activity"]["rounds"] == 2
    assert summary["activity"]["planning_calls"] == 2
    assert summary["activity"]["verification_verified"] == 2
    assert summary["resource_usage"]["llm_calls"] == 4
    assert summary["resource_usage"]["provider_reported_input_tokens"] == 40
    assert summary["resource_usage"]["provider_reported_output_tokens"] == 10
    assert summary["resource_usage"]["provider_reported_total_tokens"] == 50
    assert summary["resource_usage"]["estimated_tokens"] is None
    assert summary["resource_usage"]["token_provenance"] == "provider_reported"


# ---------------------------------------------------------------------------
# 3. Recovery segment aggregation
# ---------------------------------------------------------------------------

def test_summary_aggregates_across_recovery_segments(git_repo: Path):
    _setup_repo(git_repo)
    orch1 = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    original_write = orch1.repository.write_file
    crashed = False

    def crash_on_second_write(path, content):
        nonlocal crashed
        result = original_write(path, content)
        if "test_text_tools" in path and not crashed:
            crashed = True
            raise KeyboardInterrupt("simulated crash")
        return result

    with mock.patch.object(orch1.repository, "write_file", side_effect=crash_on_second_write):
        with pytest.raises(KeyboardInterrupt):
            orch1.run(_demo_issue())

    state_dir = git_repo / ".agent-state"
    cp_file = next(state_dir.glob("*.recovery.json"))
    task_id = cp_file.name.replace(".recovery.json", "")
    snap = RepositoryAdapter(str(git_repo)).inspect()
    cp, _ = StateStore(state_dir).load_recovery_checkpoint(task_id, repository_identity(snap.root, snap.baseline_commit))
    exec_id = cp.telemetry_execution_id
    assert exec_id is not None

    # Before resume: interrupted summary from events.
    interrupted_summary = get_execution_summary(state_dir, exec_id)
    assert interrupted_summary["status"] == "interrupted"
    assert interrupted_summary["outcome"]["classification"] == "interrupted"

    # Resume in a fresh orchestrator.
    orch2 = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    resumed_state, _ = orch2.resume(task_id)
    assert resumed_state.status == Lifecycle.COMPLETED

    summary = get_execution_summary(state_dir, exec_id)
    assert summary["execution_id"] == exec_id
    assert summary["status"] == "completed"
    assert summary["outcome"]["classification"] == "verified_completion"
    assert summary["outcome"]["verified"] is True
    assert summary["activity"]["recovery_attempts"] == 1
    assert summary["activity"]["recovery_successes"] == 1
    assert len(summary["segments"]) == 2
    assert summary["segments"][0]["segment_id"] != summary["segments"][1]["segment_id"]
    assert summary["segments"][0]["last_sequence"] + 1 == summary["segments"][1]["first_sequence"]


# ---------------------------------------------------------------------------
# 4 & 5. Token provenance: provider-reported vs estimated vs mixed vs unavailable
# ---------------------------------------------------------------------------

def test_token_provenance_separates_reported_and_estimated(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-tok", execution_id="exec-tok")
    c.emit("execution_started")
    c.emit("llm_invocation_completed", {
        "role": "action", "success": True, "token_measurement_source": "provider_reported",
        "usage_available": True, "input_tokens": 12, "output_tokens": 8, "total_tokens": 20,
        "local_duration_ms": 40.0,
    })
    c.emit("llm_invocation_completed", {
        "role": "action", "success": True, "token_measurement_source": "estimated",
        "usage_available": False, "estimated_tokens": 55, "local_duration_ms": 10.0,
    })
    c.emit("verification_completed", {"status": "verified", "failure_count": 0})
    c.emit("execution_completed", {"status": "COMPLETED"})

    summary = build_execution_summary(tmp_path, "exec-tok")
    ru = summary["resource_usage"]
    assert ru["llm_calls"] == 2
    assert ru["provider_reported_input_tokens"] == 12
    assert ru["provider_reported_output_tokens"] == 8
    assert ru["provider_reported_total_tokens"] == 20
    assert ru["estimated_tokens"] == 55
    assert ru["token_provenance"] == "mixed"
    assert ru["provider_call_duration_ms"] == 50.0
    assert ru["provider_call_duration_source"] == "locally_measured"


def test_unavailable_tokens_represented_as_none_not_zero(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-unavail", execution_id="exec-unavail")
    c.emit("execution_started")
    c.emit("llm_invocation_completed", {
        "role": "action", "success": False, "token_measurement_source": "unavailable",
    })
    c.emit("execution_completed", {"status": "FAILED"})

    summary = build_execution_summary(tmp_path, "exec-unavail")
    ru = summary["resource_usage"]
    assert ru["provider_reported_input_tokens"] is None
    assert ru["provider_reported_output_tokens"] is None
    assert ru["provider_reported_total_tokens"] is None
    assert ru["estimated_tokens"] is None
    assert ru["token_provenance"] == "unavailable"


def test_persistent_token_budget_is_configurable_and_exhaustion_is_reported(tmp_path: Path, git_repo: Path):
    _setup_repo(git_repo)
    config = AgentConfig(workspace=str(git_repo), max_token_estimate=1)

    progress, rounds = Orchestrator(config, DeterministicProvider()).run_persistent(_demo_issue())

    state, _ = rounds[0]
    assert progress.status.value == "blocked"
    assert state.status == Lifecycle.BUDGET_EXHAUSTED
    assert state.budget.max_token_estimate == 1
    assert state.transient["budget_exhaustion"]["dimension"] == "tokens"
    assert state.transient["budget_exhaustion"]["budget_snapshot"]["tokens"]["limit"] == 1
    summary = list_execution_summaries(git_repo / ".agent-state")[0]
    assert summary["outcome"]["classification"] == "budget_exhausted"
    assert summary["outcome"]["final_event_status"] == "budget_exhausted"
    telemetry_events = next((git_repo / ".agent-state" / "telemetry" / "executions").glob("*/events.jsonl"))
    events = [json.loads(line) for line in telemetry_events.read_text(encoding="utf-8").splitlines()]
    budget_event = next(event for event in events if event["event_type"] == "budget_exhausted")
    assert budget_event["payload"]["dimension"] == "tokens"
    assert budget_event["payload"]["requested"] > budget_event["payload"]["remaining"]
    assert budget_event["payload"]["budget_snapshot"]["tokens"]["limit"] == 1


def test_budget_exhaustion_during_initial_planning_is_not_reported_as_failure(git_repo: Path):
    _setup_repo(git_repo)
    config = AgentConfig(workspace=str(git_repo), provider="ollama", max_token_estimate=1)

    state, _ = Orchestrator(config, provider=object()).run(_demo_issue())

    assert state.status == Lifecycle.BUDGET_EXHAUSTED
    assert state.transient["budget_exhaustion"]["dimension"] == "tokens"
    summary = list_execution_summaries(git_repo / ".agent-state")[0]
    assert summary["outcome"]["classification"] == "budget_exhausted"
    assert summary["resource_usage"]["llm_calls"] == 0


def test_replan_invocations_and_budget_exhaustion_event_are_summarized(tmp_path: Path):
    collector = TelemetryCollector(tmp_path, "task-budget", execution_id="exec-budget")
    collector.emit("execution_started")
    collector.emit("planning_completed", {"success": True})
    collector.emit("llm_invocation_completed", {
        "role": "planning", "success": True,
        "usage": {"usage_available": True, "input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    })
    collector.emit("llm_invocation_completed", {
        "role": "planning", "phase": "replanning", "success": True,
        "usage": {"usage_available": True, "input_tokens": 20, "output_tokens": 3, "total_tokens": 23},
    })
    collector.emit("replanning_completed", {"success": True})
    collector.emit("budget_exhausted", {
        "dimension": "tokens", "used": 15095, "requested": 5100,
        "limit": 20000, "remaining": 4905,
    })
    collector.emit("execution_completed", {"status": "BUDGET_EXHAUSTED"})

    summary = build_execution_summary(tmp_path, "exec-budget")

    assert summary["activity"]["planning_calls"] == 2
    assert summary["resource_usage"]["llm_calls"] == 2
    assert summary["resource_usage"]["provider_reported_total_tokens"] == 35
    assert summary["outcome"]["classification"] == "budget_exhausted"


# ---------------------------------------------------------------------------
# 6 & 7. Outcome classification & partial/interrupted executions
# ---------------------------------------------------------------------------

def test_outcome_requires_independent_verification_for_completion(tmp_path: Path):
    """A final execution_completed(COMPLETED) without verification_completed is not verified_completion."""
    c = TelemetryCollector(tmp_path, "task-unv", execution_id="exec-unv")
    c.emit("execution_started")
    c.emit("execution_completed", {"status": "COMPLETED"})

    summary = build_execution_summary(tmp_path, "exec-unv")
    assert summary["outcome"]["classification"] == "unknown"
    assert summary["outcome"]["verified"] is False


def test_partial_completion_outcome_when_one_round_verified_then_blocked(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-part", execution_id="exec-part")
    c.emit("execution_started")
    c.emit("round_started", {"pending_requirements": 2}, round_number=1)
    c.emit("verification_completed", {"status": "verified", "failure_count": 0}, round_number=1)
    c.emit("round_completed", {"status": "COMPLETED", "verification_result": "verified"}, round_number=1)
    c.emit("round_started", {"pending_requirements": 1}, round_number=2)
    c.emit("verification_completed", {"status": "rejected", "failure_count": 1}, round_number=2)
    c.emit("round_completed", {"status": "BLOCKED", "verification_result": "rejected"}, round_number=2)
    c.emit("execution_completed", {"status": "blocked"})

    summary = build_execution_summary(tmp_path, "exec-part")
    assert summary["status"] == "partial"
    assert summary["outcome"]["classification"] == "partial_completion"
    assert summary["outcome"]["verified"] is False


def test_budget_exhaustion_outcome_in_real_orchestrator(git_repo: Path):
    _setup_repo(git_repo)
    state, _ = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider()).run(
        _demo_issue(), budget=BudgetLedger(max_llm_calls=0),
    )
    assert state.status == Lifecycle.BUDGET_EXHAUSTED
    summaries = list_execution_summaries(git_repo / ".agent-state")
    assert len(summaries) == 1
    assert summaries[0]["status"] == "budget_exhausted"
    assert summaries[0]["outcome"]["classification"] == "budget_exhausted"


# ---------------------------------------------------------------------------
# 8, 9, 10. Missing events, malformed/incomplete JSONL, duplicate protection
# ---------------------------------------------------------------------------

def test_missing_telemetry_events_produces_incomplete_unknown_summary(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-empty", execution_id="exec-empty")
    # No events emitted; events.jsonl does not exist.
    summary = build_execution_summary(tmp_path, "exec-empty")
    assert summary["status"] == "unknown"
    assert summary["telemetry"]["events_present"] is False
    assert summary["telemetry"]["event_count"] == 0


def test_malformed_and_trailing_incomplete_jsonl_handled_safely(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-mal", execution_id="exec-mal")
    c.emit("execution_started")
    events_path = tmp_path / "telemetry" / "executions" / "exec-mal" / "events.jsonl"
    with events_path.open("ab") as stream:
        stream.write(b"not-valid-json\n")
        stream.write(b'{"event_type": "truncated"')

    summary = build_execution_summary(tmp_path, "exec-mal")
    assert summary["telemetry"]["incomplete"] is True
    assert summary["telemetry"]["malformed_lines"] == 1
    assert summary["telemetry"]["trailing_incomplete_line"] is True
    assert summary["telemetry"]["event_count"] == 1


def test_duplicate_events_are_not_double_counted(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-dup", execution_id="exec-dup")
    ev = c.emit("execution_started")
    c.emit("tool_action_completed", {"action_id": "a1", "step_id": "s1", "success": True})
    events_path = tmp_path / "telemetry" / "executions" / "exec-dup" / "events.jsonl"
    # Duplicate the first and second lines on disk.
    lines = events_path.read_text(encoding="utf-8").splitlines(keepends=True)
    events_path.write_text("".join(lines + lines), encoding="utf-8")

    summary = build_execution_summary(tmp_path, "exec-dup")
    assert ev is not None
    assert summary["telemetry"]["event_count"] == 2
    assert summary["telemetry"]["duplicate_events_skipped"] == 2
    assert summary["activity"]["tool_actions_completed"] == 1


# ---------------------------------------------------------------------------
# 11, 12, 13. Atomic persistence, regeneration/idempotency, retrieval
# ---------------------------------------------------------------------------

def test_atomic_summary_persistence_leaves_no_tmp_and_no_partial_file(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-atom", execution_id="exec-atom")
    c.emit("execution_started")
    c.emit("verification_completed", {"status": "verified", "failure_count": 0})
    c.emit("execution_completed", {"status": "COMPLETED"})

    with mock.patch("os.replace", side_effect=OSError("simulated replace failure")):
        written, err = write_execution_summary(tmp_path, "exec-atom")

    assert written is None
    assert err is not None
    exec_dir = tmp_path / "telemetry" / "executions" / "exec-atom"
    assert not (exec_dir / "summary.json").exists()
    assert not list(exec_dir.glob("*.tmp"))


def test_summary_regeneration_is_idempotent_and_preserves_manifest_and_events(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-idem", execution_id="exec-idem")
    c.emit("execution_started")
    c.emit("verification_completed", {"status": "verified", "failure_count": 0})
    c.emit("execution_completed", {"status": "COMPLETED"})

    exec_dir = tmp_path / "telemetry" / "executions" / "exec-idem"
    manifest_before = (exec_dir / "manifest.json").read_text(encoding="utf-8")
    events_before = (exec_dir / "events.jsonl").read_text(encoding="utf-8")

    s1, err1 = write_execution_summary(tmp_path, "exec-idem")
    s2, err2 = write_execution_summary(tmp_path, "exec-idem")
    assert err1 is None and err2 is None
    assert s1 == s2
    assert get_execution_summary(tmp_path, "exec-idem", regenerate=True) == s1
    assert get_execution_segments(tmp_path, "exec-idem") == s1["segments"]
    assert (exec_dir / "manifest.json").read_text(encoding="utf-8") == manifest_before
    assert (exec_dir / "events.jsonl").read_text(encoding="utf-8") == events_before


def test_retrieval_returns_none_for_unknown_execution(tmp_path: Path):
    assert get_execution_summary(tmp_path, "does-not-exist") is None
    assert get_execution_segments(tmp_path, "does-not-exist") == []


# ---------------------------------------------------------------------------
# 14 & 15. Summary persistence failure isolation
# ---------------------------------------------------------------------------

def test_summary_persistence_failure_does_not_affect_agent_or_telemetry(git_repo: Path):
    _setup_repo(git_repo)
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    real_replace = os.replace

    def fail_summary_replace(src, dst):
        if Path(dst).name == "summary.json":
            raise OSError("summary write denied")
        return real_replace(src, dst)

    with mock.patch("os.replace", side_effect=fail_summary_replace):
        state, _ = orchestrator.run(_demo_issue())

    assert state.status == Lifecycle.COMPLETED
    assert state.transient["verification_result"]["verified"] is True

    exec_dirs = list((git_repo / ".agent-state" / "telemetry" / "executions").iterdir())
    assert len(exec_dirs) == 1
    assert (exec_dirs[0] / "manifest.json").exists()
    assert (exec_dirs[0] / "events.jsonl").exists()
    assert not (exec_dirs[0] / "summary.json").exists()


# ---------------------------------------------------------------------------
# 16. Adversarial duration, verification conflict, incomplete & corrupt cases
# ---------------------------------------------------------------------------

def test_duration_separates_active_execution_from_inter_segment_downtime(tmp_path: Path):
    """Recovery downtime between segments must not be reported as active execution time."""
    exec_dir = tmp_path / "telemetry" / "executions" / "exec-dur"
    exec_dir.mkdir(parents=True)
    (exec_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "task_id": "t-dur", "execution_id": "exec-dur",
                    "telemetry_incomplete": False, "telemetry_errors": []}),
        encoding="utf-8",
    )
    events = [
        {"schema_version": 1, "task_id": "t-dur", "execution_id": "exec-dur", "segment_id": "seg-1",
         "event_id": "e1", "sequence_number": 1, "event_type": "execution_started",
         "timestamp_utc": "2026-11-30T10:00:00+00:00", "elapsed_ms": 1.0, "payload": {}},
        {"schema_version": 1, "task_id": "t-dur", "execution_id": "exec-dur", "segment_id": "seg-1",
         "event_id": "e2", "sequence_number": 2, "event_type": "checkpoint_created",
         "timestamp_utc": "2026-11-30T10:00:00.010000+00:00", "elapsed_ms": 10.0, "payload": {}},
        # 5-second downtime before seg-2 resumes
        {"schema_version": 1, "task_id": "t-dur", "execution_id": "exec-dur", "segment_id": "seg-2",
         "event_id": "e3", "sequence_number": 3, "event_type": "recovery_started",
         "timestamp_utc": "2026-11-30T10:00:05.010000+00:00", "elapsed_ms": 1.0, "payload": {}},
        {"schema_version": 1, "task_id": "t-dur", "execution_id": "exec-dur", "segment_id": "seg-2",
         "event_id": "e4", "sequence_number": 4, "event_type": "verification_completed",
         "timestamp_utc": "2026-11-30T10:00:05.020000+00:00", "elapsed_ms": 10.0,
         "payload": {"status": "verified", "failure_count": 0}},
        {"schema_version": 1, "task_id": "t-dur", "execution_id": "exec-dur", "segment_id": "seg-2",
         "event_id": "e5", "sequence_number": 5, "event_type": "execution_completed",
         "timestamp_utc": "2026-11-30T10:00:05.025000+00:00", "elapsed_ms": 15.0,
         "payload": {"status": "COMPLETED"}},
    ]
    (exec_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    summary = build_execution_summary(tmp_path, "exec-dur")
    assert summary["active_execution_duration_ms"] == 25.0
    assert summary["duration_ms"] == 25.0
    assert summary["elapsed_wall_clock_ms"] == 5025.0
    assert summary["inter_segment_downtime_ms"] == 5000.0
    assert summary["resource_usage"]["active_execution_duration_ms"] == 25.0
    assert summary["resource_usage"]["elapsed_wall_clock_ms"] == 5025.0


def test_unreliable_reversed_timestamps_do_not_invent_wall_clock_duration(tmp_path: Path):
    exec_dir = tmp_path / "telemetry" / "executions" / "exec-skew"
    exec_dir.mkdir(parents=True)
    (exec_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "task_id": "t-skew", "execution_id": "exec-skew",
                    "telemetry_incomplete": False, "telemetry_errors": []}),
        encoding="utf-8",
    )
    events = [
        {"schema_version": 1, "task_id": "t-skew", "execution_id": "exec-skew", "segment_id": "seg-1",
         "event_id": "e1", "sequence_number": 1, "event_type": "execution_started",
         "timestamp_utc": "2026-11-30T10:00:10+00:00", "elapsed_ms": 1.0, "payload": {}},
        {"schema_version": 1, "task_id": "t-skew", "execution_id": "exec-skew", "segment_id": "seg-1",
         "event_id": "e2", "sequence_number": 2, "event_type": "execution_completed",
         "timestamp_utc": "2026-11-30T10:00:00+00:00", "elapsed_ms": 5.0, "payload": {"status": "FAILED"}},
    ]
    (exec_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    summary = build_execution_summary(tmp_path, "exec-skew")
    assert summary["elapsed_wall_clock_ms"] is None
    assert summary["active_execution_duration_ms"] == 5.0


def test_conflicting_verification_ending_rejected_cannot_classify_completed(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-conf", execution_id="exec-conf")
    c.emit("execution_started")
    c.emit("verification_completed", {"status": "verified", "failure_count": 0}, round_number=1)
    c.emit("verification_completed", {"status": "rejected", "failure_count": 1}, round_number=2)
    c.emit("execution_completed", {"status": "COMPLETED"})

    summary = build_execution_summary(tmp_path, "exec-conf")
    assert summary["outcome"]["classification"] == "unknown"
    assert summary["outcome"]["verified"] is False


def test_sequence_gap_and_missing_segment_mark_telemetry_incomplete(tmp_path: Path):
    exec_dir = tmp_path / "telemetry" / "executions" / "exec-gap"
    exec_dir.mkdir(parents=True)
    (exec_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "task_id": "t-gap", "execution_id": "exec-gap",
                    "telemetry_incomplete": False, "telemetry_errors": []}),
        encoding="utf-8",
    )
    events = [
        {"schema_version": 1, "task_id": "t-gap", "execution_id": "exec-gap", "segment_id": "seg-1",
         "event_id": "e1", "sequence_number": 1, "event_type": "execution_started",
         "timestamp_utc": "2026-11-30T10:00:00+00:00", "elapsed_ms": 1.0, "payload": {}},
        # sequence_number jumps from 1 to 3 and segment_id is missing
        {"schema_version": 1, "task_id": "t-gap", "execution_id": "exec-gap", "segment_id": None,
         "event_id": "e3", "sequence_number": 3, "event_type": "execution_completed",
         "timestamp_utc": "2026-11-30T10:00:01+00:00", "elapsed_ms": 5.0, "payload": {"status": "FAILED"}},
    ]
    (exec_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    summary = build_execution_summary(tmp_path, "exec-gap")
    assert summary["telemetry"]["incomplete"] is True
    assert summary["telemetry"]["complete"] is False
    assert summary["telemetry"]["sequence_gaps"] == 1
    assert any("sequence gap" in err for err in summary["telemetry"]["errors"])
    assert any("segment_id" in err for err in summary["telemetry"]["errors"])


def test_missing_manifest_marks_telemetry_incomplete(tmp_path: Path):
    exec_dir = tmp_path / "telemetry" / "executions" / "exec-nomani"
    exec_dir.mkdir(parents=True)
    events = [
        {"schema_version": 1, "task_id": "t-nm", "execution_id": "exec-nomani", "segment_id": "seg-1",
         "event_id": "e1", "sequence_number": 1, "event_type": "execution_started",
         "timestamp_utc": "2026-11-30T10:00:00+00:00", "elapsed_ms": 1.0, "payload": {}},
    ]
    (exec_dir / "events.jsonl").write_text(json.dumps(events[0]) + "\n", encoding="utf-8")

    summary = build_execution_summary(tmp_path, "exec-nomani")
    assert summary["telemetry"]["manifest_present"] is False
    assert summary["telemetry"]["incomplete"] is True
    assert any("missing manifest.json" in err for err in summary["telemetry"]["errors"])


def test_corrupt_summary_file_falls_back_to_events_on_retrieval(tmp_path: Path):
    c = TelemetryCollector(tmp_path, "task-corrupt", execution_id="exec-corrupt")
    c.emit("execution_started")
    c.emit("verification_completed", {"status": "verified", "failure_count": 0})
    c.emit("execution_completed", {"status": "COMPLETED"})

    summary_path = tmp_path / "telemetry" / "executions" / "exec-corrupt" / "summary.json"
    summary_path.write_text("{corrupt-json", encoding="utf-8")

    retrieved = get_execution_summary(tmp_path, "exec-corrupt")
    assert retrieved is not None
    assert retrieved["status"] == "completed"
    assert retrieved["outcome"]["verified"] is True


def test_summary_failure_does_not_mask_original_execution_error(git_repo: Path):
    from agent.errors import LLMConnectionError

    class OfflineProvider:
        def propose_plan(self, issue, snapshot, state, budget, response_schema):
            raise LLMConnectionError("Ollama is offline")

        def propose_action(self, issue, step, snapshot, state):
            return {"type": "finish"}

    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama"), OfflineProvider())
    real_replace = os.replace

    def fail_summary_replace(src, dst):
        if Path(dst).name == "summary.json":
            raise OSError("summary disk full")
        return real_replace(src, dst)

    with mock.patch("os.replace", side_effect=fail_summary_replace):
        state, _ = orchestrator.run(_demo_issue())

    assert state.status == Lifecycle.FAILED
    assert "Ollama is offline" in state.transient["error"]
