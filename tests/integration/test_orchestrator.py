"""Integration tests for the Orchestrator end-to-end task execution."""

import json
from pathlib import Path
import subprocess
from unittest import mock

from agent.llm.base import LLMProvider
from agent.llm.provider import DeterministicProvider
from agent.llm.base import LLMResponse
from agent.models import (
    AgentConfig,
    BudgetLedger,
    IssueSpec,
    Lifecycle,
    StepStatus,
)
from agent.orchestrator import Orchestrator
from agent.manager import ControlDecisionKind
from agent.state.progress import RequirementStatus, create_progress_state


class FailureMockProvider(LLMProvider):
    """Provider that writes a failing test."""

    def propose_action(self, issue, step, snapshot, state):
        if "test" in step.objective.lower():
            return {
                "type": "write_file",
                "path": "tests/test_text_tools.py",
                "content": "def test_fail():\n    assert False\n",
            }
        return {
            "type": "write_file",
            "path": "src/text_tools.py",
            "content": "def normalize_whitespace(s): return s\n",
        }


def test_orchestrator_full_task_run_completed(git_repo: Path):
    """Verify that a standard issue runs through all phases to COMPLETED."""
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    config = AgentConfig(workspace=str(git_repo))
    orchestrator = Orchestrator(config, DeterministicProvider())

    issue = IssueSpec(
        title="Add normalize_whitespace",
        description="Add a function to normalize whitespace in strings and tests",
        acceptance_criteria=["function exists", "pytest passes"],
    )

    state, obs = orchestrator.run(issue)

    assert state.status == Lifecycle.COMPLETED
    assert state.plan is not None
    assert len(state.plan.steps) == 2
    assert state.completed_steps == ["implementation", "test"]
    assert state.transient["verification_result"]["status"] == "verified"
    assert state.transient["verification_result"]["verified"] is True

    # Verify files created on disk
    assert (git_repo / "src" / "text_tools.py").exists()
    assert (git_repo / "tests" / "test_text_tools.py").exists()

    # Verify state persistence on disk
    state_file = git_repo / ".agent-state" / f"{state.task_id}.json"
    assert state_file.exists()
    saved_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved_state["status"] == "COMPLETED"

    # Verify event logger
    events_file = git_repo / ".agent-state" / "events.jsonl"
    assert events_file.exists()
    event_types = [
        json.loads(line)["event_type"]
        for line in events_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_sequence = [
        "task_created",
        "repository_inspected",
        "plan_created",
        "step_executed",
        "step_executed",
        "task_finished",
    ]
    assert event_types == expected_sequence


def test_orchestrator_writes_normalized_observational_telemetry(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    state, _ = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider()).run(
        IssueSpec("Add normalize_whitespace", "Add a function to normalize whitespace in strings and tests",
                  acceptance_criteria=["function exists", "pytest passes"]),
    )
    manifests = list((git_repo / ".agent-state" / "telemetry" / "executions").glob("*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in manifests[0].with_name("events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert manifest["task_id"] == state.task_id
    assert [row["sequence_number"] for row in rows] == list(range(1, len(rows) + 1))
    assert {"execution_started", "planning_completed", "tool_action_started", "tool_action_completed",
            "verification_completed", "checkpoint_created", "execution_completed"} <= {row["event_type"] for row in rows}


def test_orchestrator_budget_exhaustion_terminates_cleanly(git_repo: Path):
    """Verify that budget exhaustion cleanly transitions to BUDGET_EXHAUSTED."""
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    config = AgentConfig(workspace=str(git_repo))
    orchestrator = Orchestrator(config, DeterministicProvider())

    issue = IssueSpec(
        title="Add function",
        description="Add a function and tests",
        acceptance_criteria=["function exists"],
    )

    # Exhaust budget before any LLM calls are allowed
    budget = BudgetLedger(max_llm_calls=0)
    state, obs = orchestrator.run(issue, budget=budget)

    assert state.status == Lifecycle.BUDGET_EXHAUSTED
    assert any("budget exhausted" in note.lower() for note in obs.notes)

    # Event logger records task_finished with BUDGET_EXHAUSTED
    events_file = git_repo / ".agent-state" / "events.jsonl"
    last_event = json.loads(events_file.read_text(encoding="utf-8").splitlines()[-1])
    assert last_event["event_type"] == "task_finished"
    assert last_event["payload"]["status"] == "BUDGET_EXHAUSTED"


def test_orchestrator_test_failure_transitions_to_blocked(git_repo: Path):
    """Verify that when verification fails, orchestrator marks task BLOCKED."""
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    config = AgentConfig(workspace=str(git_repo))
    orchestrator = Orchestrator(config, FailureMockProvider())

    issue = IssueSpec(
        title="Add function",
        description="Add a function and tests",
        acceptance_criteria=["function exists", "pytest passes"],
    )

    state, obs = orchestrator.run(issue)

    assert state.status == Lifecycle.BLOCKED
    assert state.budget.consecutive_failures == 1
    assert state.transient["verification_result"]["status"] == "rejected"


def test_single_persistent_round_updates_and_persists_verified_requirement(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    issue = IssueSpec("Add normalize_whitespace", "Add a function to normalize whitespace in strings and tests", ["function exists", "pytest passes"])
    progress = create_progress_state("durable-task", issue)

    runtime, _ = orchestrator.run_persistent_round(
        progress,
        {"R1": ["execution_record_0_repository_state"], "R2": ["execution_record_1_repository_state"]},
    )

    assert runtime.status == Lifecycle.COMPLETED
    assert [item.status for item in progress.requirements] == [RequirementStatus.COMPLETED, RequirementStatus.COMPLETED]
    assert orchestrator.store.load_progress("durable-task") == progress


def test_single_persistent_round_rejected_verification_cannot_complete(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    progress = create_progress_state("durable-task", IssueSpec("Add function", "Add a function and tests", ["function exists"]))
    original_write = orchestrator.repository.write_file

    def corrupt_write(path, content):
        result = original_write(path, content)
        (git_repo / path).write_text("corrupted = True\n", encoding="utf-8")
        return result

    with mock.patch.object(orchestrator.repository, "write_file", side_effect=corrupt_write):
        runtime, _ = orchestrator.run_persistent_round(
            progress, {"R1": ["execution_record_0_repository_state"]},
        )

    assert runtime.status == Lifecycle.BLOCKED
    assert progress.requirements[0].status == RequirementStatus.PENDING
    assert orchestrator.store.load_progress("durable-task").requirements[0].status == RequirementStatus.PENDING


def test_single_persistent_round_failed_tests_cannot_complete(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), FailureMockProvider())
    progress = create_progress_state("durable-task", IssueSpec("Add function", "Add a function and tests", ["function exists"]))

    runtime, _ = orchestrator.run_persistent_round(
        progress, {"R1": ["execution_record_0_repository_state"]},
    )

    assert runtime.status == Lifecycle.BLOCKED
    assert progress.requirements[0].status == RequirementStatus.PENDING
    assert orchestrator.store.load_progress("durable-task").requirements[0].status == RequirementStatus.PENDING


def test_persistent_run_reloads_verified_state_between_two_fresh_rounds(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    issue = IssueSpec("Add normalize_whitespace", "Add a function to normalize whitespace in strings and tests", ["function exists", "pytest passes"])

    progress, rounds = orchestrator.run_persistent(issue)

    assert len(rounds) == 2
    assert all(state is not other_state for state, _ in rounds for other_state, _ in rounds if state is not other_state)
    assert [item.status for item in progress.requirements] == [RequirementStatus.COMPLETED, RequirementStatus.COMPLETED]
    assert progress.status.value == "completed"
    second_verification = rounds[1][1].audit_result
    provenance_check = next(
        check for check in second_verification.checks
        if check.name == "execution_records_present"
    )
    assert provenance_check.passed
    assert provenance_check.evidence["prior_verified_mutation"] is True
    assert next(check for check in second_verification.checks if check.name == "relevant_tests_passed").passed


def test_mea_loop_uses_explicit_decisions_and_fresh_bounded_contracts(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    decisions = []
    original_decide = orchestrator.manager.decide

    def record_decision(progress, budget, *, max_rounds):
        decision = original_decide(progress, budget, max_rounds=max_rounds)
        decisions.append(decision)
        return decision

    orchestrator.manager.decide = record_decision
    issue = IssueSpec("Add normalize_whitespace", "Add a function to normalize whitespace in strings and tests", ["function exists", "pytest passes"])

    progress, rounds = orchestrator.run_persistent(issue)

    assert [item.kind for item in decisions] == [
        ControlDecisionKind.EXECUTE, ControlDecisionKind.EXECUTE, ControlDecisionKind.DONE,
    ]
    assert [item.contract.requirement_ids for item in decisions[:2]] == [["R1"], ["R2"]]
    assert decisions[1].contract.verified_facts
    assert all("execution_records" not in item.contract.planner_context() for item in decisions[:2])
    assert rounds[0][0] is not rounds[1][0]
    assert progress.status.value == "completed"


def test_mea_round_limit_blocks_without_manufacturing_completion(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    config = AgentConfig(workspace=str(git_repo), max_rounds=1)
    orchestrator = Orchestrator(config, DeterministicProvider())
    issue = IssueSpec("Add normalize_whitespace", "Add a function to normalize whitespace in strings and tests", ["function exists", "pytest passes"])

    progress, rounds = orchestrator.run_persistent(issue)

    assert len(rounds) == 1
    assert progress.status.value == "blocked"
    assert [item.status for item in progress.requirements] == [
        RequirementStatus.COMPLETED, RequirementStatus.PENDING,
    ]


def test_persistent_run_stops_after_a_rejected_first_round(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    config = AgentConfig(workspace=str(git_repo))
    orchestrator = Orchestrator(config, FailureMockProvider())
    issue = IssueSpec("Add function", "Add a function and tests", ["R1", "R2"])

    progress, rounds = orchestrator.run_persistent(issue)

    # Under TEST_FAILED, multi-round allows bounded retry rounds until stagnation or failure-cap halts.
    assert 1 <= len(rounds) < config.max_rounds
    assert [item.status for item in progress.requirements] == [RequirementStatus.PENDING, RequirementStatus.PENDING]
    assert progress.status.value == "blocked"
    assert progress.rounds[-1].stop_reason in {"stagnation", "budget_exhausted"}


def test_multi_round_run_exposes_one_trace_per_round_and_run_summary(git_repo: Path):
    (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
    issue = IssueSpec("Add normalize_whitespace", "Add a function to normalize whitespace in strings and tests", ["function exists", "pytest passes"])

    progress, _ = orchestrator.run_persistent(issue)
    trace = orchestrator.last_run_trace

    assert trace is not None
    assert trace.task_id == progress.task_id
    assert trace.rounds_attempted == 2
    assert trace.final_outcome == "completed"
    assert trace.llm_calls == 0
    assert trace.tool_actions == sum(round_trace.tool_calls for round_trace in trace.rounds)
    assert trace.input_tokens is None
    assert trace.output_tokens is None
    assert trace.total_tokens is None
    assert [item.newly_verified_requirements for item in trace.rounds] == [1, 1]
    assert [item.pending_requirements for item in trace.rounds] == [2, 1]
    assert [item.pending_requirement_ids for item in trace.rounds] == [["R1", "R2"], ["R2"]]
    assert [item.verification_result for item in trace.rounds] == ["verified", "verified"]
    assert trace.provider_latency_ms is None
    assert len(progress.rounds) == trace.rounds_attempted


def test_provider_usage_is_aggregated_from_measured_multi_round_calls(git_repo: Path):
    from agent.llm.base import LLMResponse

    (git_repo / "src").mkdir()
    (git_repo / "tests").mkdir()
    (git_repo / "tests" / "test_smoke.py").write_text("def test_smoke():\n    assert True\n", encoding="utf-8")
    (git_repo / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npythonpath = ['.']\n",
        encoding="utf-8",
    )

    class MeasuredTwoRoundProvider:
        def __init__(self):
            self.plan_contexts = []
            self.plan_count = 0

        def propose_plan(self, issue, snapshot, state, budget, response_schema):
            self.plan_contexts.append(state.transient["persistent_context"])
            self.plan_count += 1
            requirement_id = "R1" if "Current round requirement (R1)" in issue.description else "R2"
            path = f"src/{requirement_id.lower()}.py"
            return LLMResponse(
                content={"steps": [{
                    "step_id": "implementation", "objective": f"Implement {requirement_id}",
                    "dependencies": [], "expected_files": [path], "action_type": "write_file",
                    "acceptance_checks": [f"{requirement_id} exists"], "risk_level": "low",
                    "estimated_cost": 1,
                }]},
                prompt_tokens=10 * self.plan_count, output_tokens=3, total_tokens=10 * self.plan_count + 3,
                duration_ms=100.0 + self.plan_count, provider="test-provider", model="test-model",
                usage_available=True,
            )

        def propose_action(self, issue, step, snapshot, state):
            path = step.expected_files[0]
            return LLMResponse(
                content={"type": "write_file", "path": path, "content": f"value = {path!r}\n"},
                prompt_tokens=5, output_tokens=2, total_tokens=7, duration_ms=50.0,
                provider="test-provider", model="test-model", usage_available=True,
            )

    provider = MeasuredTwoRoundProvider()
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama"), provider)
    original_load = orchestrator.store.load_progress
    loaded_snapshots = []

    def recording_load(task_id):
        loaded = original_load(task_id)
        loaded_snapshots.append(loaded.to_dict())
        return loaded

    orchestrator.store.load_progress = recording_load
    issue = IssueSpec("Write files", "Implement two independent files", ["A exists", "B exists"])

    progress, _ = orchestrator.run_persistent(issue)
    trace = orchestrator.last_run_trace

    assert progress.status.value == "completed"
    assert trace is not None
    assert trace.llm_calls == 4
    assert trace.input_tokens == 40
    assert trace.output_tokens == 10
    assert trace.total_tokens == 50
    assert trace.provider_latency_ms == 303.0
    assert [item.llm_calls for item in trace.rounds] == [2, 2]
    assert [item.input_tokens for item in trace.rounds] == [15, 25]
    assert [item.output_tokens for item in trace.rounds] == [5, 5]
    assert [item.provider_latency_ms for item in trace.rounds] == [151.0, 152.0]
    assert trace.tool_actions == 4
    assert provider.plan_contexts[1]["pending_requirements"] == [
        {"requirement_id": "R2", "description": "B exists"},
    ]
    assert len(loaded_snapshots) == 2
    assert [item["status"] for item in loaded_snapshots[0]["requirements"]] == [
        "completed", "pending",
    ]


def test_orchestrator_multiply_task_completed(git_repo: Path):
    """Verify multiply(a, b) task runs through all phases to COMPLETED and tests pass."""
    (git_repo / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npythonpath = ['.']\n",
        encoding="utf-8",
    )
    (git_repo / "src").mkdir()
    (git_repo / "tests").mkdir()
    (git_repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (git_repo / "tests" / "__init__.py").write_text("", encoding="utf-8")

    config = AgentConfig(workspace=str(git_repo))
    orchestrator = Orchestrator(config, DeterministicProvider())

    issue = IssueSpec(
        title="Add multiply function",
        description="Add a utility function multiply(a, b) and tests",
        acceptance_criteria=["function exists", "pytest passes"],
    )

    state, obs = orchestrator.run(issue)

    assert state.status == Lifecycle.COMPLETED
    assert state.completed_steps == ["implementation", "test"]
    assert state.transient["verification_result"]["verified"] is True

    # Verify created files exist and contain multiply implementation & tests
    utils_file = git_repo / "src" / "utils.py"
    test_file = git_repo / "tests" / "test_utils.py"
    assert utils_file.exists()
    assert test_file.exists()
    assert "def multiply(a" in utils_file.read_text(encoding="utf-8")
    assert "assert multiply(3, 4) == 12" in test_file.read_text(encoding="utf-8")

    # Verify tests pass when run directly
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp=.pytest_tmp"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Verify git status shows modified/untracked files
    repo = orchestrator.repository
    assert "src/utils.py" in repo.changed_files()
    assert "tests/test_utils.py" in repo.changed_files()


def test_orchestrator_blocks_when_independent_verifier_rejects_repository_state(git_repo: Path):
    (git_repo / "src").mkdir()
    (git_repo / "tests").mkdir()
    (git_repo / "src" / "app.py").write_text("original = True\n", encoding="utf-8")
    (git_repo / "tests" / "test_smoke.py").write_text("def test_smoke():\n    assert True\n", encoding="utf-8")
    (git_repo / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npythonpath = ['.']\n",
        encoding="utf-8",
    )

    class WriteProvider:
        def propose_action(self, issue, step, snapshot, state):
            return {"type": "write_file", "path": "src/app.py", "content": "value = 1\n"}

    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), WriteProvider())
    write_file = orchestrator.repository.write_file

    def write_incorrect_state(path, content):
        result = write_file(path, content)
        (git_repo / path).write_text("value = 2\n", encoding="utf-8")
        return result

    with mock.patch.object(orchestrator.repository, "write_file", side_effect=write_incorrect_state):
        state, observations = orchestrator.run(IssueSpec(
            "Set a value", "Set the value in src/app.py", ["the value is written"],
        ))

    assert observations.results[-1].operation == "run_command"
    assert observations.results[-1].success
    assert state.status == Lifecycle.BLOCKED
    assert state.transient["verification_result"]["status"] == "rejected"
    assert "repository content" in " ".join(state.transient["verification_result"]["failures"])


class StructuredPlanAndActionProvider:
    def __init__(self):
        self.plan_calls = 0
        self.action_calls = 0

    def propose_plan(self, issue, snapshot, state, budget, response_schema):
        self.plan_calls += 1
        return LLMResponse(
            content={"steps": [
                {
                    "step_id": "implementation", "objective": "Implement multiply(a, b)",
                    "dependencies": [], "expected_files": ["src/utils.py"],
                    "action_type": "write_file", "acceptance_checks": ["product is returned"],
                    "risk_level": "low", "estimated_cost": 1,
                },
                {
                    "step_id": "test", "objective": "Add unit tests for multiply(a, b)",
                    "dependencies": ["implementation"], "expected_files": ["tests/test_utils.py"],
                    "action_type": "write_file", "acceptance_checks": ["pytest passes"],
                    "risk_level": "low", "estimated_cost": 1,
                },
            ]},
            prompt_tokens=11, output_tokens=17, total_tokens=28,
            duration_ms=125.0, model="mock-qwen", provider="mock-ollama", usage_available=True,
        )

    def propose_action(self, issue, step, snapshot, state):
        self.action_calls += 1
        if step.step_id == "implementation":
            action = {
                "type": "write_file", "path": "src/utils.py",
                "content": "def multiply(a, b):\n    return a * b\n",
            }
            prompt_tokens, output_tokens = 5, 7
        else:
            action = {
                "type": "write_file", "path": "tests/test_utils.py",
                "content": (
                    "from src.utils import multiply\n\n\n"
                    "def test_multiply():\n"
                    "    assert multiply(3, 4) == 12\n"
                    "    assert multiply(-2, 3) == -6\n"
                ),
            }
            prompt_tokens, output_tokens = 6, 8
        return LLMResponse(
            content=action, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            total_tokens=prompt_tokens + output_tokens, duration_ms=75.0,
            model="mock-qwen", provider="mock-ollama", usage_available=True,
        )


def test_orchestrator_uses_provider_for_plan_and_records_actual_usage(git_repo: Path):
    (git_repo / "src").mkdir()
    (git_repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (git_repo / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\npythonpath = ['.']\n",
        encoding="utf-8",
    )
    provider = StructuredPlanAndActionProvider()
    config = AgentConfig(workspace=str(git_repo), provider="ollama")
    orchestrator = Orchestrator(config, provider)
    issue = IssueSpec(
        "Add multiply", "Add multiply(a, b) and a unit test",
        ["returns the product of its arguments", "pytest passes"],
    )

    state, observations = orchestrator.run(issue)

    assert state.status == Lifecycle.COMPLETED, state.transient.get("error")
    assert orchestrator.planner.provider is provider
    assert provider.plan_calls == 1
    assert provider.action_calls == 2
    assert state.budget.llm_calls == 3
    assert state.budget.actual_input_tokens == 22
    assert state.budget.actual_output_tokens == 32
    assert state.budget.actual_tokens == 54
    assert state.budget.estimated_tokens == 0
    assert [item["purpose"] for item in state.transient["llm_usage"]] == [
        "planning", "action", "action",
    ]
    assert observations.results[-1].success is True
    assert state.transient["verification_result"]["status"] == "verified"

    events = [json.loads(line) for line in (
        git_repo / ".agent-state" / "events.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    plan_event = next(event for event in events if event["event_type"] == "plan_created")
    assert plan_event["payload"]["llm_usage"]["purpose"] == "planning"
    assert plan_event["payload"]["llm_usage"]["plan_valid"] is True
    step_events = [event for event in events if event["event_type"] == "step_executed"]
    assert all(event["payload"]["llm_usage"]["purpose"] == "action" for event in step_events)


def test_ollama_planning_failure_does_not_fall_back_to_deterministic(git_repo: Path):
    from agent.errors import LLMConnectionError

    class OfflineProvider:
        action_calls = 0

        def propose_plan(self, issue, snapshot, state, budget, response_schema):
            raise LLMConnectionError("Ollama is offline")

        def propose_action(self, issue, step, snapshot, state):
            self.action_calls += 1
            return {"type": "finish", "message": "unexpected fallback"}

    provider = OfflineProvider()
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama"), provider)
    state, _ = orchestrator.run(IssueSpec("Add multiply", "Add a multiply function"))

    assert state.status == Lifecycle.FAILED
    assert state.plan is None
    assert "Ollama is offline" in state.transient["error"]
    assert provider.action_calls == 0
    assert state.transient["last_llm_usage"]["success"] is False

