"""Offline unit tests covering all 6 V2 Bundle 1 surgical fixes."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from agent.benchmarks import swebench
from agent.errors import ActionValidationError, LLMConnectionError, RepositoryError
from agent.executor import Executor, _observed_target_anchors
from agent.llm.base import LLMResponse
from agent.llm.gemini import GeminiProvider
from agent.llm.ollama import ACTION_RESPONSE_SCHEMA, OllamaProvider, _previous_action_error_block, action_response_schema
from agent.manager import BoundedExecutionContract, ControlDecisionKind, MEAManager
from agent.models import (
    AgentConfig,
    BudgetLedger,
    ExecutionOutcomeKind,
    ExecutionRecord,
    InvalidationReason,
    IssueSpec,
    Lifecycle,
    ObservationBundle,
    Plan,
    PlanStep,
    RepositorySnapshot,
    StepStatus,
    TaskState,
    ToolResult,
)
from agent.orchestrator import Orchestrator
from agent.planner import PlanValidationError, Planner, plan_response_schema
from agent.replanning import ReplanDecisionKind, ReplanningController
from agent.state.progress import create_progress_state
from agent.tools.command_runner import CommandRunner
from agent.tools.repository import RepositoryAdapter, _nearest_candidate_hint
from agent.verifier import HostTestStatus, Verifier


# ---------------------------------------------------------------------------
# 1. Dynamic Executor Schema Pinning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action_type", "expected_required"),
    [
        ("edit_file", ["type", "path", "edits"]),
        ("write_file", ["type", "path", "content"]),
        ("finish", ["type", "message"]),
    ],
)
def test_action_response_schema_narrows_to_single_action_type(action_type: str, expected_required: list[str]):
    schema = action_response_schema(action_type)
    assert "anyOf" not in schema
    assert schema["properties"]["type"]["enum"] == [action_type]
    assert schema["required"] == expected_required
    assert schema["additionalProperties"] is False


def test_action_response_schema_default_and_invalid_type():
    full = action_response_schema(None)
    assert full == ACTION_RESPONSE_SCHEMA
    assert full is not ACTION_RESPONSE_SCHEMA
    assert len(full["anyOf"]) == 5
    with pytest.raises(ValueError, match="unsupported expected_action_type"):
        action_response_schema("delete_file")


@pytest.mark.parametrize("action_type", ["edit_file", "write_file", "finish"])
def test_gemini_propose_action_uses_narrowed_sanitized_schema_without_max_output_tokens(action_type: str):
    class FakeModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                text='{"type":"finish","message":"ok"}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=5,
                    candidates_token_count=2,
                    thoughts_token_count=3,
                    total_token_count=10,
                ),
                model_version="gemini-3.8-flash",
            )

    client = SimpleNamespace(models=FakeModels())
    provider = GeminiProvider(client=client, thinking_level="medium")
    issue = IssueSpec("Fix bug", "Fix bug in module")
    step = PlanStep("step-1", "Modify module", expected_files=["src/mod.py"], action_type=action_type)
    snapshot = RepositorySnapshot(".", ["src/mod.py"], {}, "clean", None, "clean", None)

    provider.propose_action(issue, step, snapshot, TaskState(issue))

    config = client.models.calls[0]["config"]
    assert "max_output_tokens" not in config
    schema = config["response_schema"]
    assert schema["properties"]["type"]["enum"] == [action_type]
    assert "anyOf" not in schema
    assert "additionalProperties" not in schema
    if action_type == "edit_file":
        assert "additionalProperties" not in schema["properties"]["edits"]["items"]


def test_executor_action_validation_error_includes_expected_type_and_file_existence(tmp_path: Path):
    (tmp_path / "existing.py").write_text("x = 1\n", encoding="utf-8")
    repo = RepositoryAdapter(tmp_path)
    issue = IssueSpec("Edit", "Update existing file")
    step = PlanStep(
        "step-1",
        "Edit existing file",
        expected_files=["existing.py", "missing.py"],
        action_type="edit_file",
    )
    state = TaskState(issue, plan=Plan(issue.issue_id, [step]))

    class WrongActionProvider:
        def propose_action(self, *args):
            return {"type": "write_file", "path": "existing.py", "content": "x = 2\n"}

    with pytest.raises(ActionValidationError) as raised:
        Executor(repo, WrongActionProvider()).execute_next(
            state, repo.inspect(), ObservationBundle(state.task_id),
        )

    msg = str(raised.value)
    assert "expected action_type='edit_file'" in msg
    assert "existing.py (exists=True)" in msg
    assert "missing.py (exists=False)" in msg


# ---------------------------------------------------------------------------
# 2. Full-Repo Path Visibility Before Scoring
# ---------------------------------------------------------------------------


def test_snapshot_defaults_and_py_prioritization_and_cache_dirs(tmp_path: Path):
    assert AgentConfig(workspace=str(tmp_path)).max_snapshot_files == 2500
    assert RepositoryAdapter(tmp_path).max_snapshot_files == 2500

    for idx in range(8):
        (tmp_path / f"asset_{idx:02}.json").write_text("{}", encoding="utf-8")
    for idx in range(3):
        (tmp_path / f"mod_{idx}.py").write_text("x = 1\n", encoding="utf-8")
    for ignored in (".tox", ".eggs", ".mypy_cache", ".ruff_cache"):
        (tmp_path / ignored).mkdir()
        (tmp_path / ignored / "junk.py").write_text("junk = True\n", encoding="utf-8")

    repo = RepositoryAdapter(tmp_path, max_snapshot_files=5)
    snapshot = repo.inspect()
    assert len(snapshot.files) == 5
    assert snapshot.files[:3] == ["mod_0.py", "mod_1.py", "mod_2.py"]
    assert not any(
        any(part in {".tox", ".eggs", ".mypy_cache", ".ruff_cache"} for part in Path(p).parts)
        for p in snapshot.files
    )


def test_planner_and_executor_preserve_full_file_list_for_scoring_past_100(tmp_path: Path):
    target_path = "pkg/deep/special_target.py"
    files = [f"docs/filler_{idx:03}.txt" for idx in range(220)] + [target_path] + [
        f"docs/tail_{idx:02}.txt" for idx in range(25)
    ]
    issue = IssueSpec("Fix special_target", "Fix bug in pkg/deep/special_target.py")
    snapshot = RepositorySnapshot(str(tmp_path), files, {}, "clean", None, "clean", None)
    state = TaskState(issue, budget=BudgetLedger(max_token_estimate=200_000))

    seen_plan_files: list[str] = []
    seen_action_files: list[str] = []

    class CaptureProvider:
        def propose_plan(self, issue_arg, snap_arg, state_arg, budget_arg, schema_arg):
            seen_plan_files.extend(snap_arg.files)
            return {
                "steps": [{
                    "step_id": "s1",
                    "objective": "Edit pkg/deep/special_target.py",
                    "dependencies": [],
                    "expected_files": [target_path],
                    "action_type": "edit_file",
                    "acceptance_checks": ["file updated"],
                    "risk_level": "low",
                    "estimated_cost": 1,
                }],
            }

        def propose_action(self, issue_arg, step_arg, snap_arg, state_arg):
            seen_action_files.extend(snap_arg.files)
            return {"type": "finish", "message": "done"}

    plan = Planner(CaptureProvider(), context_mode="compact").create_plan(issue, snapshot, state)
    assert len(seen_plan_files) == len(files)
    assert target_path in seen_plan_files

    state.plan = plan
    repo = RepositoryAdapter(tmp_path)
    Executor(repo, CaptureProvider(), context_mode="compact").execute_next(
        state, snapshot, ObservationBundle(state.task_id),
    )
    assert len(seen_action_files) == len(files)
    assert target_path in seen_action_files

    plan_msgs = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)
    action_msgs = OllamaProvider.build_action_messages(issue, plan.steps[0], snapshot, state)
    assert target_path in plan_msgs[1]["content"]
    assert target_path in action_msgs[1]["content"]


# ---------------------------------------------------------------------------
# 3. Larger, Honest, Windowed File Context & Adaptive Tier-0 Invariance
# ---------------------------------------------------------------------------


def test_large_file_reading_windowed_excerpt_and_honest_headers(tmp_path: Path):
    assert AgentConfig(workspace=str(tmp_path)).max_file_bytes == 500_000
    assert RepositoryAdapter(tmp_path).max_file_bytes == 500_000

    # >100 KB file can be read by default RepositoryAdapter
    large_ok = tmp_path / "over_100k.py"
    large_ok.write_text("# header\n" + ("x = 1\n" * 25_000), encoding="utf-8")
    repo = RepositoryAdapter(tmp_path)
    assert len(repo.read_file("over_100k.py")) > 100_000

    # ~9.7 KB file fits within the 12,000-char executor budget without truncation
    medium_file = tmp_path / "medium.py"
    medium_content = "".join(f"line_{i} = {i}\n" for i in range(700))
    assert 8_000 < len(medium_content) < 12_000
    medium_file.write_text(medium_content, encoding="utf-8")

    issue_med = IssueSpec("Medium edit", "Update medium.py")
    step_med = PlanStep("s1", "Edit medium.py", expected_files=["medium.py"], action_type="edit_file")
    state_med = TaskState(issue_med, plan=Plan(issue_med.issue_id, [step_med]), budget=BudgetLedger(max_token_estimate=200_000))
    captured_med: list[RepositorySnapshot] = []

    class CaptureActionProvider:
        def propose_action(self, issue_arg, step_arg, snap_arg, state_arg):
            captured_med.append(snap_arg)
            return {"type": "finish", "message": "done"}

    Executor(repo, CaptureActionProvider()).execute_next(
        state_med, repo.inspect(), ObservationBundle(state_med.task_id),
    )
    assert captured_med[0].target_file_contents["medium.py"] == medium_content
    assert captured_med[0].target_file_notes == {}

    # ~60 KB file exceeds 32,000-char budget: anchored excerpt around target symbol
    lines = [f"# filler line {i:04d} padding padding padding padding\n" for i in range(1, 1201)]
    lines[799] = "def frobnicate_widget_value(item):\n"
    lines[800] = "    return item * 42\n"
    huge_file = tmp_path / "huge.py"
    huge_file.write_text("".join(lines), encoding="utf-8")

    # Binary and >500 KB files produce explicit target_file_notes
    (tmp_path / "binary.bin").write_bytes(b"\xff\xfe\x00\x80")
    (tmp_path / "too_big.py").write_bytes(b"a" * 510_000)

    issue_huge = IssueSpec("Fix frobnicate_widget_value", "Bug inside frobnicate_widget_value")
    step_huge = PlanStep(
        "s1",
        "Fix frobnicate_widget_value",
        expected_files=["huge.py", "missing.py", "binary.bin", "too_big.py"],
        action_type="edit_file",
    )
    state_huge = TaskState(
        issue_huge,
        plan=Plan(issue_huge.issue_id, [step_huge]),
        budget=BudgetLedger(max_token_estimate=200_000),
    )
    captured_huge: list[RepositorySnapshot] = []

    class CaptureHugeProvider:
        def propose_action(self, issue_arg, step_arg, snap_arg, state_arg):
            captured_huge.append(snap_arg)
            return {"type": "finish", "message": "done"}

    Executor(repo, CaptureHugeProvider()).execute_next(
        state_huge, repo.inspect(), ObservationBundle(state_huge.task_id),
    )
    snap_huge = captured_huge[0]
    excerpt = snap_huge.target_file_contents["huge.py"]
    assert len(excerpt) <= 12_000
    assert excerpt.startswith("# [EXCERPT: lines ")
    assert "; file truncated to fit budget]" in excerpt
    assert "def frobnicate_widget_value(item):" in excerpt
    assert "excerpt (" in snap_huge.target_file_notes["huge.py"]
    assert "does not exist" in snap_huge.target_file_notes["missing.py"]
    assert "binary or non-UTF-8" in snap_huge.target_file_notes["binary.bin"]
    assert "exceeds max_file_bytes" in snap_huge.target_file_notes["too_big.py"]

    for mode in ("baseline", "compact"):
        state_huge.transient["context_mode"] = mode
        rendered = OllamaProvider.build_action_messages(issue_huge, step_huge, snap_huge, state_huge)[1]["content"]
        assert "preserved in full" not in rendered
        assert "partial excerpts or missing/unreadable targets noted below" in rendered
        assert "Target File Status:" in rendered

    state_med.transient["context_mode"] = "compact"
    rendered_full = OllamaProvider.build_action_messages(issue_med, step_med, captured_med[0], state_med)[1]["content"]
    assert "preserved in full" not in rendered_full
    assert "(full contents):" in rendered_full


def test_adaptive_tier_zero_matches_compact_identically():
    issue = IssueSpec("Parser bug", "Fix bug in src/parser.py", ["tests pass"])
    snapshot = RepositorySnapshot(
        ".",
        ["src/parser.py", "tests/test_parser.py"],
        {"AGENTS.md": "Run tests."},
        "clean",
        None,
        "clean",
        ["python", "-m", "pytest", "-q"],
        {"src/parser.py": "def parse(x):\n    return x\n"},
    )
    step = PlanStep("s1", "Edit src/parser.py", expected_files=["src/parser.py"], action_type="edit_file")

    compact_state = TaskState(issue)
    compact_state.transient["context_mode"] = "compact"
    adaptive_state = TaskState(issue)
    adaptive_state.transient["context_mode"] = "adaptive"
    adaptive_state.transient["adaptive_tier"] = 0

    assert OllamaProvider.build_plan_messages(issue, snapshot, compact_state, compact_state.budget) == (
        OllamaProvider.build_plan_messages(issue, snapshot, adaptive_state, adaptive_state.budget)
    )
    assert OllamaProvider.build_action_messages(issue, step, snapshot, compact_state) == (
        OllamaProvider.build_action_messages(issue, step, snapshot, adaptive_state)
    )


# ---------------------------------------------------------------------------
# 4. Error-Aware In-Stage Retries & Replanning Fixes
# ---------------------------------------------------------------------------


def test_replanning_classification_seen_registration_and_503_exemption(tmp_path: Path):
    repo = RepositoryAdapter(tmp_path)
    verifier = Verifier()
    config = AgentConfig(workspace=str(tmp_path))
    contract = BoundedExecutionContract("t1", 1, "issue", "fix bug", ["R1"], ["passes"], [], [])
    plan = Plan("issue", [PlanStep("s1", "Edit target.py", expected_files=["target.py"], action_type="edit_file")])
    state = TaskState(IssueSpec("Fix", "Fix", issue_id="issue"), plan=plan)
    snapshot = repo.inspect()

    controller = ReplanningController(config, verifier, state=state, contract=contract, snapshot=snapshot)

    # Plan v1 is registered in _seen upon initialization, so identical candidate on Replan #1 is rejected
    identical = Plan("issue", [PlanStep("s1", "Edit target.py", expected_files=["target.py"], action_type="edit_file")])
    errors = controller.validate_candidate(identical, state, contract, snapshot)
    assert "candidate repeats an equivalent strategy in an unchanged environment" in errors

    # Retryable single-step failures
    not_found_rec = ExecutionRecord(
        "s1", ["target.py"], {"type": "edit_file", "path": "target.py"}, None,
        ToolResult("edit_file", False, stderr="edit 0 old_text was not found in target file"),
    )
    multi_match_rec = ExecutionRecord(
        "s1", ["target.py"], {"type": "edit_file", "path": "target.py"}, None,
        ToolResult("edit_file", False, stderr="edit 0 old_text was found multiple times (2 matches) at lines 1, 5"),
    )
    for rec in (not_found_rec, multi_match_rec):
        outcome = controller.classify(rec)
        assert outcome.retryable is True
        assert controller.decide(outcome, None) == ReplanDecisionKind.RETRY

    val_err = ActionValidationError("bad shape", step_id="s1")
    val_outcome = controller.classify(None, None, val_err)
    assert val_outcome.retryable is True
    assert controller.decide(val_outcome, None) == ReplanDecisionKind.RETRY

    # Transient LLMConnectionError (HTTP 503) is retryable and exempt from duplicate-plan rejection
    err_503 = LLMConnectionError("Gemini API transient API error (HTTP 503) after 6 attempts")
    outcome_503 = controller.classify(None, None, err_503, step_id="s2")
    assert outcome_503.kind == ExecutionOutcomeKind.RECOVERABLE_FAILURE
    assert outcome_503.reason == InvalidationReason.TRANSIENT_PROVIDER
    assert outcome_503.retryable is True
    assert controller.decide(outcome_503, None) == ReplanDecisionKind.RETRY
    assert controller.decide(outcome_503, None) == ReplanDecisionKind.REPLAN
    assert controller.validate_candidate(identical, state, contract, snapshot, outcome=outcome_503) == []


def test_orchestrator_injects_prior_edit_error_into_retry_and_recovers_without_replan(git_repo: Path):
    (git_repo / "src").mkdir()
    (git_repo / "tests").mkdir()
    (git_repo / "src" / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (git_repo / "tests" / "test_app.py").write_text(
        "from src.app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8",
    )
    (git_repo / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths=['tests']\npythonpath=['.']\n", encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "base"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    seen_prompts: list[str] = []

    class RetryAwareProvider:
        def __init__(self):
            self.plan_calls = 0
            self.action_calls = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.plan_calls += 1
            return {
                "steps": [{
                    "step_id": "fix-add",
                    "objective": "Fix add() in src/app.py",
                    "dependencies": [],
                    "expected_files": ["src/app.py"],
                    "action_type": "edit_file",
                    "acceptance_checks": ["src/app.py updated"],
                    "risk_level": "low",
                    "estimated_cost": 1,
                }],
            }

        def propose_action(self, issue, step, snapshot, state):
            self.action_calls += 1
            prompt = OllamaProvider.build_action_messages(issue, step, snapshot, state)[1]["content"]
            seen_prompts.append(prompt)
            if self.action_calls == 1:
                return {
                    "type": "edit_file",
                    "path": "src/app.py",
                    "edits": [{"old_text": "return a * b", "new_text": "return a + b"}],
                }
            return {
                "type": "edit_file",
                "path": "src/app.py",
                "edits": [{"old_text": "return a - b", "new_text": "return a + b"}],
            }

    provider = RetryAwareProvider()
    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama"), provider)
    progress, rounds = orchestrator.run_persistent(IssueSpec("Fix add", "add(2, 3) should return 5", ["tests pass"]))

    assert rounds[0][0].status == Lifecycle.COMPLETED
    assert progress.requirements[0].status.value == "completed"
    assert provider.plan_calls == 1
    assert provider.action_calls == 2
    assert "Previous Attempt Error" not in seen_prompts[0]
    assert "Previous Attempt Error (fix this in your next action):" in seen_prompts[1]
    assert "old_text was not found" in seen_prompts[1]


# ---------------------------------------------------------------------------
# 5. Resilient edit_file & Planner Prompt Hygiene
# ---------------------------------------------------------------------------


def test_edit_file_preserves_crlf_and_lf_and_verifier_accepts(git_repo: Path):
    crlf_path = git_repo / "crlf.py"
    crlf_path.write_bytes(b"def f():\r\n    return 1\r\n")
    lf_path = git_repo / "lf.py"
    lf_path.write_bytes(b"def g():\n    return 1\n")

    repo = RepositoryAdapter(git_repo)
    before_crlf = repo.read_file("crlf.py")
    res_crlf = repo.edit_file("crlf.py", [{"old_text": "def f():\n    return 1", "new_text": "def f():\n    return 2"}])
    assert res_crlf.success
    assert crlf_path.read_bytes() == b"def f():\r\n    return 2\r\n"

    record = ExecutionRecord(
        "s1", ["crlf.py"],
        {"type": "edit_file", "path": "crlf.py", "edits": [{"old_text": "def f():\n    return 1", "new_text": "def f():\n    return 2"}]},
        before_crlf, res_crlf,
    )
    verification = Verifier().verify(repo, [record], ToolResult("run_command", True, exit_code=0))
    assert verification.verified is True

    res_lf = repo.edit_file("lf.py", [{"old_text": "return 1", "new_text": "return 2"}])
    assert res_lf.success
    assert lf_path.read_bytes() == b"def g():\n    return 2\n"


def test_edit_file_reports_exact_1_based_line_numbers_on_multi_match(git_repo: Path):
    target = git_repo / "multi.py"
    target.write_text("alpha\ntarget_line\nbeta\ngamma\ntarget_line\ndelta\nepsilon\ntarget_line\n", encoding="utf-8")
    repo = RepositoryAdapter(git_repo)

    res = repo.edit_file("multi.py", [{"old_text": "target_line", "new_text": "updated"}])
    assert not res.success
    assert "3 matches" in res.stderr
    assert "lines 2, 5, 8" in res.stderr


def test_edit_file_trailing_whitespace_fallback_only_when_unique(git_repo: Path):
    unique = git_repo / "ws_unique.py"
    unique.write_text("def foo():   \n    x = 1  \n    return x\n", encoding="utf-8")
    ambiguous = git_repo / "ws_multi.py"
    ambiguous.write_text("    x = 1  \nother\n    x = 1   \n", encoding="utf-8")

    repo = RepositoryAdapter(git_repo)
    res_ok = repo.edit_file("ws_unique.py", [{"old_text": "def foo():\n    x = 1", "new_text": "def foo():\n    x = 2"}])
    assert res_ok.success
    assert unique.read_text(encoding="utf-8") == "def foo():\n    x = 2\n    return x\n"

    before_ambiguous = ambiguous.read_text(encoding="utf-8")
    res_ambig = repo.edit_file("ws_multi.py", [{"old_text": "    x = 1", "new_text": "    x = 2"}])
    assert not res_ambig.success
    assert "lines 1, 3" in res_ambig.stderr
    assert ambiguous.read_text(encoding="utf-8") == before_ambiguous

    res_none = repo.edit_file("ws_unique.py", [{"old_text": "does_not_exist_anywhere", "new_text": "z"}])
    assert not res_none.success
    assert "not found" in res_none.stderr


def test_planner_prompts_forbid_throwaway_reproduction_scripts():
    issue = IssueSpec("Fix bug", "Fix bug in pkg/core.py")
    snapshot = RepositorySnapshot(".", ["pkg/core.py"], {}, "clean", None, "clean", None)
    for mode in ("baseline", "compact"):
        state = TaskState(issue)
        state.transient["context_mode"] = mode
        prompt = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)[1]["content"]
        assert "reproduce_issue.py" in prompt
        assert "do NOT create" in prompt


# ---------------------------------------------------------------------------
# 6. Windows Host Infra Hygiene
# ---------------------------------------------------------------------------


def test_command_runner_allowlists_sys_executable_pytest_and_longpaths_git(git_repo: Path):
    runner = CommandRunner(git_repo)
    with mock.patch("agent.tools.command_runner.subprocess.run") as fake_run:
        fake_run.return_value = subprocess.CompletedProcess([], 0, "", "")
        runner.run([sys.executable, "-m", "pytest", "-q"])
        assert fake_run.call_args.args[0] == [sys.executable, "-m", "pytest", "-q"]

        runner.run([sys.executable, "-m", "pytest"])
        assert fake_run.call_args.args[0] == [sys.executable, "-m", "pytest"]

        runner.run(["git", "status", "--short", "--branch"])
        assert fake_run.call_args.args[0][:3] == ["git", "-c", "core.longpaths=true"]

    with pytest.raises(RepositoryError, match="only be used to invoke pytest"):
        runner.run([sys.executable, "-c", "print(1)"])


def test_orchestrator_fallback_test_command_uses_sys_executable(git_repo: Path):
    (git_repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "init"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    class SingleWriteProvider:
        def propose_plan(self, issue, snapshot, state, budget, schema):
            return {
                "steps": [{
                    "step_id": "s1",
                    "objective": "Update app.py",
                    "dependencies": [],
                    "expected_files": ["app.py"],
                    "action_type": "edit_file",
                    "acceptance_checks": ["updated"],
                    "risk_level": "low",
                    "estimated_cost": 1,
                }],
            }

        def propose_action(self, issue, step, snapshot, state):
            return {
                "type": "edit_file",
                "path": "app.py",
                "edits": [{"old_text": "x = 1", "new_text": "x = 2"}],
            }

    orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama"), SingleWriteProvider())
    seen_commands: list[list[str]] = []

    def fake_run_command(args, timeout=None):
        seen_commands.append(list(args))
        return ToolResult("run_command", True, exit_code=0)

    orchestrator.repository.run_command = fake_run_command
    orchestrator.run_persistent(IssueSpec("Update", "Update app.py", ["updated"]))
    assert [sys.executable, "-m", "pytest", "-q"] in seen_commands


def test_swebench_git_invocations_pass_core_longpaths_true(tmp_path: Path, monkeypatch):
    calls: list[list[str]] = []

    def fake_subprocess_run(cmd, **kwargs):
        calls.append(list(cmd))
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "a" * 40 + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(swebench.subprocess, "run", fake_subprocess_run)
    task = swebench.SWEbenchTask("sample__repo-123", "sample/repo", "a" * 40, "Fix bug")
    with swebench.IsolatedSWEbenchWorkspace(task, parent=tmp_path):
        pass

    clone_cmd = next(cmd for cmd in calls if "clone" in cmd)
    assert clone_cmd[:3] == ["git", "-c", "core.longpaths=true"]
    assert "-c" in clone_cmd and "core.longpaths=true" in clone_cmd[3:]
    for cmd in calls:
        assert cmd[:3] == ["git", "-c", "core.longpaths=true"]


# ---------------------------------------------------------------------------
# 7. Token-Efficiency & Validation Schema Hardening
# ---------------------------------------------------------------------------


def test_raw_fenced_target_file_rendering_avoids_json_escaping():
    issue = IssueSpec("Fix bug", "Fix bug in src/mod.py")
    raw_code = 'def greet(name):\n    return f"hello {name}"\n'
    snapshot = RepositorySnapshot(
        ".", ["src/mod.py"], {}, "clean", None, "clean", None,
        target_file_contents={"src/mod.py": raw_code},
    )
    step = PlanStep("s1", "Edit src/mod.py", expected_files=["src/mod.py"], action_type="edit_file")
    for mode in ("compact", "baseline"):
        state = TaskState(issue)
        state.transient["context_mode"] = mode
        content = OllamaProvider.build_action_messages(issue, step, snapshot, state)[1]["content"]
        assert "--- src/mod.py ---\n```\n" + raw_code + "\n```" in content
        assert '\\"hello' not in content
        assert "\\ndef greet" not in content


def test_action_response_schema_tightening_and_gemini_schema_validation():
    from google.genai import types

    schema = action_response_schema("edit_file", expected_files=["src/mod.py", "src/mod.py"])
    assert schema["properties"]["path"] == {"type": "string", "enum": ["src/mod.py"]}
    assert schema["properties"]["edits"]["minItems"] == 1
    assert schema["properties"]["edits"]["items"]["properties"]["old_text"]["minLength"] == 1

    sanitized = GeminiProvider._gemini_response_schema(schema)
    assert "additionalProperties" not in sanitized
    assert "additionalProperties" not in sanitized["properties"]["edits"]["items"]
    validated = types.Schema.model_validate(sanitized)
    dumped = validated.model_dump(exclude_none=True, by_alias=True)
    assert dumped["properties"]["path"]["enum"] == ["src/mod.py"]
    assert dumped["properties"]["edits"]["minItems"] == 1


def test_replanning_normalizes_old_text_nearest_candidate_signatures(tmp_path: Path):
    repo = RepositoryAdapter(tmp_path)
    controller = ReplanningController(AgentConfig(workspace=str(tmp_path), max_safe_retries=1), Verifier())
    rec1 = ExecutionRecord(
        "s1", ["common.py"], {"type": "edit_file", "path": "common.py"}, None,
        ToolResult("edit_file", False, stderr="edit 0 old_text was not found in target file (nearest candidate at line 215: 'raise ShapeError(')"),
    )
    rec2 = ExecutionRecord(
        "s1", ["common.py"], {"type": "edit_file", "path": "common.py"}, None,
        ToolResult("edit_file", False, stderr="edit 0 old_text was not found in target file (nearest candidate at line 130: 'return')"),
    )
    out1 = controller.classify(rec1)
    out2 = controller.classify(rec2)
    assert out1.signature == out2.signature
    assert "nearest candidate" not in out1.signature
    assert "nearest candidate at line 215" in out1.detail
    assert controller.decide(out1, None) == ReplanDecisionKind.RETRY
    assert controller.decide(out2, None) == ReplanDecisionKind.REPLAN


def test_python_symbol_outline_multi_window_excerpt_and_non_py_invariance(tmp_path: Path):
    # 1. >24 KB Python file (vector.py-style): early __add__ + late _check_vector
    top_lines = [
        "class Vector:\n",
        "    def __add__(self, other):\n",
        "        other = _check_vector(other)\n",
        "        return self\n",
    ]
    mid_lines = []
    for idx in range(1, 550):
        if idx % 50 == 0:
            mid_lines.append(f"    def helper_{idx}(self, val):\n")
            mid_lines.append(f"        return val + {idx}\n")
        else:
            mid_lines.append(f"    # filler padding line {idx:04d} padding padding padding\n")
    bottom_lines = [
        "\n",
        "def _check_vector(other):\n",
        "    if not isinstance(other, Vector):\n",
        "        raise TypeError('A Vector must be supplied')\n",
        "    return other\n",
    ]
    vector_src = "".join(top_lines + mid_lines + bottom_lines)
    assert len(vector_src) > 24_000
    (tmp_path / "vector.py").write_text(vector_src, encoding="utf-8")

    # 2. >24 KB Python file (fields.py-style): tie-breaking favors early Field.__deepcopy__ over MultiValueField.__deepcopy__
    field_lines = [
        "class Field:\n",
        "    def __deepcopy__(self, memo):\n",
        "        return self\n",
    ]
    field_lines.extend(f"# padding line {idx:04d} padding padding padding padding\n" for idx in range(550))
    field_lines.extend([
        "class MultiValueField(Field):\n",
        "    def __deepcopy__(self, memo):\n",
        "        return super().__deepcopy__(memo)\n",
    ])
    fields_src = "".join(field_lines)
    assert len(fields_src) > 24_000
    (tmp_path / "fields.py").write_text(fields_src, encoding="utf-8")

    # 3. <= 12,000-char .py file and >12,000-char .txt file
    small_py = "def small_fn(x):\n    return x + 1\n"
    (tmp_path / "small.py").write_text(small_py, encoding="utf-8")
    large_txt = "".join(f"plain text line {idx:04d} padding padding padding\n" for idx in range(450))
    assert len(large_txt) > 12_000
    (tmp_path / "notes.txt").write_text(large_txt, encoding="utf-8")

    repo = RepositoryAdapter(tmp_path)

    class CaptureProvider:
        def __init__(self):
            self.snaps: list[RepositorySnapshot] = []

        def propose_action(self, issue_arg, step_arg, snap_arg, state_arg):
            self.snaps.append(snap_arg)
            return {"type": "finish", "message": "done"}

    cap = CaptureProvider()

    # Check vector.py multi-window excerpt without unseen symbol outline bait
    issue_vec = IssueSpec("Fix Vector.__add__", "Update __add__ and _check_vector in vector.py")
    step_vec = PlanStep("s1", "Edit Vector.__add__", expected_files=["vector.py"], action_type="edit_file")
    state_vec = TaskState(issue_vec, plan=Plan(issue_vec.issue_id, [step_vec]), budget=BudgetLedger(max_token_estimate=200_000))
    Executor(repo, cap).execute_next(state_vec, repo.inspect(), ObservationBundle(state_vec.task_id))
    vec_excerpt = cap.snaps[-1].target_file_contents["vector.py"]
    assert 10_000 < len(vec_excerpt) <= 12_000
    assert vec_excerpt.startswith("# [EXCERPT: lines ")
    assert "File symbol outline" not in vec_excerpt
    assert "# L1-" not in vec_excerpt
    assert "#   L" not in vec_excerpt
    assert "\n    def __add__(self, other):\n" in vec_excerpt
    assert "\ndef _check_vector(other):\n" in vec_excerpt
    assert "# ... [lines " in vec_excerpt
    assert "\n2: " not in vec_excerpt and "\n1: " not in vec_excerpt

    # Check adaptive tier-0 == compact invariance with truncated .py excerpt
    snap_vec = cap.snaps[-1]
    c_state = TaskState(issue_vec)
    c_state.transient["context_mode"] = "compact"
    a_state = TaskState(issue_vec)
    a_state.transient["context_mode"] = "adaptive"
    a_state.transient["adaptive_tier"] = 0
    assert OllamaProvider.build_action_messages(issue_vec, step_vec, snap_vec, c_state) == (
        OllamaProvider.build_action_messages(issue_vec, step_vec, snap_vec, a_state)
    )

    # Check fields.py favors earlier Field.__deepcopy__
    issue_fld = IssueSpec("Fix __deepcopy__", "Copy error_messages in __deepcopy__")
    step_fld = PlanStep("s1", "Edit __deepcopy__", expected_files=["fields.py"], action_type="edit_file")
    state_fld = TaskState(issue_fld, plan=Plan(issue_fld.issue_id, [step_fld]), budget=BudgetLedger(max_token_estimate=200_000))
    Executor(repo, cap).execute_next(state_fld, repo.inspect(), ObservationBundle(state_fld.task_id))
    fld_excerpt = cap.snaps[-1].target_file_contents["fields.py"]
    assert len(fld_excerpt) <= 12_000
    assert "File symbol outline" not in fld_excerpt
    assert "class Field:\n    def __deepcopy__(self, memo):" in fld_excerpt

    # Check small .py unchanged (no outline) and >12k .txt has no Python outline
    step_small = PlanStep("s1", "Edit small.py", expected_files=["small.py"], action_type="edit_file")
    state_small = TaskState(IssueSpec("Small", "Edit small"), plan=Plan("id1", [step_small]), budget=BudgetLedger(max_token_estimate=200_000))
    Executor(repo, cap).execute_next(state_small, repo.inspect(), ObservationBundle(state_small.task_id))
    assert cap.snaps[-1].target_file_contents["small.py"] == small_py
    assert "File symbol outline" not in cap.snaps[-1].target_file_contents["small.py"]

    step_txt = PlanStep("s1", "Edit notes.txt", expected_files=["notes.txt"], action_type="edit_file")
    state_txt = TaskState(IssueSpec("Txt", "Edit line 0400"), plan=Plan("id2", [step_txt]), budget=BudgetLedger(max_token_estimate=200_000))
    Executor(repo, cap).execute_next(state_txt, repo.inspect(), ObservationBundle(state_txt.task_id))
    txt_excerpt = cap.snaps[-1].target_file_contents["notes.txt"]
    assert len(txt_excerpt) <= 12_000
    assert "File symbol outline" not in txt_excerpt


# ---------------------------------------------------------------------------
# 8. Target Validation, Outline-Free Excerpts, & Round 2+ Diff Continuity
# ---------------------------------------------------------------------------


def test_plan_validation_rejects_empty_expected_files_on_mutations():
    issue = IssueSpec("Fix bug", "Fix bug in src/app.py")
    snapshot = RepositorySnapshot(".", ["src/app.py"], {}, "clean", None, "clean", None)

    for action_type in ("edit_file", "write_file"):
        bad_plan = Plan(issue.issue_id, [
            PlanStep("s1", "Run tests", expected_files=[], action_type=action_type),
        ])
        errors = bad_plan.validate()
        assert any("empty expected_files" in err and "tests run automatically" in err for err in errors)

        class EmptyExpectedProvider:
            def propose_plan(self, *args):
                return {
                    "steps": [{
                        "step_id": "s1",
                        "objective": "Run tests",
                        "dependencies": [],
                        "expected_files": [],
                        "action_type": action_type,
                        "acceptance_checks": ["passes"],
                        "risk_level": "low",
                        "estimated_cost": 1,
                    }],
                }

        with pytest.raises(PlanValidationError, match="empty expected_files"):
            Planner(EmptyExpectedProvider()).create_plan(issue, snapshot, TaskState(issue))

    # search_code with empty expected_files remains valid
    search_plan = Plan(issue.issue_id, [
        PlanStep("s1", "Search symbol", expected_files=[], action_type="search_code"),
    ])
    assert search_plan.validate() == []


def test_plan_validation_rejects_write_file_on_existing_files_only(tmp_path: Path):
    issue = IssueSpec("Fix bug", "Fix bug in django/template/base.py")
    existing = "django/template/base.py"
    snapshot = RepositorySnapshot(str(tmp_path), [existing], {}, "clean", None, "clean", None)

    class PlanProvider:
        def __init__(self, action_type: str, target: str):
            self.action_type = action_type
            self.target = target

        def propose_plan(self, *args):
            return {
                "steps": [{
                    "step_id": "s1",
                    "objective": "Update target",
                    "dependencies": [],
                    "expected_files": [self.target],
                    "action_type": self.action_type,
                    "acceptance_checks": ["updated"],
                    "risk_level": "low",
                    "estimated_cost": 1,
                }],
            }

    # Reject write_file targeting an existing file
    with pytest.raises(PlanValidationError, match="edit_file.*existing repository files"):
        Planner(PlanProvider("write_file", existing)).create_plan(issue, snapshot, TaskState(issue))

    # Allow write_file on a brand-new file and edit_file on an existing file
    new_plan = Planner(PlanProvider("write_file", "django/template/new_helper.py")).create_plan(
        issue, snapshot, TaskState(issue),
    )
    assert new_plan.validate(existing_files=set(snapshot.files)) == []
    edit_plan = Planner(PlanProvider("edit_file", existing)).create_plan(
        issue, snapshot, TaskState(issue),
    )
    assert edit_plan.validate(existing_files=set(snapshot.files)) == []

    # ReplanningController.validate_candidate also rejects write_file on existing files
    contract = BoundedExecutionContract("t1", 1, issue.issue_id, "fix", ["R1"], ["passes"], [], [])
    controller = ReplanningController(AgentConfig(workspace=str(tmp_path)), Verifier())
    bad_candidate = Plan(issue.issue_id, [
        PlanStep("s2", "Overwrite existing", expected_files=[existing], action_type="write_file"),
    ])
    candidate_errors = controller.validate_candidate(
        bad_candidate, TaskState(issue), contract, snapshot,
    )
    assert any("use 'edit_file'" in err for err in candidate_errors)

    # Planner prompts instruct edit_file for existing files and automatic tests
    for mode in ("baseline", "compact", "adaptive"):
        state = TaskState(issue)
        state.transient["context_mode"] = mode
        if mode == "adaptive":
            state.transient["adaptive_tier"] = 0
        prompt = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)[1]["content"]
        assert "never write_file" in prompt
        assert "never emit a write_file or edit_file step to run tests" in prompt


def test_line_anchored_excerpt_omits_symbol_outline_and_reclaims_budget(tmp_path: Path):
    lines = ["class Estimator:\n", "    def fit(self, X):\n", "        return self\n"]
    for idx in range(1, 560):
        lines.append(f"    # padding line {idx:04d} padding padding padding\n")
    lines.extend([
        "    def __getitem__(self, item):\n",
        "        return self.steps[item]\n",
        "    def __len__(self):\n",
        "        return len(self.steps)\n",
    ])
    src = "".join(lines)
    assert len(src) > 24_000
    (tmp_path / "pipeline.py").write_text(src, encoding="utf-8")

    repo = RepositoryAdapter(tmp_path)
    issue = IssueSpec("Fix __len__", "Pipeline.__len__ missing")
    step = PlanStep("s1", "Edit __len__", expected_files=["pipeline.py"], action_type="edit_file")
    state = TaskState(issue, plan=Plan(issue.issue_id, [step]), budget=BudgetLedger(max_token_estimate=200_000))
    state.transient["inspection_observations"] = [{
        "key": "search_code:def __getitem__:pipeline.py:25",
        "action_type": "search_code",
        "target": "def __getitem__",
        "summary": "pipeline.py:562:     def __getitem__(self, item):",
    }]
    captured: list[RepositorySnapshot] = []

    class CaptureProvider:
        def propose_action(self, i_arg, st_arg, sn_arg, s_arg):
            captured.append(sn_arg)
            return {"type": "finish", "message": "done"}

    Executor(repo, CaptureProvider()).execute_next(state, repo.inspect(), ObservationBundle(state.task_id))
    excerpt = captured[0].target_file_contents["pipeline.py"]
    assert 10_000 < len(excerpt) <= 12_000
    assert "File symbol outline" not in excerpt
    assert "# L1-" not in excerpt
    assert "def __len__(self):" in excerpt


def test_round2_workspace_diff_awareness_and_round1_adaptive_invariance(git_repo: Path):
    (git_repo / "pkg").mkdir()
    (git_repo / "pkg" / "mod.py").write_text("def calc(x):\n    return x\n", encoding="utf-8")
    (git_repo / "pyproject.toml").write_text("[tool.pytest.ini_options]\ntestpaths=['tests']\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "base"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    # 1. RepositoryAdapter.compact_diff excludes __pycache__/.pyc, caps at 1,500 chars, and ignores .ada_artifacts
    (git_repo / "pkg" / "__pycache__").mkdir()
    (git_repo / "pkg" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\x00\x01junk")
    (git_repo / "pkg" / "mod.py").write_text(
        "def calc(x):\n" + "".join(f"    v_{i} = {i}  # long diff filler line\n" for i in range(90)),
        encoding="utf-8",
    )
    repo = RepositoryAdapter(git_repo)
    assert not (git_repo / ".ada_artifacts").exists()
    compact = repo.compact_diff(["pkg/__pycache__/mod.cpython-312.pyc", "pkg/mod.py"], max_chars=1_500)
    assert "__pycache__" not in compact
    assert ".pyc" not in compact
    assert len(compact) <= 1_500
    assert compact.endswith("# ... (diff truncated)")
    assert not (git_repo / ".ada_artifacts").exists()

    # Reset workspace clean for 2-round orchestrator tests
    subprocess.run(["git", "checkout", "--", "pkg/mod.py"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    # 2. 2-round edit -> syntax-repair flow injects bounded diff ONLY on Round 2+ and preserves adaptive tier-0 == compact
    seen_round_states: list[tuple[int, str | None, list[dict[str, str]], list[dict[str, str]]]] = []

    class TwoRoundRepairProvider:
        def __init__(self):
            self.round_idx = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.round_idx += 1
            c_state = TaskState(issue, status=state.status, completed_steps=list(state.completed_steps), budget=budget)
            c_state.transient = {**state.transient, "context_mode": "compact"}
            a_state = TaskState(issue, status=state.status, completed_steps=list(state.completed_steps), budget=budget)
            a_state.transient = {**state.transient, "context_mode": "adaptive", "adaptive_tier": 0}
            seen_round_states.append((
                self.round_idx,
                state.transient.get("prior_round_diff_summary"),
                OllamaProvider.build_plan_messages(issue, snapshot, c_state, budget),
                OllamaProvider.build_plan_messages(issue, snapshot, a_state, budget),
            ))
            return {"steps": [{
                "step_id": f"edit-r{self.round_idx}",
                "objective": "Update calc in pkg/mod.py",
                "dependencies": [],
                "expected_files": ["pkg/mod.py"],
                "action_type": "edit_file",
                "acceptance_checks": ["edited"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            if step.step_id == "edit-r1":
                return {
                    "type": "edit_file",
                    "path": "pkg/mod.py",
                    "edits": [{"old_text": "def calc(x):\n    return x", "new_text": "def calc(x)\n    return x + 1"}],
                }
            return {
                "type": "edit_file",
                "path": "pkg/mod.py",
                "edits": [{"old_text": "def calc(x)\n    return x + 1", "new_text": "def calc(x):\n    return x + 1"}],
            }

    orch = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=4, context_mode="adaptive"), TwoRoundRepairProvider())
    orch.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'missing_dep'", exit_code=2,
    )
    progress, rounds = orch.run_persistent(IssueSpec("Fix calc", "Fix calc in pkg/mod.py", ["calc works"]))
    assert len(rounds) == 2
    assert rounds[1][1].audit_result.verified is False
    assert progress.rounds[1].host_test_status == HostTestStatus.ENV_UNAVAILABLE.value

    r1_idx, r1_diff, r1_compact_msgs, r1_adaptive_msgs = seen_round_states[0]
    r2_idx, r2_diff, r2_compact_msgs, r2_adaptive_msgs = seen_round_states[1]
    assert r1_idx == 1 and r1_diff is None
    assert r1_compact_msgs == r1_adaptive_msgs
    assert "Prior Round Workspace Diff" not in r1_compact_msgs[1]["content"]

    assert r2_idx == 2 and r2_diff is not None and len(r2_diff) <= 1_500
    assert r2_compact_msgs == r2_adaptive_msgs
    r2_prompt = r2_compact_msgs[1]["content"]
    assert "Prior Round Workspace Diff" in r2_prompt
    assert "preserve valid edits" in r2_prompt
    assert "def calc(x)" in r2_prompt

    # 3. Read-only R1 (no workspace changes) must NOT inject Prior Round Workspace Diff on R2
    subprocess.run(["git", "checkout", "--", "pkg/mod.py"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    ro_prompts: list[str] = []

    class ReadOnlyThenEditProvider:
        def __init__(self):
            self.round_idx = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.round_idx += 1
            ro_prompts.append(OllamaProvider.build_plan_messages(issue, snapshot, state, budget)[1]["content"])
            if self.round_idx == 1:
                return {"steps": [{
                    "step_id": "inspect",
                    "objective": "Read pkg/mod.py",
                    "dependencies": [],
                    "expected_files": ["pkg/mod.py"],
                    "action_type": "read_file",
                    "acceptance_checks": ["read"],
                    "risk_level": "low",
                    "estimated_cost": 1,
                }]}
            return {"steps": [{
                "step_id": "edit",
                "objective": "Edit pkg/mod.py",
                "dependencies": [],
                "expected_files": ["pkg/mod.py"],
                "action_type": "edit_file",
                "acceptance_checks": ["edited"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            if step.action_type == "read_file":
                return {"type": "read_file", "path": "pkg/mod.py", "start_line": 1, "end_line": 5}
            return {
                "type": "edit_file",
                "path": "pkg/mod.py",
                "edits": [{"old_text": "return x", "new_text": "return x + 2"}],
            }

    orch_ro = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=4), ReadOnlyThenEditProvider())
    orch_ro.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'missing_dep'", exit_code=2,
    )
    _, ro_rounds = orch_ro.run_persistent(IssueSpec("Fix calc", "Inspect then edit", ["calc works"]))
    assert len(ro_rounds) == 2
    assert "Prior Round Workspace Diff" not in ro_prompts[0]
    assert "Prior Round Workspace Diff" not in ro_prompts[1]


# ---------------------------------------------------------------------------
# 9. Audited 6-Item Reliability, Token-Efficiency & Telemetry Fixes
# ---------------------------------------------------------------------------


def test_fix1_observation_recency_retry_escape_and_irrelevant_read_fallback(git_repo: Path):
    lines = [f"# filler padding line {i:04d} padding padding padding\n" for i in range(1, 1001)]
    lines[119] = "def unrelated_helper():\n"
    lines[120] = "    return 42\n"
    lines[868] = "    def __getattr__(self, attr):\n"
    lines[869] = "        return getattr(self.frame, attr)\n"
    target_rel = "astropy/coordinates/sky_coordinate.py"
    target_path = git_repo / target_rel
    target_path.parent.mkdir(parents=True)
    target_path.write_text("".join(lines), encoding="utf-8")
    repo = RepositoryAdapter(git_repo)
    snapshot = repo.inspect()

    issue = IssueSpec("Fix __getattr__", "Fix __getattr__ AttributeError handling")
    step = PlanStep("s1", "Update __getattr__ in sky_coordinate.py", expected_files=[target_rel], action_type="edit_file")

    class CaptureProvider:
        def __init__(self):
            self.snaps: list[RepositorySnapshot] = []

        def propose_action(self, i_arg, st_arg, sn_arg, s_arg):
            self.snaps.append(sn_arg)
            return {"type": "finish", "message": "done"}

    cap = CaptureProvider()

    # 1. Newer search_code overrides older stale read_file range
    state1 = TaskState(issue, plan=Plan(issue.issue_id, [step]), budget=BudgetLedger(max_token_estimate=200_000))
    state1.transient["inspection_observations"] = [
        {
            "key": f"read_file:{target_rel}:115:130",
            "action_type": "read_file",
            "target": target_rel,
            "summary": f"# {target_rel} (lines 115-130 of 1000)\n120: def unrelated_helper():",
        },
        {
            "key": f"search_code:__getattr__:{target_rel}:25",
            "action_type": "search_code",
            "target": "__getattr__",
            "summary": f"{target_rel}:869:     def __getattr__(self, attr):",
        },
    ]
    Executor(repo, cap).execute_next(state1, snapshot, ObservationBundle(state1.task_id))
    assert "def __getattr__(self, attr):" in cap.snaps[-1].target_file_contents[target_rel]
    assert "anchored to search_code line 869" in cap.snaps[-1].target_file_notes[target_rel]

    # 2. Retry after last_action_error unlocks full 12,000 budget even when read_file is newest
    step2 = PlanStep("s2", "Update __getattr__", expected_files=[target_rel], action_type="edit_file")
    state2 = TaskState(issue, plan=Plan(issue.issue_id, [step2]), budget=BudgetLedger(max_token_estimate=200_000))
    state2.transient["inspection_observations"] = [{
        "key": f"read_file:{target_rel}:115:130",
        "action_type": "read_file",
        "target": target_rel,
        "summary": f"# {target_rel} (lines 115-130 of 1000)\n120: def unrelated_helper():",
    }]
    state2.transient["last_action_error"] = {"step_id": "s2", "error": "edit 0 old_text was not found in target file"}
    Executor(repo, cap).execute_next(state2, snapshot, ObservationBundle(state2.task_id))
    retry_excerpt = cap.snaps[-1].target_file_contents[target_rel]
    assert len(retry_excerpt) > 4_000
    assert len(retry_excerpt) <= 12_000
    assert "def __getattr__(self, attr):" in retry_excerpt

    # 3. Non-retry edit_file with irrelevant read_file slice falls back to _extract_anchored_excerpt (full budget)
    step3 = PlanStep("s3", "Update __getattr__", expected_files=[target_rel], action_type="edit_file")
    state3 = TaskState(issue, plan=Plan(issue.issue_id, [step3]), budget=BudgetLedger(max_token_estimate=200_000))
    state3.transient["inspection_observations"] = [{
        "key": f"read_file:{target_rel}:115:130",
        "action_type": "read_file",
        "target": target_rel,
        "summary": f"# {target_rel} (lines 115-130 of 1000)\n120: def unrelated_helper():",
    }]
    Executor(repo, cap).execute_next(state3, snapshot, ObservationBundle(state3.task_id))
    fallback_excerpt = cap.snaps[-1].target_file_contents[target_rel]
    assert len(fallback_excerpt) > 4_000
    assert "def __getattr__(self, attr):" in fallback_excerpt
    assert "anchored to recent read_file" not in cap.snaps[-1].target_file_notes[target_rel]


def test_fix2_ave_empty_old_text_and_noop_share_retry_bucket_and_hint(tmp_path: Path):
    controller = ReplanningController(AgentConfig(workspace=str(tmp_path), max_safe_retries=1), Verifier())
    err_noop = ActionValidationError(
        "no-op edit: new_text is identical to old_text; expected action_type='edit_file'",
        step_id="step_2",
    )
    err_empty = ActionValidationError(
        "edit_file edit 0 requires a non-empty 'old_text'; expected action_type='edit_file'",
        step_id="step_2",
    )
    out_noop = controller.classify(None, None, err_noop)
    out_empty = controller.classify(None, None, err_empty)
    assert out_noop.signature == out_empty.signature
    assert controller.decide(out_noop, None) == ReplanDecisionKind.RETRY
    assert controller.decide(out_empty, None) == ReplanDecisionKind.REPLAN

    issue = IssueSpec("Fix bug", "Fix bug")
    step = PlanStep("step_2", "Edit file", expected_files=["a.py"], action_type="edit_file")
    for msg in (str(err_noop), str(err_empty)):
        state = TaskState(issue)
        state.transient["last_action_validation_error"] = {"step_id": "step_2", "message": msg}
        block = _previous_action_error_block(step, state, limit=900)
        assert "verbatim snippet" in block
        assert "new_text' must differ" in block


def test_fix3_plan_schema_max_items_and_last_call_budget_gates(git_repo: Path):
    from google.genai import types

    schema = plan_response_schema(max_steps=2)
    assert schema["properties"]["steps"]["maxItems"] == 2
    sanitized = GeminiProvider._gemini_response_schema(schema)
    dumped = types.Schema.model_validate(sanitized).model_dump(exclude_none=True, by_alias=True)
    assert dumped["properties"]["steps"]["maxItems"] == 2

    issue = IssueSpec("Fix bug", "Fix bug in mod.py", ["fixed"])
    progress = create_progress_state("t-1", issue)
    assert MEAManager().decide(progress, BudgetLedger(max_llm_calls=1), max_rounds=4, min_llm_calls=2).kind == ControlDecisionKind.BLOCKED

    # budget_context exposes max_allowed_plan_steps in both baseline and compact/adaptive
    snapshot = RepositorySnapshot(".", ["mod.py"], {}, "clean", None, "clean", None)
    for mode in ("baseline", "compact"):
        st = TaskState(issue, budget=BudgetLedger(max_llm_calls=4, llm_calls=1, max_tool_actions=10, tool_actions=1))
        st.transient["context_mode"] = mode
        prompt = OllamaProvider.build_plan_messages(issue, snapshot, st, st.budget)[1]["content"]
        assert '"max_allowed_plan_steps": 3' in prompt

    # Replanning is skipped cleanly when < 2 LLM calls remain
    (git_repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "base"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    class TightBudgetProvider:
        def __init__(self):
            self.plan_calls = 0

        def propose_plan(self, i, s, st, b, schema_arg):
            self.plan_calls += 1
            return {
                "steps": [{
                    "step_id": "s1",
                    "objective": "Edit mod.py",
                    "dependencies": [],
                    "expected_files": ["mod.py"],
                    "action_type": "edit_file",
                    "acceptance_checks": ["ok"],
                    "risk_level": "low",
                    "estimated_cost": 1,
                }],
            }

        def propose_action(self, i, step, s, st):
            return {"type": "edit_file", "path": "mod.py", "edits": [{"old_text": "NONEXISTENT", "new_text": "x = 2"}]}

    provider = TightBudgetProvider()
    orch = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=3, max_replans=2, max_safe_retries=0), provider)
    budget = BudgetLedger(max_llm_calls=3, max_token_estimate=200_000)
    progress2, rounds2 = orch.run_persistent(issue, budget=budget)
    # 1 plan call + 1 failed action call => 1 call left (<2), so no hopeless replan call is burned
    assert provider.plan_calls == 1
    assert budget.llm_calls == 2
    assert len(rounds2) == 1
    assert progress2.status.value == "blocked"


def test_fix4_adaptive_env_unavailable_no_premature_tier1_and_normalized_planning_telemetry(git_repo: Path):
    (git_repo / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "base"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    seen_tiers: list[tuple[int, int | None, bool | None]] = []

    class InspectThenEditAdaptiveProvider:
        def __init__(self):
            self.r = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.r += 1
            seen_tiers.append((self.r, state.transient.get("adaptive_tier"), state.transient.get("last_verification_failed")))
            if self.r == 1:
                return {"steps": [{
                    "step_id": "read",
                    "objective": "Read mod.py",
                    "dependencies": [],
                    "expected_files": ["mod.py"],
                    "action_type": "read_file",
                    "acceptance_checks": ["read"],
                    "risk_level": "low",
                    "estimated_cost": 1,
                }]}
            return {"steps": [{
                "step_id": "edit",
                "objective": "Edit mod.py",
                "dependencies": [],
                "expected_files": ["mod.py"],
                "action_type": "edit_file",
                "acceptance_checks": ["edited"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            if step.action_type == "read_file":
                return {"type": "read_file", "path": "mod.py", "start_line": 1, "end_line": 5}
            return {"type": "edit_file", "path": "mod.py", "edits": [{"old_text": "return 1", "new_text": "return 2"}]}

    orch = Orchestrator(
        AgentConfig(workspace=str(git_repo), provider="ollama", context_mode="adaptive", max_rounds=4, max_token_estimate=200_000),
        InspectThenEditAdaptiveProvider(),
    )
    orch.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'missing_dep'", exit_code=2,
    )
    progress, rounds = orch.run_persistent(IssueSpec("Fix f", "Fix f", ["works"]))
    assert len(rounds) == 2
    assert seen_tiers == [(1, 0, None), (2, 0, False)]
    assert rounds[1][1].audit_result.verified is False
    assert progress.rounds[1].host_test_status == HostTestStatus.ENV_UNAVAILABLE.value

    # Failed initial planning emits normalized telemetry with role="planner", stage="planning", success=False, local_duration_ms
    class InvalidPlanProvider:
        def propose_plan(self, *args):
            return LLMResponse(
                content={"steps": []},
                prompt_tokens=10,
                output_tokens=2,
                total_tokens=12,
                duration_ms=20.0,
                model="mock-gemini",
                provider="gemini",
                usage_available=True,
            )

        def propose_action(self, *args):
            raise AssertionError("not reached")

    orch_fail = Orchestrator(
        AgentConfig(workspace=str(git_repo), provider="gemini", context_mode="adaptive", max_token_estimate=200_000),
        InvalidPlanProvider(),
    )
    state_fail, _ = orch_fail.run(IssueSpec("Bad plan", "Empty steps"))
    assert state_fail.status == Lifecycle.FAILED
    exec_events_path = next(
        manifest.with_name("events.jsonl")
        for manifest in (git_repo / ".agent-state" / "telemetry" / "executions").glob("*/manifest.json")
        if json.loads(manifest.read_text(encoding="utf-8")).get("task_id") == state_fail.task_id
    )
    llm_evs = [
        json.loads(line) for line in exec_events_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("event_type") == "llm_invocation_completed"
    ]
    assert len(llm_evs) == 1
    ev_payload = llm_evs[0]["payload"]
    assert ev_payload["role"] == "planner"
    assert ev_payload["stage"] == "planning"
    assert ev_payload["success"] is False
    assert ev_payload["context_mode"] == "adaptive"
    assert ev_payload["adaptive_tier"] == 0
    assert isinstance(ev_payload.get("local_duration_ms"), float)

    # Tier-1 issue description cap raised to 1500 chars while Tier-0 remains identical to compact
    long_desc = "D" * 1400
    long_issue = IssueSpec("Long", long_desc)
    snap = RepositorySnapshot(".", ["mod.py"], {}, "clean", None, "clean", None)
    t1_state = TaskState(long_issue)
    t1_state.transient["context_mode"] = "adaptive"
    t1_state.transient["adaptive_tier"] = 1
    t1_prompt = OllamaProvider.build_plan_messages(long_issue, snap, t1_state, t1_state.budget)[1]["content"]
    assert long_desc in t1_prompt


def test_fix5_first_diverging_line_hint_signature_strip_and_env_fingerprint(tmp_path: Path):
    content_lines = [
        "def test_example():\n",
        "    # Comment line\n",
        "    cached = Pipeline([\n",
        '        "first line"\n',
        '        "second line")\n',
    ]
    old_lines = [
        "def test_example():",
        "    # Comment line",
        "    cached = Pipeline([",
        '        "first line"',
        '        "second line"',
    ]
    hint = _nearest_candidate_hint(content_lines, old_lines)
    assert "first mismatch at line 5:" in hint
    assert "file has" in hint and "old_text has" in hint

    # Trivial short anchors (<6 chars) must not produce misleading ')' hints
    assert _nearest_candidate_hint(["    return (\n        x\n    )\n"], [")", "x"]) == ""

    # Signature normalization strips (first mismatch at line ...) even with ')' inside repr
    detail = (
        "edit 0 old_text was not found in target file "
        "(first mismatch at line 969: file has '   \"foo\")', old_text has '   \"foo\"')"
    )
    assert ReplanningController._normalize_signature_detail(detail) == "edit 0 old_text was not found in target file"

    # environment_fingerprint reflects git_status and observation keys
    repo = RepositoryAdapter(tmp_path)
    controller = ReplanningController(AgentConfig(workspace=str(tmp_path)), Verifier())
    contract = BoundedExecutionContract("t1", 1, "issue", "fix", ["R1"], ["ok"], [], [])
    plan = Plan("issue", [PlanStep("s1", "Edit mod.py", expected_files=["mod.py"], action_type="edit_file")])
    snap_clean = RepositorySnapshot(str(tmp_path), ["mod.py"], {}, "clean", None, "clean", None)
    snap_dirty = RepositorySnapshot(str(tmp_path), ["mod.py"], {}, " M mod.py", None, "clean", None)
    fp1 = controller.environment_fingerprint(snap_clean, plan, observation_keys=[])
    fp2 = controller.environment_fingerprint(snap_dirty, plan, observation_keys=[])
    fp3 = controller.environment_fingerprint(snap_clean, plan, observation_keys=["search_code:foo::25"])
    assert fp1 != fp2
    assert fp1 != fp3


def test_fix6_search_code_context_lines_and_planner_search_first_cue(git_repo: Path):
    (git_repo / "pkg").mkdir()
    (git_repo / "pkg" / "mod.py").write_text(
        "line_1 = 1\n"
        "line_2 = 2\n"
        "def target_symbol(x):\n"
        "    return x + 10\n"
        "line_5 = 5\n",
        encoding="utf-8",
    )
    (git_repo / "pkg" / "many.py").write_text(
        "\n".join(f"many_hit_{i} = {i}" for i in range(1, 9)) + "\n",
        encoding="utf-8",
    )
    repo = RepositoryAdapter(git_repo)

    res = repo.search_code("target_symbol", path_prefix="pkg")
    assert "# Matches for 'target_symbol' (1 shown):" in res
    assert "pkg/mod.py-1- line_1 = 1" in res
    assert "pkg/mod.py-2- line_2 = 2" in res
    assert "pkg/mod.py:3: def target_symbol(x):" in res
    assert "pkg/mod.py-4-     return x + 10" in res
    assert "pkg/mod.py-5- line_5 = 5" in res

    # _observed_target_anchors must ignore '-' context lines and anchor only on ':3:'
    read_ranges, search_lines, last_read_idx, last_search_idx = _observed_target_anchors(
        [{"key": "search_code:target_symbol:pkg:25", "action_type": "search_code", "target": "target_symbol", "summary": res}],
        "pkg/mod.py",
    )
    assert read_ranges == []
    assert search_lines == [3]
    assert last_read_idx == -1 and last_search_idx == 0

    # >5 hits remain compact single-line-per-hit without context expansion
    many_res = repo.search_code("many_hit_", path_prefix="pkg")
    assert "# Matches for 'many_hit_' (8 shown):" in many_res
    assert "pkg/many.py-" not in many_res

    # Planner prompts contain search_code-first cue and preserve adaptive tier-0 == compact invariance
    issue = IssueSpec("Locate symbol", "Fix target_symbol in pkg/mod.py")
    snap = repo.inspect()
    for mode in ("baseline", "compact", "adaptive"):
        st = TaskState(issue)
        st.transient["context_mode"] = mode
        if mode == "adaptive":
            st.transient["adaptive_tier"] = 0
        prompt = OllamaProvider.build_plan_messages(issue, snap, st, st.budget)[1]["content"]
        assert "use search_code first rather than guessing line ranges with read_file" in prompt

    c_state = TaskState(issue)
    c_state.transient["context_mode"] = "compact"
    a_state = TaskState(issue)
    a_state.transient["context_mode"] = "adaptive"
    a_state.transient["adaptive_tier"] = 0
    assert OllamaProvider.build_plan_messages(issue, snap, c_state, c_state.budget) == (
        OllamaProvider.build_plan_messages(issue, snap, a_state, a_state.budget)
    )
