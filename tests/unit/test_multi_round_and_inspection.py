"""Offline unit and integration tests for read-only inspection tools & multi-round unlock."""

from __future__ import annotations

from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from agent.errors import RepositoryError
from agent.executor import Action, Executor, record_inspection_observation
from agent.llm.gemini import GeminiProvider
from agent.llm.ollama import OllamaProvider, action_response_schema
from agent.models import (
    AgentConfig,
    BudgetLedger,
    ExecutionOutcomeKind,
    ExecutionRecord,
    IssueSpec,
    ObservationBundle,
    Plan,
    PlanStep,
    RepositorySnapshot,
    TaskState,
    ToolResult,
)
from agent.orchestrator import Orchestrator, _is_test_file_path
from agent.replanning import ReplanningController
from agent.state.progress import ProgressStatus
from agent.tools.repository import RepositoryAdapter
from agent.verifier import HostTestStatus, VerificationStatus, Verifier


# ---------------------------------------------------------------------------
# 1. RepositoryAdapter read_file_range & search_code
# ---------------------------------------------------------------------------


def test_read_file_range_bounds_line_numbers_and_guards(git_repo: Path):
    target = git_repo / "src" / "sample.py"
    target.parent.mkdir()
    target.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 21)) + "\n", encoding="utf-8")
    (git_repo / "binary.bin").write_bytes(b"\x00\xff\xfe\x01")
    (git_repo / "huge.txt").write_bytes(b"a" * 500)

    repo = RepositoryAdapter(git_repo, max_file_bytes=400)
    out = repo.read_file_range("src/sample.py", start_line=5, end_line=10)
    assert "# src/sample.py (lines 5-10 of 20)" in out
    assert "5: line_5 = 5" in out
    assert "10: line_10 = 10" in out
    assert "4: line_4 = 4" not in out

    capped = repo.read_file_range("src/sample.py", start_line=1, end_line=20, max_lines=3)
    assert "lines 1-3 of 20; capped at 3 lines" in capped
    assert "4: line_4" not in capped

    char_capped = repo.read_file_range("src/sample.py", start_line=1, end_line=20, max_chars=90)
    assert len(char_capped) <= 90
    assert "truncated to max_chars" in char_capped

    with pytest.raises(RepositoryError, match="relative"):
        repo.read_file_range("../escape.py")
    with pytest.raises(RepositoryError, match="binary"):
        repo.read_file_range("binary.bin")
    with pytest.raises(RepositoryError, match="exceeds the read limit"):
        repo.read_file_range("huge.txt")


def test_search_code_literal_prefix_caps_ignored_and_fallback(git_repo: Path):
    (git_repo / "pkg").mkdir()
    (git_repo / "pkg" / "core.py").write_text(
        "def compute_widget(x):\n    return x + 1\n\ndef compute_other():\n    return compute_widget(2)\n",
        encoding="utf-8",
    )
    (git_repo / "other").mkdir()
    (git_repo / "other" / "helpers.py").write_text("def compute_widget_helper():\n    pass\n", encoding="utf-8")
    (git_repo / "__pycache__").mkdir()
    (git_repo / "__pycache__" / "junk.py").write_text("compute_widget\n", encoding="utf-8")
    (git_repo / "bin.dat").write_bytes(b"compute_widget\x00binary")

    repo = RepositoryAdapter(git_repo)
    res = repo.search_code("compute_widget", path_prefix="pkg")
    assert "pkg/core.py:1: def compute_widget(x):" in res
    assert "pkg/core.py:5:     return compute_widget(2)" in res
    assert "other/helpers.py" not in res
    assert "__pycache__" not in res
    assert "bin.dat" not in res

    capped = repo.search_code("compute_widget", max_matches=1, max_chars=180)
    assert len(capped) <= 180
    assert "truncated to limit" in capped

    ci_fallback = repo.search_code("COMPUTE_WIDGET", path_prefix="pkg")
    assert "case-insensitive matches" in ci_fallback
    assert "pkg/core.py:1:" in ci_fallback

    none_found = repo.search_code("definitely_not_present_xyz")
    assert "No matches found" in none_found


# ---------------------------------------------------------------------------
# 2. Narrowed action_response_schema & Gemini sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action_type", "expected_required"),
    [
        ("read_file", ["type", "path"]),
        ("search_code", ["type", "query"]),
    ],
)
def test_action_response_schema_and_gemini_sanitization_for_inspection(action_type: str, expected_required: list[str]):
    schema = action_response_schema(action_type)
    assert "anyOf" not in schema
    assert schema["properties"]["type"]["enum"] == [action_type]
    assert schema["required"] == expected_required
    assert schema["additionalProperties"] is False

    class FakeModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                text='{"type":"read_file","path":"a.py"}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4, candidates_token_count=2, thoughts_token_count=1, total_token_count=7,
                ),
                model_version="gemini-3.8-flash",
            )

    client = SimpleNamespace(models=FakeModels())
    provider = GeminiProvider(client=client)
    issue = IssueSpec("Inspect", "Inspect code")
    step = PlanStep("s1", "Inspect", expected_files=["a.py"], action_type=action_type)
    snapshot = RepositorySnapshot(".", ["a.py"], {}, "clean", None, "clean", None)
    provider.propose_action(issue, step, snapshot, TaskState(issue))

    sent_schema = client.models.calls[0]["config"]["response_schema"]
    assert "additionalProperties" not in sent_schema
    assert sent_schema["properties"]["type"]["enum"] == [action_type]


# ---------------------------------------------------------------------------
# 3. Observation persistence, prompt injection, & adaptive tier-0 invariance
# ---------------------------------------------------------------------------


def test_observation_memory_dedup_bounds_and_prompt_injection(tmp_path: Path):
    obs_list: list[dict] = []
    for idx in range(6):
        obs_list, is_new = record_inspection_observation(
            obs_list,
            {
                "key": f"read_file:f{idx}.py:1:50",
                "action_type": "read_file",
                "target": f"f{idx}.py",
                "summary": f"# f{idx}.py\n" + ("x" * 3500),
            },
        )
        assert is_new is True
    assert len(obs_list) <= 4
    assert sum(len(item["summary"]) for item in obs_list) <= 12_000

    # Duplicate key returns is_new=False and deduplicates
    obs_list, is_dup_new = record_inspection_observation(obs_list, obs_list[-1])
    assert is_dup_new is False

    issue = IssueSpec("Bug", "Fix bug")
    snapshot = RepositorySnapshot(str(tmp_path), ["f5.py", "pkg/a.py"], {}, "clean", None, "clean", None)
    step = PlanStep("s1", "Edit f5.py", expected_files=["f5.py"], action_type="edit_file")

    for mode in ("baseline", "compact"):
        state = TaskState(issue)
        state.transient["context_mode"] = mode
        state.transient["inspection_observations"] = obs_list
        state.transient["modified_files_summary"] = ["pkg/a.py"]
        state.transient["prior_round_feedback"] = "Fix SyntaxError on line 4"

        plan_prompt = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)[1]["content"]
        action_prompt = OllamaProvider.build_action_messages(issue, step, snapshot, state)[1]["content"]
        assert "Recent Inspection Observations:" in plan_prompt
        assert "Currently Modified Files:" in plan_prompt
        assert "Prior Round Diagnostic" in plan_prompt
        assert "Recent Inspection Observations:" in action_prompt
        assert "search_code" in plan_prompt
        assert "do NOT" in plan_prompt or "without wasting calls" in plan_prompt

    # Adaptive tier-0 invariance
    compact_state = TaskState(issue)
    compact_state.transient["context_mode"] = "compact"
    compact_state.transient["inspection_observations"] = obs_list
    adaptive_state = TaskState(issue)
    adaptive_state.transient["context_mode"] = "adaptive"
    adaptive_state.transient["adaptive_tier"] = 0
    adaptive_state.transient["inspection_observations"] = obs_list

    assert OllamaProvider.build_plan_messages(issue, snapshot, compact_state, compact_state.budget) == (
        OllamaProvider.build_plan_messages(issue, snapshot, adaptive_state, adaptive_state.budget)
    )
    assert OllamaProvider.build_action_messages(issue, step, snapshot, compact_state) == (
        OllamaProvider.build_action_messages(issue, step, snapshot, adaptive_state)
    )


# ---------------------------------------------------------------------------
# 4 & 5. Local AST/Syntax Gate & Host-Test Classification + Strict Honesty
# ---------------------------------------------------------------------------


def test_local_ast_syntax_gate_catches_syntax_error_and_passes_valid_code(git_repo: Path):
    repo = RepositoryAdapter(git_repo)
    action = {"type": "write_file", "path": "broken.py", "content": "def f(\n    return 1\n"}
    res = repo.write_file("broken.py", action["content"])
    rec = ExecutionRecord("s1", ["broken.py"], action, None, res)

    verifier = Verifier()
    result_bad = verifier.verify(repo, [rec], ToolResult("run_command", True, exit_code=0))
    assert result_bad.verified is False
    assert result_bad.static_check_passed is False
    assert any("broken.py:1: SyntaxError" in err for err in result_bad.syntax_errors)

    action_ok = {"type": "write_file", "path": "broken.py", "content": "def f():\n    return 1\n"}
    res_ok = repo.write_file("broken.py", action_ok["content"])
    rec_ok = ExecutionRecord("s1", ["broken.py"], action_ok, None, res_ok)
    result_good = verifier.verify(repo, [rec_ok], ToolResult("run_command", True, exit_code=0))
    assert result_good.verified is True
    assert result_good.static_check_passed is True
    assert result_good.syntax_errors == []


def test_host_test_classification_and_strict_honesty_under_env_unavailable(git_repo: Path):
    assert Verifier.classify_host_test_result(ToolResult("run_command", True, exit_code=0)) == HostTestStatus.PASSED
    assert Verifier.classify_host_test_result(
        ToolResult("run_command", False, stdout="1 failed, 2 passed\n=== FAILURES ===", exit_code=1)
    ) == HostTestStatus.TEST_FAILED
    assert Verifier.classify_host_test_result(
        ToolResult("run_command", False, stderr="ModuleNotFoundError: No module named 'django'", exit_code=2)
    ) == HostTestStatus.ENV_UNAVAILABLE
    assert Verifier.classify_host_test_result(
        ToolResult("run_command", False, stderr="ImportError: DLL load failed while importing _ext", exit_code=2)
    ) == HostTestStatus.ENV_UNAVAILABLE
    assert Verifier.classify_host_test_result(
        ToolResult("run_command", False, stdout="collected 0 items", exit_code=5)
    ) == HostTestStatus.ENV_UNAVAILABLE
    assert Verifier.classify_host_test_result(
        ToolResult("run_command", False, stderr="command timed out", exit_code=124, timed_out=True)
    ) == HostTestStatus.ENV_UNAVAILABLE

    repo = RepositoryAdapter(git_repo)
    action = {"type": "write_file", "path": "clean.py", "content": "x = 1\n"}
    rec = ExecutionRecord("s1", ["clean.py"], action, None, repo.write_file("clean.py", "x = 1\n"))
    result = Verifier().verify(
        repo,
        [rec],
        ToolResult("run_command", False, stderr="ModuleNotFoundError: No module named 'pkg_dep'", exit_code=2),
    )
    assert result.host_test_status == HostTestStatus.ENV_UNAVAILABLE
    assert result.static_check_passed is True
    assert result.verified is False
    assert result.status == VerificationStatus.REJECTED


def test_finish_is_not_classified_as_terminal_blocker(tmp_path: Path):
    controller = ReplanningController(AgentConfig(workspace=str(tmp_path)), Verifier())
    outcome = controller.classify(
        None, None, None, step_id="s1", finish_requested=True, has_mutations=True,
    )
    assert outcome.kind == ExecutionOutcomeKind.PROGRESS


# ---------------------------------------------------------------------------
# 6. Multi-Round Orchestrator Flows (Strictly Offline)
# ---------------------------------------------------------------------------


def _init_repo(git_repo: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = git_repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "init"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)


def test_multi_round_inspect_then_edit_flow_under_env_unavailable(git_repo: Path):
    _init_repo(git_repo, {
        "pkg/mod.py": "def calc(x):\n    return x - 1\n",
        "pyproject.toml": "[tool.pytest.ini_options]\ntestpaths=['tests']\n",
    })

    seen_plan_prompts: list[str] = []

    class InspectThenEditProvider:
        def __init__(self):
            self.round_idx = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.round_idx += 1
            seen_plan_prompts.append(OllamaProvider.build_plan_messages(issue, snapshot, state, budget)[1]["content"])
            if self.round_idx == 1:
                return {"steps": [
                    {
                        "step_id": "search", "objective": "Locate calc",
                        "dependencies": [], "expected_files": [],
                        "action_type": "search_code", "acceptance_checks": ["match found"],
                        "risk_level": "low", "estimated_cost": 1,
                    },
                    {
                        "step_id": "read", "objective": "Read pkg/mod.py",
                        "dependencies": ["search"], "expected_files": ["pkg/mod.py"],
                        "action_type": "read_file", "acceptance_checks": ["lines read"],
                        "risk_level": "low", "estimated_cost": 1,
                    },
                ]}
            return {"steps": [{
                "step_id": "fix", "objective": "Fix calc in pkg/mod.py",
                "dependencies": [], "expected_files": ["pkg/mod.py"],
                "action_type": "edit_file", "acceptance_checks": ["edited"],
                "risk_level": "low", "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            if step.action_type == "search_code":
                return {"type": "search_code", "query": "def calc", "path_prefix": "pkg"}
            if step.action_type == "read_file":
                return {"type": "read_file", "path": "pkg/mod.py", "start_line": 1, "end_line": 10}
            return {
                "type": "edit_file",
                "path": "pkg/mod.py",
                "edits": [{"old_text": "return x - 1", "new_text": "return x + 1"}],
            }

    config = AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=6)
    orchestrator = Orchestrator(config, InspectThenEditProvider())
    orchestrator.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'missing_dep'", exit_code=2,
    )

    progress, rounds = orchestrator.run_persistent(IssueSpec("Fix calc", "calc should add 1", ["calc works"]))

    assert len(rounds) == 2
    assert "return x + 1" in (git_repo / "pkg" / "mod.py").read_text(encoding="utf-8")
    assert "Recent Inspection Observations:" in seen_plan_prompts[1]
    assert "def calc(x):" in seen_plan_prompts[1]
    assert progress.rounds[0].stop_reason == "continue_after_inspection"
    assert progress.rounds[1].host_test_status == HostTestStatus.ENV_UNAVAILABLE.value
    assert progress.rounds[1].static_check_passed is True
    assert progress.rounds[1].stop_reason == "env_unavailable_after_valid_edits"
    assert rounds[1][1].audit_result.verified is False
    assert progress.status == ProgressStatus.BLOCKED


def test_multi_round_syntax_error_self_repair_flow(git_repo: Path):
    _init_repo(git_repo, {
        "pkg/mod.py": "def calc(x):\n    return x\n",
        "pyproject.toml": "[tool.pytest.ini_options]\ntestpaths=['tests']\n",
    })
    seen_plan_prompts: list[str] = []

    class SyntaxRepairProvider:
        def __init__(self):
            self.round_idx = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.round_idx += 1
            seen_plan_prompts.append(OllamaProvider.build_plan_messages(issue, snapshot, state, budget)[1]["content"])
            return {"steps": [{
                "step_id": f"edit-r{self.round_idx}",
                "objective": "Update calc in pkg/mod.py",
                "dependencies": [], "expected_files": ["pkg/mod.py"],
                "action_type": "edit_file", "acceptance_checks": ["edited"],
                "risk_level": "low", "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            if step.step_id == "edit-r1":
                return {
                    "type": "edit_file", "path": "pkg/mod.py",
                    "edits": [{"old_text": "def calc(x):\n    return x", "new_text": "def calc(x)\n    return x + 1"}],
                }
            return {
                "type": "edit_file", "path": "pkg/mod.py",
                "edits": [{"old_text": "def calc(x)\n    return x + 1", "new_text": "def calc(x):\n    return x + 1"}],
            }

    config = AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=6)
    orchestrator = Orchestrator(config, SyntaxRepairProvider())
    orchestrator.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'missing_dep'", exit_code=2,
    )

    progress, rounds = orchestrator.run_persistent(IssueSpec("Fix calc", "Add 1 in calc", ["calc works"]))

    assert len(rounds) == 2
    assert progress.rounds[0].static_check_passed is False
    assert progress.rounds[0].stop_reason == "continue_syntax_repair"
    assert "SyntaxError" in seen_plan_prompts[1]
    assert progress.rounds[1].static_check_passed is True
    assert progress.rounds[1].stop_reason == "env_unavailable_after_valid_edits"
    assert "def calc(x):\n    return x + 1" in (git_repo / "pkg" / "mod.py").read_text(encoding="utf-8")


def test_one_round_fast_exit_under_env_unavailable(git_repo: Path):
    _init_repo(git_repo, {
        "pkg/mod.py": "def calc(x):\n    return x - 1\n",
        "pyproject.toml": "[tool.pytest.ini_options]\ntestpaths=['tests']\n",
    })

    class DirectEditProvider:
        def propose_plan(self, issue, snapshot, state, budget, schema):
            return {"steps": [{
                "step_id": "edit", "objective": "Fix calc",
                "dependencies": [], "expected_files": ["pkg/mod.py"],
                "action_type": "edit_file", "acceptance_checks": ["edited"],
                "risk_level": "low", "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            return {
                "type": "edit_file", "path": "pkg/mod.py",
                "edits": [{"old_text": "return x - 1", "new_text": "return x + 1"}],
            }

    config = AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=6)
    orchestrator = Orchestrator(config, DirectEditProvider())
    orchestrator.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ImportError: No module named 'missing_ext'", exit_code=2,
    )

    progress, rounds = orchestrator.run_persistent(IssueSpec("Fix calc", "Add 1", ["calc works"]))
    assert len(rounds) == 1
    assert progress.rounds[0].stop_reason == "env_unavailable_after_valid_edits"
    assert rounds[0][1].audit_result.verified is False


def test_stagnation_guard_stops_repeated_read_only_loop_before_max_rounds(git_repo: Path):
    _init_repo(git_repo, {
        "pkg/mod.py": "def calc(x):\n    return x\n",
    })

    class LoopReadProvider:
        def propose_plan(self, issue, snapshot, state, budget, schema):
            return {"steps": [{
                "step_id": "read", "objective": "Read pkg/mod.py",
                "dependencies": [], "expected_files": ["pkg/mod.py"],
                "action_type": "read_file", "acceptance_checks": ["read"],
                "risk_level": "low", "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            return {"type": "read_file", "path": "pkg/mod.py", "start_line": 1, "end_line": 10}

    config = AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=6)
    orchestrator = Orchestrator(config, LoopReadProvider())
    progress, rounds = orchestrator.run_persistent(IssueSpec("Fix calc", "Loop test", ["calc works"]))

    assert len(rounds) == 3
    assert len(rounds) < config.max_rounds
    assert progress.status == ProgressStatus.BLOCKED
    assert progress.rounds[-1].stop_reason == "stagnation"


# ---------------------------------------------------------------------------
# 7. Observation-Anchored Excerpts, Scoped Obs, No-Op Guards & Crash Class
# ---------------------------------------------------------------------------


def test_observation_anchored_excerpts_and_duplicate_read_trim(git_repo: Path):
    # Large file (~45 KB): col_insert is near line 150 while keyword matches appear near line 950.
    lines = [f"# filler line {i:04d} padding padding padding padding\n" for i in range(1, 1001)]
    lines[149] = "    def col_insert(self, pos, other):\n"
    lines[150] = "        return self._eval_col_insert(pos, other)\n"
    for idx in range(920, 960):
        lines[idx] = f"# matrix_helper_keyword_{idx} col_insert note\n"
    _init_repo(git_repo, {"sympy/matrices/common.py": "".join(lines)})
    repo = RepositoryAdapter(git_repo)
    snapshot = repo.inspect()

    issue = IssueSpec("Fix col_insert", "Bug in col_insert matrix_helper_keyword")
    step = PlanStep("s2", "Edit col_insert", expected_files=["sympy/matrices/common.py"], action_type="edit_file")

    # 1. search_code observation anchors excerpt around line 150 (not 920+) within 12k cap
    state_search = TaskState(issue, plan=Plan(issue.issue_id, [step]), budget=BudgetLedger(max_token_estimate=200_000))
    state_search.transient["inspection_observations"] = [{
        "key": "search_code:def col_insert::25",
        "action_type": "search_code",
        "target": "def col_insert",
        "summary": "# Matches for 'def col_insert' (1 shown):\nsympy/matrices/common.py:150:     def col_insert(self, pos, other):",
    }]
    captured_search: list[RepositorySnapshot] = []

    class CaptureProvider:
        def propose_action(self, i_arg, st_arg, sn_arg, s_arg):
            captured_search.append(sn_arg)
            return {"type": "finish", "message": "done"}

    Executor(repo, CaptureProvider()).execute_next(state_search, snapshot, ObservationBundle(state_search.task_id))
    search_excerpt = captured_search[0].target_file_contents["sympy/matrices/common.py"]
    assert len(search_excerpt) <= 12_000
    assert "def col_insert(self, pos, other):" in search_excerpt
    assert "anchored to search_code line 150" in captured_search[0].target_file_notes["sympy/matrices/common.py"]

    # 2. Recent read_file observation caps local excerpt window to <= 4,000 chars around observed lines
    step_read = PlanStep("s2_read", "Edit col_insert", expected_files=["sympy/matrices/common.py"], action_type="edit_file")
    state_read = TaskState(issue, plan=Plan(issue.issue_id, [step_read]), budget=BudgetLedger(max_token_estimate=200_000))
    state_read.transient["inspection_observations"] = [{
        "key": "read_file:sympy/matrices/common.py:145:160",
        "action_type": "read_file",
        "target": "sympy/matrices/common.py",
        "summary": "# sympy/matrices/common.py (lines 145-160 of 1000)\n150:     def col_insert(self, pos, other):",
    }]
    captured_read: list[RepositorySnapshot] = []

    class CaptureReadProvider:
        def propose_action(self, i_arg, st_arg, sn_arg, s_arg):
            captured_read.append(sn_arg)
            return {"type": "finish", "message": "done"}

    Executor(repo, CaptureReadProvider()).execute_next(state_read, snapshot, ObservationBundle(state_read.task_id))
    read_excerpt = captured_read[0].target_file_contents["sympy/matrices/common.py"]
    assert len(read_excerpt) <= 4_000
    assert "def col_insert(self, pos, other):" in read_excerpt
    assert "anchored to recent read_file lines 145-160" in captured_read[0].target_file_notes["sympy/matrices/common.py"]

    # 3. Full-file read_file observation omits duplicate target_file_contents completely
    (git_repo / "small.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    small_step = PlanStep("s3", "Edit small.py", expected_files=["small.py"], action_type="edit_file")
    state_full = TaskState(issue, plan=Plan(issue.issue_id, [small_step]), budget=BudgetLedger(max_token_estimate=200_000))
    state_full.transient["inspection_observations"] = [{
        "key": "read_file:small.py:1:2",
        "action_type": "read_file",
        "target": "small.py",
        "summary": "# small.py (lines 1-2 of 2)\n1: x = 1\n2: y = 2",
    }]
    captured_full: list[RepositorySnapshot] = []

    class CaptureFullProvider:
        def propose_action(self, i_arg, st_arg, sn_arg, s_arg):
            captured_full.append(sn_arg)
            return {"type": "finish", "message": "done"}

    Executor(repo, CaptureFullProvider()).execute_next(state_full, repo.inspect(), ObservationBundle(state_full.task_id))
    assert "small.py" not in captured_full[0].target_file_contents
    assert "omitted duplicate" in captured_full[0].target_file_notes["small.py"]


def test_scoped_observation_memory_and_4k_compact_adaptive_invariance():
    issue = IssueSpec("Fix bug", "Fix sky_coordinate.py")
    snapshot = RepositorySnapshot(".", ["astropy/coordinates/sky_coordinate.py", "astropy/coordinates/tests/test_sky_coord.py"], {}, "clean", None, "clean", None)
    step_test = PlanStep("step_3", "Edit test", expected_files=["astropy/coordinates/tests/test_sky_coord.py"], action_type="edit_file")

    observations = [
        {
            "key": "read_file:astropy/coordinates/sky_coordinate.py:580:615",
            "action_type": "read_file",
            "target": "astropy/coordinates/sky_coordinate.py",
            "summary": "UNRELATED_SOURCE_DUMP " + ("a" * 2500),
        },
        {
            "key": "search_code:test_sky_coord::25",
            "action_type": "search_code",
            "target": "test_sky_coord",
            "summary": "astropy/coordinates/tests/test_sky_coord.py:2165: MATCH_LINE",
        },
        {
            "key": "read_file:astropy/coordinates/tests/test_sky_coord.py:2160:2170",
            "action_type": "read_file",
            "target": "astropy/coordinates/tests/test_sky_coord.py",
            "summary": "MATCHING_TEST_OBS " + ("b" * 3500),
        },
    ]

    compact_state = TaskState(issue)
    compact_state.transient["context_mode"] = "compact"
    compact_state.transient["inspection_observations"] = observations

    adaptive_state = TaskState(issue)
    adaptive_state.transient["context_mode"] = "adaptive"
    adaptive_state.transient["adaptive_tier"] = 0
    adaptive_state.transient["inspection_observations"] = observations

    compact_msgs = OllamaProvider.build_action_messages(issue, step_test, snapshot, compact_state)
    adaptive_msgs = OllamaProvider.build_action_messages(issue, step_test, snapshot, adaptive_state)
    assert compact_msgs == adaptive_msgs

    prompt = compact_msgs[1]["content"]
    assert "UNRELATED_SOURCE_DUMP" not in prompt
    assert "MATCHING_TEST_OBS" in prompt
    # 4,000-char cap truncates combined observations cleanly
    obs_section = prompt.split("Recent Inspection Observations:\n", 1)[1].split("\nPlanned Action Type:", 1)[0].strip()
    assert len(obs_section) <= 4_000


def test_noop_edit_rejected_and_orchestrator_checks_actual_workspace_diff(git_repo: Path):
    _init_repo(git_repo, {"sympy/core/symbol.py": "class Symbol:\n    pass\n"})
    repo = RepositoryAdapter(git_repo)

    res = repo.edit_file("sympy/core/symbol.py", [{"old_text": "class Symbol:", "new_text": "class Symbol:"}])
    assert res.success is False
    assert "no-op edit: new_text is identical to old_text" in res.stderr

    with pytest.raises(Exception, match="no-op edit: new_text is identical to old_text"):
        Action.validate({
            "type": "edit_file",
            "path": "sympy/core/symbol.py",
            "edits": [{"old_text": "class Symbol:", "new_text": "class Symbol:"}],
        })

    # 1. Error-aware retry recovers in-round when attempt 1 is a no-op edit
    seen_prompts: list[str] = []

    class NoOpThenFixProvider:
        def __init__(self):
            self.calls = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            return {"steps": [{
                "step_id": "edit-1",
                "objective": "Update Symbol",
                "dependencies": [],
                "expected_files": ["sympy/core/symbol.py"],
                "action_type": "edit_file",
                "acceptance_checks": ["edited"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            self.calls += 1
            seen_prompts.append(OllamaProvider.build_action_messages(issue, step, snapshot, state)[1]["content"])
            if self.calls == 1:
                return {
                    "type": "edit_file",
                    "path": "sympy/core/symbol.py",
                    "edits": [{"old_text": "class Symbol:", "new_text": "class Symbol:"}],
                }
            return {
                "type": "edit_file",
                "path": "sympy/core/symbol.py",
                "edits": [{"old_text": "class Symbol:", "new_text": "class Symbol:\n    __slots__ = ()"}],
            }

    config = AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=3, max_replans=0)
    orchestrator = Orchestrator(config, NoOpThenFixProvider())
    orchestrator.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'mpmath'", exit_code=2,
    )
    progress, rounds = orchestrator.run_persistent(IssueSpec("Fix Symbol", "Add slots", ["works"]))
    assert len(rounds) == 1
    assert "no-op edit: new_text is identical to old_text" in seen_prompts[1]
    assert progress.rounds[0].stop_reason == "env_unavailable_after_valid_edits"
    assert "__slots__ = ()" in (git_repo / "sympy/core/symbol.py").read_text(encoding="utf-8")

    # 2. Orchestrator refuses env_unavailable_after_valid_edits when workspace diff is empty
    class EmptyDiffProvider:
        def propose_plan(self, issue, snapshot, state, budget, schema):
            return {"steps": [{
                "step_id": "edit-empty",
                "objective": "Update Symbol",
                "dependencies": [],
                "expected_files": ["sympy/core/symbol.py"],
                "action_type": "edit_file",
                "acceptance_checks": ["edited"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            return {
                "type": "edit_file",
                "path": "sympy/core/symbol.py",
                "edits": [{"old_text": "    __slots__ = ()", "new_text": "    __slots__ = ('_x',)"}],
            }

    orch2 = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=1), EmptyDiffProvider())
    orch2.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'mpmath'", exit_code=2,
    )
    # Simulate empty actual workspace diff despite recorded mutation / progress.artifacts
    orch2._workspace_changed_files = lambda: []
    progress2, _ = orch2.run_persistent(IssueSpec("Fix Symbol", "Empty diff check", ["works"]))
    assert progress2.rounds[0].stop_reason != "env_unavailable_after_valid_edits"
    assert progress2.rounds[0].stop_reason == "no_progress_or_blocked"


def test_precollection_pytest_crash_classified_as_env_unavailable_and_unverified(git_repo: Path):
    crash_stderr = (
        "Traceback (most recent call last):\n"
        '  File "astropy/extern/configobj/configobj.py", line 597, in __setitem__\n'
        "    elif isinstance(value, collections.Mapping) and not unrepr:\n"
        "AttributeError: module 'collections' has no attribute 'Mapping'\n"
    )
    crash_res = ToolResult("run_command", False, stderr=crash_stderr, exit_code=1)
    assert Verifier.classify_host_test_result(crash_res) == HostTestStatus.ENV_UNAVAILABLE

    real_fail = ToolResult("run_command", False, stdout="=== test session starts ===\n1 failed in 0.10s", exit_code=1)
    assert Verifier.classify_host_test_result(real_fail) == HostTestStatus.TEST_FAILED

    _init_repo(git_repo, {"mod.py": "x = 1\n"})
    repo = RepositoryAdapter(git_repo)
    before = repo.read_file("mod.py")
    res = repo.edit_file("mod.py", [{"old_text": "x = 1", "new_text": "x = 2"}])
    rec = ExecutionRecord(
        "s1", ["mod.py"],
        {"type": "edit_file", "path": "mod.py", "edits": [{"old_text": "x = 1", "new_text": "x = 2"}]},
        before, res,
    )
    verification = Verifier().verify(repo, [rec], crash_res)
    assert verification.host_test_status == HostTestStatus.ENV_UNAVAILABLE
    assert verification.verified is False
    assert verification.status == VerificationStatus.REJECTED


def test_is_test_file_path_and_test_only_edit_guard_under_env_unavailable(git_repo: Path):
    assert _is_test_file_path("astropy/coordinates/tests/test_sky_coord.py") is True
    assert _is_test_file_path("pkg/test/helpers.py") is True
    assert _is_test_file_path("foo_test.py") is True
    assert _is_test_file_path("conftest.py") is True
    assert _is_test_file_path("astropy/coordinates/sky_coordinate.py") is False
    assert _is_test_file_path("src/mod.py") is False

    # 1. Test-only edit on R1 while plan expects production source file continues to R2;
    #    R2 edits production file -> fast-exits env_unavailable_after_valid_edits, verified=False.
    _init_repo(git_repo, {
        "astropy/coordinates/sky_coordinate.py": "def resolve_attr(x):\n    return x\n",
        "astropy/coordinates/tests/test_sky_coord.py": "def test_attr():\n    assert True\n",
    })

    seen_plan_prompts: list[str] = []

    class TestOnlyThenSourceProvider:
        def __init__(self):
            self.round_idx = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.round_idx += 1
            seen_plan_prompts.append(OllamaProvider.build_plan_messages(issue, snapshot, state, budget)[1]["content"])
            if self.round_idx == 1:
                return {"steps": [
                    {
                        "step_id": "edit-test",
                        "objective": "Add regression test",
                        "dependencies": [],
                        "expected_files": ["astropy/coordinates/tests/test_sky_coord.py"],
                        "action_type": "edit_file",
                        "acceptance_checks": ["test added"],
                        "risk_level": "low",
                        "estimated_cost": 1,
                    },
                    {
                        "step_id": "edit-src",
                        "objective": "Placeholder step",
                        "dependencies": [],
                        "expected_files": ["astropy/coordinates/sky_coordinate.py"],
                        "action_type": "read_file",
                        "acceptance_checks": ["read"],
                        "risk_level": "low",
                        "estimated_cost": 1,
                    },
                ]}
            return {"steps": [{
                "step_id": "fix-src",
                "objective": "Fix sky_coordinate.py",
                "dependencies": [],
                "expected_files": ["astropy/coordinates/sky_coordinate.py"],
                "action_type": "edit_file",
                "acceptance_checks": ["fixed"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            if step.action_type == "read_file":
                return {"type": "read_file", "path": "astropy/coordinates/sky_coordinate.py", "start_line": 1, "end_line": 5}
            if step.step_id == "edit-test":
                return {
                    "type": "edit_file",
                    "path": "astropy/coordinates/tests/test_sky_coord.py",
                    "edits": [{"old_text": "    assert True", "new_text": "    assert 1 == 1"}],
                }
            return {
                "type": "edit_file",
                "path": "astropy/coordinates/sky_coordinate.py",
                "edits": [{"old_text": "    return x", "new_text": "    return x + 1"}],
            }

    orch = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=5), TestOnlyThenSourceProvider())
    orch.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'erfa'", exit_code=2,
    )
    progress, rounds = orch.run_persistent(IssueSpec("Fix SkyCoord", "Fix sky_coordinate.py", ["works"]))
    assert len(rounds) == 2
    assert progress.rounds[0].stop_reason == "continue_test_only_edits"
    assert rounds[0][1].audit_result.verified is False
    assert "Only test files were modified" in seen_plan_prompts[1]
    assert progress.rounds[1].stop_reason == "env_unavailable_after_valid_edits"
    assert rounds[1][1].audit_result.verified is False
    assert progress.status == ProgressStatus.BLOCKED

    # 2. Plan targeting ONLY test files still fast-exits on R1
    class OnlyTestPlanProvider:
        def propose_plan(self, issue, snapshot, state, budget, schema):
            return {"steps": [{
                "step_id": "t1",
                "objective": "Update test only",
                "dependencies": [],
                "expected_files": ["astropy/coordinates/tests/test_sky_coord.py"],
                "action_type": "edit_file",
                "acceptance_checks": ["updated"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            return {
                "type": "edit_file",
                "path": "astropy/coordinates/tests/test_sky_coord.py",
                "edits": [{"old_text": "    assert 1 == 1", "new_text": "    assert 2 == 2"}],
            }

    orch_tests_only = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=5), OnlyTestPlanProvider())
    orch_tests_only.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'erfa'", exit_code=2,
    )
    prog_to, rounds_to = orch_tests_only.run_persistent(IssueSpec("Test update", "Update test file", ["ok"]))
    assert len(rounds_to) == 1
    assert prog_to.rounds[0].stop_reason == "env_unavailable_after_valid_edits"

    # 3. Repeated test-only rounds with no new diff progress trip the 2-round stagnation guard
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "clean-before-stagnation"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    class StuckTestOnlyProvider:
        def __init__(self):
            self.r = 0

        def propose_plan(self, issue, snapshot, state, budget, schema):
            self.r += 1
            expected = (
                ["astropy/coordinates/tests/test_sky_coord.py", "astropy/coordinates/sky_coordinate.py"]
                if self.r == 1
                else ["astropy/coordinates/sky_coordinate.py"]
            )
            return {"steps": [{
                "step_id": f"loop-{self.r}",
                "objective": "Modify sky_coordinate.py or test",
                "dependencies": [],
                "expected_files": expected,
                "action_type": "edit_file",
                "acceptance_checks": ["fixed"],
                "risk_level": "low",
                "estimated_cost": 1,
            }]}

        def propose_action(self, issue, step, snapshot, state):
            if self.r == 1:
                return {
                    "type": "edit_file",
                    "path": "astropy/coordinates/tests/test_sky_coord.py",
                    "edits": [{"old_text": "    assert 2 == 2", "new_text": "    assert 3 == 3"}],
                }
            return {"type": "finish", "message": "nothing else"}

    orch_stag = Orchestrator(AgentConfig(workspace=str(git_repo), provider="ollama", max_rounds=6), StuckTestOnlyProvider())
    orch_stag.repository.run_command = lambda args, timeout=None: ToolResult(
        "run_command", False, stderr="ModuleNotFoundError: No module named 'erfa'", exit_code=2,
    )
    prog_stag, rounds_stag = orch_stag.run_persistent(IssueSpec("Stuck", "Still test-only", ["ok"]))
    assert len(rounds_stag) == 3
    assert len(rounds_stag) < 6
    assert prog_stag.rounds[0].stop_reason == "continue_test_only_edits"
    assert prog_stag.rounds[1].stop_reason == "continue_test_only_edits"
    assert prog_stag.rounds[-1].stop_reason == "stagnation"
    assert prog_stag.status == ProgressStatus.BLOCKED
