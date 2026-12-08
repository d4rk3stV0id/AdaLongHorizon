"""Unit tests for OllamaProvider with mocked HTTP layer."""

import io
import json
from unittest import mock
import urllib.error
import pytest

from agent.errors import LLMConnectionError, LLMResponseError
from agent.llm.ollama import ACTION_RESPONSE_SCHEMA, OllamaProvider
from agent.models import IssueSpec, PlanStep, RepositorySnapshot, TaskState


def _make_http_response(status_code: int, payload: dict) -> mock.MagicMock:
    """Create a mock HTTP response context manager."""
    resp = mock.MagicMock()
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    resp.status = status_code
    mock_cm = mock.MagicMock()
    mock_cm.__enter__.return_value = resp
    mock_cm.__exit__.return_value = None
    return mock_cm


def test_successful_structured_response_and_metadata_extraction():
    """Verify JSON parsing and token/duration metadata extraction from valid Ollama response."""
    raw_payload = {
        "model": "qwen3:8b",
        "created_at": "2026-10-19T23:00:00Z",
        "message": {
            "role": "assistant",
            "content": json.dumps({"type": "write_file", "path": "src/utils.py", "content": "x = 1"}),
        },
        "total_duration": 450_000_000,  # 450 ms in nanoseconds
        "prompt_eval_duration": 100_000_000,
        "eval_duration": 300_000_000,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 55,
        "eval_count": 30,
    }

    provider = OllamaProvider(host="http://localhost:11434", model="qwen3:8b")

    with mock.patch("urllib.request.urlopen", return_value=_make_http_response(200, raw_payload)):
        response = provider.chat([{"role": "user", "content": "test"}])

    # Structured content
    assert response.content == {"type": "write_file", "path": "src/utils.py", "content": "x = 1"}
    assert response.get("type") == "write_file"
    assert response["path"] == "src/utils.py"
    assert "content" in response

    # Telemetry
    assert response.model == "qwen3:8b"
    assert response.prompt_tokens == 55
    assert response.output_tokens == 30
    assert response.total_tokens == 85
    assert response.duration_ms == 450.0
    assert response.provider == "ollama"
    assert response.done is True
    assert response.done_reason == "stop"
    assert response.prompt_eval_duration_ms == 100.0
    assert response.eval_duration_ms == 300.0
    assert response.usage_available is True


def test_markdown_codeblock_stripped():
    """Verify that JSON wrapped in markdown codeblocks is parsed cleanly."""
    fenced = '```json\n{"type": "finish", "message": "Done!"}\n```'
    raw_payload = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": fenced},
        "prompt_eval_count": 10,
        "eval_count": 5,
        "total_duration": 100_000_000,
    }

    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", return_value=_make_http_response(200, raw_payload)):
        response = provider.chat([{"role": "user", "content": "test"}])

    assert response.content == {"type": "finish", "message": "Done!"}
    assert response.get("type") == "finish"


def test_thinking_trace_is_never_used_as_action_json():
    """Reasoning text must never be mistaken for a user-facing action."""
    raw_payload = {
        "model": "qwen3:8b",
        "message": {
            "role": "assistant",
            "content": "",
            "thinking": 'Thinking about it... {\n  "type": "write_file",\n  "path": "test.py",\n  "content": ""\n}',
        },
        "prompt_eval_count": 20,
        "eval_count": 15,
        "total_duration": 200_000_000,
    }

    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", return_value=_make_http_response(200, raw_payload)):
        with pytest.raises(LLMResponseError, match="empty response"):
            provider.chat([{"role": "user", "content": "test"}])


def test_thinking_enabled_is_sent_to_ollama_api():
    raw = {"model": "qwen3:8b", "message": {"content": '{"type":"finish"}'}}
    provider = OllamaProvider(model="qwen3:8b", think=True)
    sent = {}

    def fake_urlopen(req, timeout):
        if req.full_url.endswith("/api/show"):
            return _make_http_response(200, {"thinking": {"values": [False, True]}})
        sent.update(json.loads(req.data.decode("utf-8")))
        return _make_http_response(200, raw)

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = provider.chat([{"role": "user", "content": "test"}])
    assert sent["think"] is True
    assert result.effective_thinking is True
    assert result.reasoning_config == "enabled"


def test_model_without_thinking_capability_is_called_with_thinking_disabled():
    seen = {}

    def fake_urlopen(req, timeout):
        if req.full_url.endswith("/api/show"):
            return _make_http_response(200, {"thinking": {"values": [False]}})
        seen.update(json.loads(req.data.decode("utf-8")))
        return _make_http_response(200, {
            "model": "plain-model", "message": {"content": '{"type":"finish"}'},
        })

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = OllamaProvider(model="plain-model", think=True).chat(
            [{"role": "user", "content": "test"}],
        )
    assert seen["think"] is False
    assert result.effective_thinking is False
    assert result.reasoning_config == "unsupported_disabled"


def test_unsupported_thinking_gets_one_fallback_request():
    error = urllib.error.HTTPError(
        "http://localhost:11434/api/chat", 400, "Bad Request", None,
        io.BytesIO(b'{"error":"thinking is not supported by this model"}'),
    )
    raw = {"model": "plain-model", "message": {"content": '{"type":"finish"}'}}
    seen = []

    def fake_urlopen(req, timeout):
        if req.full_url.endswith("/api/show"):
            raise urllib.error.URLError("capability metadata is unavailable")
        seen.append(json.loads(req.data.decode("utf-8"))["think"])
        if len(seen) == 1:
            raise error
        return _make_http_response(200, raw)

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = OllamaProvider(model="plain-model", think=True).chat(
            [{"role": "user", "content": "test"}],
        )
    assert seen == [True, False]
    assert result.effective_thinking is False
    assert result.reasoning_config == "unsupported_fallback_disabled"


def test_malformed_json_response_raises():
    """Verify LLMResponseError is raised when model returns unparseable JSON."""
    raw_payload = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "Here is your JSON: {unclosed quote"},
    }

    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", return_value=_make_http_response(200, raw_payload)):
        with pytest.raises(LLMResponseError, match="invalid JSON"):
            provider.chat([{"role": "user", "content": "test"}])


def test_non_dict_json_response_raises():
    """Verify LLMResponseError is raised when model returns a list or primitive instead of an object."""
    raw_payload = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "[1, 2, 3]"},
    }

    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", return_value=_make_http_response(200, raw_payload)):
        with pytest.raises(LLMResponseError, match="Expected JSON object"):
            provider.chat([{"role": "user", "content": "test"}])


def test_empty_response_raises():
    """Verify LLMResponseError is raised when model returns an empty string."""
    raw_payload = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": ""},
    }

    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", return_value=_make_http_response(200, raw_payload)):
        with pytest.raises(LLMResponseError, match="empty response"):
            provider.chat([{"role": "user", "content": "test"}])


@pytest.mark.parametrize("raw", [[], None, "not an object"])
def test_non_object_api_response_raises_cleanly(raw):
    provider = OllamaProvider()
    with pytest.raises(LLMResponseError, match="JSON object"):
        provider._parse_chat_response(raw)


def test_missing_model_in_api_response_raises_cleanly():
    provider = OllamaProvider()
    with pytest.raises(LLMResponseError, match="missing a valid model"):
        provider._parse_chat_response({"message": {"content": '{"ok": true}'}})


def test_invalid_model_in_api_response_raises_cleanly():
    provider = OllamaProvider()
    with pytest.raises(LLMResponseError, match="missing a valid model"):
        provider._parse_chat_response({"model": 8, "message": {"content": '{"ok": true}'}})


def test_invalid_usage_metadata_raises_cleanly():
    provider = OllamaProvider()
    raw = {
        "model": "qwen3:8b",
        "message": {"content": '{"ok": true}'},
        "prompt_eval_count": "many",
    }
    with pytest.raises(LLMResponseError, match="invalid prompt_eval_count"):
        provider._parse_chat_response(raw)


def test_absent_usage_counts_are_marked_unavailable():
    provider = OllamaProvider()
    response = provider._parse_chat_response({
        "model": "qwen3:8b", "message": {"content": '{"ok": true}'},
    })
    assert response.usage_available is False


def test_malformed_api_json_raises_cleanly():
    response = mock.MagicMock()
    response.read.return_value = b"not json"
    context = mock.MagicMock()
    context.__enter__.return_value = response
    context.__exit__.return_value = None
    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", return_value=context):
        with pytest.raises(LLMResponseError, match="malformed JSON"):
            provider.chat([{"role": "user", "content": "test"}])


def test_http_error_handling():
    """Verify LLMResponseError is raised when Ollama returns HTTP 500 or 404."""
    http_err = urllib.error.HTTPError(
        url="http://localhost:11434/api/chat",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=io.BytesIO(b'{"error": "model crashed"}'),
    )

    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(LLMResponseError, match="Ollama HTTP 500"):
            provider.chat([{"role": "user", "content": "test"}])


def test_connection_failure_handling():
    """Verify LLMConnectionError is raised when Ollama daemon is not reachable."""
    url_err = urllib.error.URLError("Connection refused")

    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", side_effect=url_err):
        with pytest.raises(LLMConnectionError, match="Failed to connect to Ollama"):
            provider.chat([{"role": "user", "content": "test"}])


def test_timeout_handling():
    """Verify LLMConnectionError is raised when request times out."""
    provider = OllamaProvider()
    with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        with pytest.raises(LLMConnectionError, match="Failed to connect to Ollama"):
            provider.chat([{"role": "user", "content": "test"}])


def test_propose_action_request_formatting():
    """Verify propose_action formats issue, step, and repository snapshot into chat request."""
    provider = OllamaProvider(model="qwen3:8b")
    issue = IssueSpec("Add multiply", "Add a multiply function", ["returns product"])
    step = PlanStep("step-1", "Implement function", expected_files=["src/math.py"])
    snapshot = RepositorySnapshot(
        "root", ["src/init.py", "unrelated.py"], {}, "", None, "", None,
        {"src/math.py": '"""Math helpers."""\n\nvalue = 1\n'},
    )
    state = TaskState(issue)

    sent_body = None

    def fake_urlopen(req, timeout):
        nonlocal sent_body
        sent_body = json.loads(req.data.decode("utf-8"))
        return _make_http_response(
            200,
            {
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": '{"type": "finish", "message": "done"}'},
                "prompt_eval_count": 100,
                "eval_count": 20,
                "total_duration": 150_000_000,
            },
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        response = provider.propose_action(issue, step, snapshot, state)

    assert sent_body is not None
    assert sent_body["model"] == "qwen3:8b"
    assert sent_body["format"] == ACTION_RESPONSE_SCHEMA
    assert sent_body["format"]["required"] == ["type"]
    assert sent_body["format"]["properties"]["type"]["enum"] == ["write_file", "edit_file", "finish"]
    assert {branch["properties"]["type"]["enum"][0] for branch in sent_body["format"]["anyOf"]} == {
        "write_file", "edit_file", "finish",
    }
    assert sent_body["think"] is False
    assert sent_body["think"] is False
    assert len(sent_body["messages"]) == 2
    assert "Add multiply" in sent_body["messages"][1]["content"]
    assert "src/math.py" in sent_body["messages"][1]["content"]
    assert "Acceptance Criteria" in sent_body["messages"][1]["content"]
    assert "write_file" in sent_body["messages"][1]["content"]
    assert "edit_file" in sent_body["messages"][1]["content"]
    assert '"edits": [{"old_text":' in sent_body["messages"][0]["content"]
    assert "exact, unique text" in sent_body["messages"][0]["content"]
    assert "exactly once" in sent_body["messages"][1]["content"]
    assert "write_file only for new files or explicitly requested full replacement" in sent_body["messages"][1]["content"]
    assert "Tests must import every symbol they use; add a separate edit for any missing import" in sent_body["messages"][1]["content"]
    assert "multiple exact replacements in the same file" in sent_body["messages"][1]["content"]
    assert "Keep edits small and preserve unrelated content" in sent_body["messages"][1]["content"]
    assert "Math helpers." in sent_body["messages"][1]["content"]
    assert "secret = True" not in sent_body["messages"][1]["content"]
    assert response.content["type"] == "finish"


def test_thinking_text_is_exposed_separately_from_content():
    raw_payload = {
        "model": "qwen3:8b",
        "message": {
            "role": "assistant",
            "content": '{"type":"finish","message":"done"}',
            "thinking": "Reasoning is provided in a separate field.",
        },
        "prompt_eval_count": 3,
        "eval_count": 20,
        "total_duration": 100_000_000,
    }
    response = OllamaProvider()._parse_chat_response(raw_payload)
    assert response.content == {"type": "finish", "message": "done"}
    assert response.thinking == "Reasoning is provided in a separate field."
    assert response.output_tokens == 20


def test_propose_plan_uses_json_schema_and_bounded_generation_settings():
    provider = OllamaProvider(model="qwen3:8b")
    issue = IssueSpec("Add multiply", "Add multiply(a, b)", ["returns product"])
    snapshot = RepositorySnapshot(
        ".", ["src/utils.py", "tests/test_utils.py"], {}, "clean", None, "clean", ["pytest", "-q"],
    )
    state = TaskState(issue)
    schema = {
        "type": "object", "properties": {"steps": {"type": "array", "items": {"type": "object"}}},
        "required": ["steps"], "additionalProperties": False,
    }
    raw = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": '{"steps": []}'},
        "prompt_eval_count": 40, "eval_count": 5, "total_duration": 100_000_000,
    }
    request_body = None

    def fake_urlopen(req, timeout):
        nonlocal request_body
        request_body = json.loads(req.data.decode("utf-8"))
        return _make_http_response(200, raw)

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        response = provider.propose_plan(issue, snapshot, state, state.budget, schema)

    assert request_body["format"] == schema
    assert request_body["think"] is False
    assert request_body["options"] == {"temperature": 0.0, "num_gpu": 999, "num_predict": 1536}
    prompt = request_body["messages"][1]["content"]
    assert "Add multiply(a, b)" in prompt
    assert "returns product" in prompt
    assert "src/utils.py" in prompt
    assert response.content == {"steps": []}


def test_planning_prompt_includes_replanning_context_only_when_present():
    issue = IssueSpec("Issue", "Original problem")
    snapshot = RepositorySnapshot(".", ["src/a.py"], {}, "clean", None, "clean", None)
    state = TaskState(issue)
    baseline = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)

    state.transient["replanning_context"] = {}
    assert OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget) == baseline

    state.transient["replanning_context"] = {
        "recent_outcomes": [{"kind": "no_progress", "detail": "pytest failed in test_edge_case"}],
        "remaining_subgoals": [{"step_id": "fix-edge-case", "objective": "Handle empty input"}],
    }
    replanning_messages = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)
    rendered = replanning_messages[1]["content"]
    assert "Replanning failure and remaining-subgoal context" in rendered
    assert "pytest failed in test_edge_case" in rendered
    assert "Handle empty input" in rendered


def test_compact_prompts_reduce_large_context_and_preserve_target_contents():
    issue_text = "Fix parsing in src/package/target.py. " + ("Detailed diagnostic context. " * 600)
    issue_text += " <!-- " + ("hidden comment payload " * 200) + " -->"
    issue = IssueSpec("Parser regression", issue_text, [issue_text, "Fix parsing in src/package/target.py"])
    files = ["README.md", "CONTRIBUTING.md", "src/package/target.py"] + [
        f"docs/archive/module_{index:03}.md" for index in range(100)
    ]
    instructions = {f"docs/guide_{index}.md": "Large repository instruction text. " * 300 for index in range(8)}
    instructions["AGENTS.md"] = "Preserve existing behavior and run focused tests. " * 120
    target_content = "def parse(value):\n    return value.strip()\n" + ("# target payload\n" * 100)
    snapshot = RepositorySnapshot(".", files, instructions, " M src/package/target.py\n", None, "clean", ["pytest"],
                                  {"src/package/target.py": target_content})
    step = PlanStep("fix-parser", "Fix parser regression in src/package/target.py", expected_files=["src/package/target.py"],
                    action_type="edit_file")
    state = TaskState(issue)
    state.transient["persistent_context"] = {
        "pending_requirements": [{"requirement_id": "R1", "description": issue_text}],
        "verified_facts": ["The parser lives in src/package/target.py"],
        "constraints": ["Keep the public API unchanged"],
    }
    baseline_plan = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)
    baseline_action = OllamaProvider.build_action_messages(issue, step, snapshot, state)
    state.transient["context_mode"] = "compact"
    compact_plan = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)
    compact_action = OllamaProvider.build_action_messages(issue, step, snapshot, state)

    assert len(compact_plan[1]["content"]) <= len(baseline_plan[1]["content"]) * 0.65
    assert len(compact_action[1]["content"]) <= len(baseline_action[1]["content"]) * 0.65
    assert "src/package/target.py" in compact_plan[1]["content"]
    assert "src/package/target.py" in compact_action[1]["content"]
    assert "def parse(value):" in compact_action[1]["content"]
    assert "hidden comment payload" not in compact_plan[1]["content"]
    assert '"reference": "issue description above"' in compact_plan[1]["content"]
    assert "README.md" not in compact_action[1]["content"]


def test_compact_replanning_prompt_bounds_history_and_keeps_failure_delta():
    issue = IssueSpec("Fix bug", "Resolve failure in src/core.py")
    snapshot = RepositorySnapshot(".", ["src/core.py"] + [f"pkg/file_{n}.py" for n in range(60)], {
        "README.md": "large static docs " * 1000, "CONTRIBUTING.md": "contributor guide " * 1000,
        "AGENTS.md": "Follow the test requirements."}, "clean", None,
                                  "clean", None)
    state = TaskState(issue)
    state.transient["replanning_context"] = {
        "selected_requirement_ids": ["R1"],
        "objective": "Fix remaining parser failure",
        "remaining_subgoals": [{"step_id": f"step-{n}", "objective": f"Handle edge case {n}",
                                 "expected_files": ["src/core.py"]} for n in range(20)],
        "recent_outcomes": [{"step_id": f"step-{n}", "kind": "no_progress", "detail": "failure trace " * 300}
                            for n in range(8)],
        "remaining_budget": {"llm": 3, "tool": 4},
    }
    baseline = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)
    state.transient["context_mode"] = "compact"
    compact = OllamaProvider.build_plan_messages(issue, snapshot, state, state.budget)
    assert len(compact[1]["content"]) <= len(baseline[1]["content"]) * 0.65
    assert "failure trace" in compact[1]["content"]
    assert "Handle edge case 0" in compact[1]["content"]
    assert "Handle edge case 15" not in compact[1]["content"]
    assert "large static docs" not in compact[1]["content"]
    assert "contributor guide" not in compact[1]["content"]
