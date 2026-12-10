"""Gemini provider contract tests; all API responses are mocked."""

import json
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest

from agent.errors import LLMConnectionError, LLMResponseError
from agent.llm.gemini import GeminiProvider, _resolve_api_version
from agent.models import BudgetLedger, IssueSpec, PlanStep, RepositorySnapshot, TaskState


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            if isinstance(self.error, list):
                error = self.error.pop(0) if self.error else None
                if error is not None:
                    raise error
            else:
                raise self.error
        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.models = FakeModels(response, error)


def _response(text='{"type":"finish","message":"done"}', *, usage=True):
    metadata = (
        SimpleNamespace(
            prompt_token_count=25, candidates_token_count=9,
            thoughts_token_count=11, total_token_count=45,
        ) if usage else None
    )
    return SimpleNamespace(text=text, usage_metadata=metadata, model_version="gemini-3.8-flash")


def test_successful_structured_response_normalizes_tokens_and_thinking():
    client = FakeClient(_response())
    provider = GeminiProvider(client=client, thinking_level="high")
    result = provider.chat([
        {"role": "system", "content": "Return JSON."},
        {"role": "user", "content": "Do the task."},
    ])
    sent = client.models.calls[0]
    assert result.content == {"type": "finish", "message": "done"}
    assert result.provider == "gemini"
    assert result.model == "gemini-3.8-flash"
    assert (result.prompt_tokens, result.output_tokens, result.total_tokens) == (25, 20, 45)
    assert result.usage_available is True
    assert result.effective_thinking is True
    assert result.reasoning_config == "high"
    assert result.duration_source == "locally_measured"
    assert sent["config"]["response_mime_type"] == "application/json"
    assert sent["config"]["thinking_config"] == {"thinking_level": "high"}
    assert sent["config"]["system_instruction"] == "Return JSON."
    assert sent["contents"] == [{"role": "user", "parts": [{"text": "Do the task."}]}]


def test_plan_schema_is_passed_to_gemini_structured_output():
    client = FakeClient(_response('{"steps":[]}'))
    provider = GeminiProvider(client=client)
    schema = {"type": "object", "properties": {"steps": {"type": "array"}}}
    issue = IssueSpec("issue", "description")
    snapshot = RepositorySnapshot(".", [], {}, "clean", None, "clean", None)
    provider.propose_plan(issue, snapshot, TaskState(issue), BudgetLedger(), schema)
    sent = client.models.calls[0]
    assert sent["config"]["response_schema"] == schema
    assert "temperature" not in sent["config"]
    assert sent["config"]["thinking_config"]["thinking_level"] == "medium"


def test_action_schema_is_passed_to_gemini_structured_output():
    client = FakeClient(_response())
    provider = GeminiProvider(client=client)
    issue = IssueSpec("issue", "description")
    step = PlanStep("step", "make change")
    snapshot = RepositorySnapshot(".", [], {}, "clean", None, "clean", None)
    provider.propose_action(issue, step, snapshot, TaskState(issue))
    schema = client.models.calls[0]["config"]["response_schema"]
    assert schema["required"] == ["type"]
    assert schema["properties"]["type"]["enum"] == ["write_file", "edit_file", "finish"]
    assert len(schema["anyOf"]) == 3
    assert all("additionalProperties" not in branch for branch in schema["anyOf"])


def test_response_schema_strips_unsupported_additional_properties_recursively():
    client = FakeClient(_response('{"steps":[]}'))
    provider = GeminiProvider(client=client)
    schema = {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"name": {"type": "string"}},
                },
            },
        },
        "additionalProperties": False,
    }

    provider.chat([{"role": "user", "content": "Return a plan."}], format=schema)

    sent_schema = client.models.calls[0]["config"]["response_schema"]
    assert "additionalProperties" not in sent_schema
    assert "additionalProperties" not in sent_schema["properties"]["steps"]["items"]
    # Caller-owned schema is unchanged, and local Planner validation remains strict.
    assert schema["additionalProperties"] is False
    assert schema["properties"]["steps"]["items"]["additionalProperties"] is False


def test_gemini_3_omits_custom_sampling_parameters_for_plan_and_action():
    client = FakeClient(_response())
    provider = GeminiProvider(client=client)
    provider.chat([{"role": "user", "content": "hello"}], options={"temperature": 0.0})
    config = client.models.calls[0]["config"]
    assert not {"temperature", "top_p", "top_k", "candidate_count"} & config.keys()


def test_older_gemini_model_keeps_existing_temperature_behavior():
    client = FakeClient(_response())
    provider = GeminiProvider(model="gemini-2.5-flash", client=client)
    provider.chat([{"role": "user", "content": "hello"}], options={"temperature": 0.2})
    assert client.models.calls[0]["config"]["temperature"] == 0.2


def test_action_json_uses_existing_action_prompt_and_normalizes_result():
    client = FakeClient(_response('{"type":"edit_file","path":"src/a.py","edits":[]}'))
    provider = GeminiProvider(client=client)
    issue = IssueSpec("issue", "change a file")
    step = PlanStep("S1", "make the requested edit", expected_files=["src/a.py"])
    snapshot = RepositorySnapshot(".", ["src/a.py"], {}, "", None, "", None, {"src/a.py": "x=1"})
    result = provider.propose_action(issue, step, snapshot, TaskState(issue))
    assert result.content["type"] == "edit_file"
    user_message = client.models.calls[0]["contents"][0]["parts"][0]["text"]
    assert "Available Files in Repository" in user_message
    assert "edit_file" in user_message


def test_usage_unavailable_is_not_reported_as_zero_measured_tokens():
    result = GeminiProvider(client=FakeClient(_response(usage=False))).chat(
        [{"role": "user", "content": "Return JSON."}],
    )
    assert result.usage_available is False


def test_missing_api_key_fails_without_echoing_secret(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(LLMConnectionError, match="GEMINI_API_KEY is required"):
        GeminiProvider()


def test_sdk_client_uses_configured_timeout_and_one_attempt(monkeypatch):
    captured = {}
    google = ModuleType("google")
    google.__path__ = []
    genai = ModuleType("google.genai")
    types = SimpleNamespace(
        HttpOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        HttpRetryOptions=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    genai.types = types
    genai.Client = lambda **kwargs: captured.update(kwargs) or FakeClient(_response())
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-never-logged")

    provider = GeminiProvider(timeout=7.5)
    assert provider.client is not None
    assert captured["api_key"] == "test-key-never-logged"
    assert captured["http_options"].timeout == 7500
    assert captured["http_options"].retry_options.attempts == 1
    assert captured["http_options"].api_version == "v1"


def test_stable_and_preview_models_resolve_expected_api_versions():
    assert _resolve_api_version("gemini-3.5-flash-lite") == "v1"
    assert _resolve_api_version("gemini-3.8-flash") == "v1"
    assert _resolve_api_version("gemini-4-hydrogen") == "v1"
    assert _resolve_api_version("gemini-3.6-flash") == "v1"
    assert _resolve_api_version("gemini-3-flash-preview") == "v1beta"
    assert _resolve_api_version("models/gemini-3.1-pro-preview") == "v1beta"


def test_preview_model_passes_v1beta_to_sdk_http_options(monkeypatch):
    captured = {}
    google = ModuleType("google")
    google.__path__ = []
    genai = ModuleType("google.genai")
    types = SimpleNamespace(
        HttpOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        HttpRetryOptions=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    genai.types = types
    genai.Client = lambda **kwargs: captured.update(kwargs) or FakeClient(_response())
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    provider = GeminiProvider(model="gemini-3-flash-preview")

    assert provider.api_version == "v1beta"
    assert captured["http_options"].api_version == "v1beta"


def test_explicit_and_environment_api_version_overrides(monkeypatch):
    monkeypatch.setenv("GEMINI_API_VERSION", "v1beta")
    assert GeminiProvider(model="gemini-3.5-flash-lite", client=FakeClient()).api_version == "v1beta"
    assert GeminiProvider(model="gemini-3-flash-preview", api_version="v1", client=FakeClient()).api_version == "v1"
    assert _resolve_api_version("gemini-3-flash-preview", "v1") == "v1"


@pytest.mark.parametrize("value", ["", "v2", "V1", "beta"])
def test_invalid_api_version_is_rejected(value, monkeypatch):
    with pytest.raises(ValueError, match="api_version must be 'v1' or 'v1beta'"):
        GeminiProvider(model="gemini-3.5-flash-lite", api_version=value, client=FakeClient())
    monkeypatch.setenv("GEMINI_API_VERSION", value)
    if value:
        with pytest.raises(ValueError, match="api_version must be 'v1' or 'v1beta'"):
            GeminiProvider(model="gemini-3.5-flash-lite", client=FakeClient())
    else:
        assert GeminiProvider(model="gemini-3.5-flash-lite", client=FakeClient()).api_version == "v1"


def test_run_manifest_excludes_secret_and_unselected_provider_settings(monkeypatch):
    from agent.benchmarks.swebench import _safe_config_record
    from agent.models import AgentConfig

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-never-logged")
    config = AgentConfig(workspace=".", provider="gemini", llm_model="gemini-3.8-flash")
    record = _safe_config_record(config)
    assert record["gemini_thinking_level"] == "medium"
    assert "ollama_think" not in record
    assert "GEMINI_API_KEY" not in record
    assert "test-key-never-logged" not in json.dumps(record)


@pytest.mark.parametrize("code", [408, 429, 500, 503])
def test_rate_limit_and_transient_statuses_are_bounded_provider_errors(code):
    error = RuntimeError("sensitive key should not be logged")
    error.code = code
    with pytest.raises(LLMConnectionError) as raised:
        GeminiProvider(client=FakeClient(error=error), max_retries=0, sleep=lambda _: None).chat(
            [{"role": "user", "content": "Return JSON."}],
        )
    assert "sensitive key" not in str(raised.value)


@pytest.mark.parametrize(("code", "recovery_attempt"), [(503, 4), (504, 5)])
def test_transient_server_error_recovers_after_multiple_retries(code, recovery_attempt):
    error = RuntimeError("temporary server error")
    error.code = code
    client = FakeClient(_response(), error=[error for _ in range(recovery_attempt - 1)])
    delays = []
    provider = GeminiProvider(client=client, sleep=delays.append)

    result = provider.chat([{"role": "user", "content": "Return JSON."}])

    assert result.content == {"type": "finish", "message": "done"}
    assert len(client.models.calls) == recovery_attempt
    assert delays == [3.0, 6.0, 12.0, 24.0][:recovery_attempt - 1]


@pytest.mark.parametrize("code", [400, 404])
def test_nonretryable_bad_request_fails_without_sleep(code):
    error = RuntimeError("invalid request")
    error.code = code
    client = FakeClient(_response(), error=error)
    delays = []
    provider = GeminiProvider(client=client, sleep=delays.append)

    with pytest.raises(LLMResponseError, match=f"HTTP {code}"):
        provider.chat([{"role": "user", "content": "Return JSON."}])

    assert len(client.models.calls) == 1
    assert delays == []


def test_default_transient_retry_exhaustion_uses_75_second_window():
    error = RuntimeError("overloaded")
    error.code = 503
    client = FakeClient(_response(), error=error)
    delays = []
    provider = GeminiProvider(client=client, sleep=delays.append)

    with pytest.raises(LLMConnectionError, match="503.*6 attempts") as raised:
        provider.chat([{"role": "user", "content": "Return JSON."}])

    assert len(client.models.calls) == 6
    assert delays == [3.0, 6.0, 12.0, 24.0, 30.0]
    assert raised.value.provider_diagnostics["http_code"] == 503


def test_explicit_retry_overrides_keep_deterministic_schedule():
    error = RuntimeError("overloaded")
    error.code = 504
    client = FakeClient(_response(), error=error)
    delays = []
    provider = GeminiProvider(client=client, sleep=delays.append, max_retries=2,
                              retry_base_delay=4.0, retry_max_delay=5.0)

    with pytest.raises(LLMConnectionError, match="504.*3 attempts"):
        provider.chat([{"role": "user", "content": "Return JSON."}])

    assert len(client.models.calls) == 3
    assert delays == [4.0, 5.0]


def test_http_400_exposes_sanitized_provider_diagnostics_without_prompt_or_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "private-test-key")
    error = RuntimeError("Invalid value private-test-key for prompt: secret prompt text")
    error.code = 400
    error.status = "INVALID_ARGUMENT"
    error.message = "Invalid value private-test-key for prompt: secret prompt text"
    error.details = [{"fieldViolations": [{"field": "generationConfig.temperature", "description": "unsupported"}]}]
    provider = GeminiProvider(client=FakeClient(error=error))
    with pytest.raises(LLMResponseError) as raised:
        provider.chat([{"role": "user", "content": "secret prompt text"}])
    diagnostic = raised.value.provider_diagnostics
    assert diagnostic["http_code"] == 400
    assert diagnostic["api_status"] == "INVALID_ARGUMENT"
    assert diagnostic["field_violations"] == [
        {"field": "generationConfig.temperature", "description": "unsupported"},
    ]
    assert "private-test-key" not in json.dumps(diagnostic)
    assert "secret prompt text" not in json.dumps(diagnostic)


def test_planner_preserves_safe_gemini_error_diagnostics_in_run_usage():
    from agent.planner import Planner

    class FailedProvider:
        def propose_plan(self, *args):
            error = LLMResponseError("Gemini API rejected the request (HTTP 400)")
            error.provider_diagnostics = {
                "http_code": 400,
                "api_status": "INVALID_ARGUMENT",
                "field_violations": [{"field": "generationConfig.temperature"}],
            }
            raise error

    issue = IssueSpec("issue", "description")
    state = TaskState(issue)
    snapshot = RepositorySnapshot(".", [], {}, "clean", None, "clean", None)
    with pytest.raises(LLMResponseError):
        Planner(FailedProvider()).create_plan(issue, snapshot, state)
    usage = state.transient["last_llm_usage"]
    assert usage["provider_diagnostics"]["http_code"] == 400


def test_timeout_is_classified_without_sdk_retry():
    with pytest.raises(LLMConnectionError, match="timed out"):
        GeminiProvider(client=FakeClient(error=TimeoutError())).chat(
            [{"role": "user", "content": "Return JSON."}],
        )


@pytest.mark.parametrize("text", ["not json", "[]", ""])
def test_malformed_or_non_object_model_responses_are_rejected(text):
    with pytest.raises(LLMResponseError):
        GeminiProvider(client=FakeClient(_response(text))).chat(
            [{"role": "user", "content": "Return JSON."}],
        )


