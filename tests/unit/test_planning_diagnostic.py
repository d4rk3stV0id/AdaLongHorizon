"""Planning-only Gemini diagnostic tests; every provider response is mocked."""

import json
import builtins
from pathlib import Path
from types import SimpleNamespace

from agent import planning_diagnostic as diagnostic
from agent.llm.base import LLMResponse
from agent.models import AgentConfig
from agent.telemetry.collector import TelemetryCollector
from agent.telemetry.summary import build_execution_summary


def _plan_json():
    return json.dumps({"steps": [{
        "step_id": "implementation",
        "objective": "Add the utility function",
        "dependencies": [],
        "expected_files": ["src/example.py"],
        "action_type": "write_file",
        "acceptance_checks": ["function exists"],
        "risk_level": "low",
        "estimated_cost": 1,
    }]})


class FakeModels:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeProvider:
    def __init__(self, *, usage_available=True):
        self.calls = 0
        self.action_calls = 0
        self.usage_available = usage_available

    def propose_plan(self, *args):
        self.calls += 1
        return LLMResponse(
            content=json.loads(_plan_json()),
            prompt_tokens=21 if self.usage_available else 0,
            output_tokens=14 if self.usage_available else 0,
            total_tokens=35 if self.usage_available else 0,
            duration_ms=123.0,
            duration_source="locally_measured",
            model=diagnostic.DIAGNOSTIC_MODEL,
            provider="gemini",
            usage_available=self.usage_available,
            reasoning_config="low",
        )

    def propose_action(self, *args):
        self.action_calls += 1
        raise AssertionError("diagnostic must never request an action")


def _config():
    return AgentConfig(workspace=".", provider="gemini", llm_model="ignored-config-model")


def test_selects_gemini_36_low_thinking_and_makes_one_validated_planner_call(tmp_path, monkeypatch):
    actual_provider = FakeProvider()
    captured = {}

    def provider_factory(**kwargs):
        captured.update(kwargs)
        return actual_provider

    monkeypatch.setattr(diagnostic, "GeminiProvider", provider_factory)
    result = diagnostic.run_planning_diagnostic(
        config=_config(), output_root=tmp_path / "isolated-run",
    )

    assert captured == {
        "model": "gemini-3.6-flash", "thinking_level": "low", "timeout": 120.0,
    }
    assert actual_provider.calls == 1
    assert actual_provider.action_calls == 0
    assert result["success"] is True
    assert result["plan_valid"] is True
    assert result["request_count"] == 1
    assert result["plan"]["steps"][0]["step_id"] == "implementation"


def test_actual_gemini_provider_normalizes_schema_json_and_usage(tmp_path):
    from agent.llm.gemini import GeminiProvider

    response = SimpleNamespace(
        text=_plan_json(),
        usage_metadata=SimpleNamespace(
            prompt_token_count=21, candidates_token_count=9,
            thoughts_token_count=5, total_token_count=35,
        ),
        model_version="gemini-3.6-flash",
    )
    models = FakeModels(response)
    provider = GeminiProvider(
        model="gemini-3.6-flash", thinking_level="low",
        client=SimpleNamespace(models=models),
    )
    result = diagnostic.run_planning_diagnostic(
        config=_config(), provider=provider, output_root=tmp_path / "provider-run",
    )

    assert result["success"] is True
    assert result["usage_provenance"] == "provider_reported"
    assert result["usage"]["input_tokens"] == 21
    assert result["usage"]["output_tokens"] == 14
    assert result["usage"]["total_tokens"] == 35
    assert len(models.calls) == 1
    sent_config = models.calls[0]["config"]
    assert sent_config["thinking_config"] == {"thinking_level": "low"}
    assert sent_config["response_mime_type"] == "application/json"
    assert sent_config["response_schema"]["properties"]["steps"]
    assert "temperature" not in sent_config


def test_unavailable_usage_is_not_reported_as_estimated_or_zero_actual(tmp_path):
    provider = FakeProvider(usage_available=False)
    result = diagnostic.run_planning_diagnostic(
        config=_config(), provider=provider, output_root=tmp_path / "unavailable-run",
    )

    assert result["usage_provenance"] == "estimated"
    assert result["usage"]["usage_available"] is False
    assert "input_tokens" not in result["usage"]
    assert "output_tokens" not in result["usage"]


def test_telemetry_summary_and_manifest_capture_isolated_planning_evidence(tmp_path):
    result = diagnostic.run_planning_diagnostic(
        config=_config(), provider=FakeProvider(), output_root=tmp_path / "telemetry-run",
    )
    manifest = json.loads(Path(result["manifest_path"]).read_text())
    events = [json.loads(line) for line in Path(result["events_path"]).read_text().splitlines()]

    assert manifest["metadata"]["provider"] == "gemini"
    assert manifest["metadata"]["model"] == "gemini-3.6-flash"
    assert manifest["metadata"]["phase"] == "planning"
    assert manifest["metadata"]["request_count"] == 1
    assert manifest["metadata"]["usage_provenance"] == "provider_reported"
    assert manifest["metadata"]["token_usage"] == {
        "input_tokens": 21, "output_tokens": 14, "total_tokens": 35,
    }
    assert result["summary"]["resource_usage"]["llm_calls"] == 1
    assert result["summary"]["status"] == "completed"
    assert result["summary"]["outcome"]["classification"] == "planning_only_completed"
    assert result["summary"]["activity"]["planning_calls"] == 1
    assert result["summary"]["resource_usage"]["provider_reported_input_tokens"] == 21
    assert result["summary"]["resource_usage"]["provider_reported_output_tokens"] == 14
    assert result["summary"]["resource_usage"]["provider_reported_total_tokens"] == 35
    assert result["summary"]["resource_usage"]["token_provenance"] == "provider_reported"
    assert result["summary"]["resource_usage"]["provider_call_duration_ms"] > 0
    assert result["summary"]["active_execution_duration_ms"] >= result["summary"]["resource_usage"]["provider_call_duration_ms"]
    assert result["summary"]["activity"]["tool_actions_completed"] == 0
    llm_events = [item for item in events if item["event_type"] == "llm_invocation_completed"]
    assert len(llm_events) == 1
    assert llm_events[0]["payload"]["request_count"] == 1
    assert llm_events[0]["payload"]["token_measurement_source"] == "provider_reported"


def test_provider_failure_records_sanitized_diagnostics_and_failed_request(tmp_path):
    class FailedProvider:
        def propose_plan(self, *args):
            error = RuntimeError("Gemini API rejected the request (HTTP 400)")
            error.provider_diagnostics = {"http_code": 400, "api_status": "INVALID_ARGUMENT"}
            raise error

        def propose_action(self, *args):
            raise AssertionError("no action call expected")

    result = diagnostic.run_planning_diagnostic(
        config=_config(), provider=FailedProvider(), output_root=tmp_path / "failed-run",
    )
    events = [json.loads(line) for line in Path(result["events_path"]).read_text().splitlines()]
    event = next(item for item in events if item["event_type"] == "llm_invocation_completed")

    assert result["success"] is False
    assert result["request_count"] == 1
    assert result["summary"]["status"] == "failed"
    assert result["summary"]["outcome"]["classification"] == "planning_only_failed"
    assert result["summary"]["activity"]["planning_calls"] == 1
    assert result["summary"]["resource_usage"]["llm_calls"] == 1
    assert result["provider_diagnostics"]["http_code"] == 400
    assert event["payload"]["success"] is False
    assert event["payload"]["provider_diagnostics"]["api_status"] == "INVALID_ARGUMENT"


def test_legacy_planning_only_event_reconciles_status_calls_duration_and_usage(tmp_path):
    collector = TelemetryCollector(
        tmp_path, "legacy-planning-task", execution_id="legacy-planning-run",
        metadata={
            "diagnostic": "planning_only", "provider": "gemini",
            "model": "gemini-3.6-flash", "phase": "planning",
            "request_count": 1, "request_success": True,
        },
    )
    collector.emit("llm_invocation_completed", {
        "role": "planning", "phase": "planning", "success": True,
        "request_count": 1, "local_duration_ms": 3134.137,
        "token_measurement_source": "provider_reported",
        "usage": {
            "usage_available": True, "input_tokens": 317,
            "output_tokens": 266, "total_tokens": 583,
        },
    }, round_number=1, elapsed_ms=1.641)

    summary = build_execution_summary(tmp_path, "legacy-planning-run")

    assert summary["status"] == "completed"
    assert summary["outcome"]["classification"] == "planning_only_completed"
    assert summary["activity"]["planning_calls"] == 1
    assert summary["resource_usage"]["llm_calls"] == 1
    assert summary["resource_usage"]["provider_reported_input_tokens"] == 317
    assert summary["resource_usage"]["provider_reported_output_tokens"] == 266
    assert summary["resource_usage"]["provider_reported_total_tokens"] == 583
    assert summary["resource_usage"]["token_provenance"] == "provider_reported"
    assert summary["active_execution_duration_ms"] == 3134.137


def test_default_output_is_provider_scoped_under_artifact_root(tmp_path, monkeypatch):
    from agent.artifacts import artifact_path

    monkeypatch.setenv("ADA_ARTIFACTS_DIR", str(tmp_path / "local-artifacts"))
    result = diagnostic.run_planning_diagnostic(config=_config(), provider=FakeProvider())

    expected_parent = artifact_path("diagnostics", "gemini", "planning")
    assert Path(result["run_directory"]).parents[3] == expected_parent
    assert Path(result["manifest_path"]).is_file()
    assert Path(result["events_path"]).is_file()


def test_requires_model_provider_and_refuses_to_reuse_output_directory(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="requires ADA_AGENT_PROVIDER=gemini or ollama"):
        diagnostic.run_planning_diagnostic(
            config=AgentConfig(workspace=".", provider="deterministic"),
            provider=FakeProvider(), output_root=tmp_path / "wrong-provider",
        )

    output = tmp_path / "already-exists"
    output.mkdir()
    with pytest.raises(FileExistsError):
        diagnostic.run_planning_diagnostic(
            config=_config(), provider=FakeProvider(), output_root=output,
        )


def test_diagnostic_does_not_invoke_orchestrator_executor_or_benchmarks(tmp_path, monkeypatch):
    from agent.executor import Executor
    from agent.orchestrator import Orchestrator

    def forbidden(*args, **kwargs):
        raise AssertionError("execution path must not be invoked")

    monkeypatch.setattr(Orchestrator, "run", forbidden)
    monkeypatch.setattr(Executor, "execute_next", forbidden)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("agent.benchmarks"):
            raise AssertionError("diagnostic must not import benchmark execution")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    provider = FakeProvider()
    result = diagnostic.run_planning_diagnostic(
        config=_config(), provider=provider, output_root=tmp_path / "no-execution",
    )
    assert result["success"] is True
    assert provider.calls == 1
    assert provider.action_calls == 0
