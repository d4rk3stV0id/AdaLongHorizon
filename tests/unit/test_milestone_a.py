import json
from unittest import mock

from agent.context import resolve_adaptive_context_tier
from agent.llm.ollama import OllamaProvider
from agent.benchmarks.analysis import _comparison_markdown, _stage_token_attribution
from agent.models import AgentConfig
from agent.orchestrator import Orchestrator
from agent.benchmarks.swebench import _filesystem_safe_model_name


def test_adaptive_tiers_follow_token_round_and_replan_thresholds():
    assert resolve_adaptive_context_tier(0, 100, 1, 0, False) == (0, "initial_context")
    assert resolve_adaptive_context_tier(50, 100, 1, 0, False)[0] == 1
    assert resolve_adaptive_context_tier(75, 100, 1, 0, False)[0] == 2
    assert resolve_adaptive_context_tier(0, 100, 3, 0, False)[0] == 1
    assert resolve_adaptive_context_tier(0, 100, 1, 1, False)[0] == 1
    assert resolve_adaptive_context_tier(0, 100, 1, 2, False)[0] == 2
    assert resolve_adaptive_context_tier(0, 100, 1, 0, True)[0] == 1


def test_ollama_optional_payload_values(monkeypatch):
    calls = []
    response = {"model": "qwen3:8b", "message": {"content": '{"ok": true}', "thinking": "reason"},
                "prompt_eval_count": 2, "eval_count": 3, "done": True}

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps(response).encode()

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode()))
        return FakeResponse()

    monkeypatch.setattr("agent.llm.ollama.urllib.request.urlopen", fake_urlopen)
    for thinking, expected in ((None, None), ("off", False), ("none", False), ("on", True),
                               ("low", "low"), ("medium", "medium"), ("high", "high")):
        provider = OllamaProvider(model="qwen3:8b", thinking=thinking,
                                  temperature=0.25, num_ctx=8192)
        provider.chat([{"role": "user", "content": "{}"}])
        payload = calls[-1]
        assert payload.get("think") == expected
        assert ("think" in payload) is (thinking is not None)
        assert payload["options"]["temperature"] == 0.25
        assert payload["options"]["num_ctx"] == 8192


def test_ollama_unset_knobs_preserve_default_payload_and_thinking_field():
    provider = OllamaProvider()
    with mock.patch.object(provider, "_check_thinking_capability") as capability:
        provider._parse_chat_response({"model": "qwen3:8b", "message": {"content": '{"ok": true}', "thinking": "separate"}})
    capability.assert_not_called()
    with mock.patch("agent.llm.ollama.urllib.request.urlopen") as urlopen:
        urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"model": "qwen3:8b", "message": {"content": '{"ok": true}'}}
        ).encode()
        provider.chat([])
    payload = json.loads(urlopen.call_args.args[0].data.decode())
    assert payload["options"] == {"temperature": 0.0, "num_gpu": 999}
    assert payload["think"] is False


def test_stage_tokens_infer_legacy_events_and_role_tagged_events(tmp_path):
    events = tmp_path / "agent-state" / "t" / "events.jsonl"
    events.parent.mkdir(parents=True)
    rows = [
        {"event_type": "llm_invocation_completed", "payload": {"role": "planning", "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}},
        {"event_type": "llm_invocation_completed", "payload": {"role": "action", "input_tokens": 20, "output_tokens": 5, "total_tokens": 25}},
        {"event_type": "llm_invocation_completed", "payload": {"role": "planner", "stage": "replanning", "input_tokens": 3, "output_tokens": 1, "total_tokens": 4}},
    ]
    events.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = _stage_token_attribution(tmp_path)
    assert result["stages"]["planning"]["total_tokens"] == 12
    assert result["stages"]["execution"]["total_tokens"] == 25
    assert result["stages"]["replanning"]["total_tokens"] == 4
    assert result["roles"]["planner"]["total_tokens"] == 16
    assert result["roles"]["executor"]["total_tokens"] == 25


def test_role_overrides_route_to_distinct_clients_and_safe_model_identifier(tmp_path):
    class FakeProvider:
        model = "base"
        think = False

    config = AgentConfig(workspace=str(tmp_path), provider="ollama", llm_model="base",
                         planner_llm_model="qwen3:8b", executor_llm_model="llama/3b")
    orchestrator = Orchestrator(config, provider=FakeProvider())
    assert orchestrator.planner.provider is not orchestrator.provider
    assert orchestrator.planner.provider.model == "qwen3:8b"
    assert orchestrator.provider.model == "base"
    name = _filesystem_safe_model_name("plan__qwen3:8b__exec__llama/3b*")
    assert all(char not in name for char in ":/\\*?<>|")


def test_comparison_stage_table_is_ascii_only():
    treatment = {"treatment": "x", "n_total": 0, "n_graded": 0, "n_resolved": 0,
                 "resolution_rate": None, "mean_provider_total_tokens": None,
                 "mean_runtime_ms": None, "total_regressions": 0,
                 "stage_tokens": {"stages": {"planning": {"calls": 1, "total_tokens": 3,
                 "mean_tokens": 3.0, "input_tokens": 2, "output_tokens": 1}}}}
    comparison = {"baseline": treatment, "optimized": treatment,
                  "paired": {"n_matched": 0, "both_resolved": 0, "baseline_only": 0,
                             "optimized_only": 0, "neither_resolved": 0,
                             "resolution_rate_delta": None, "mean_token_reduction_percent": None,
                             "token_reduction_percent_95_ci": None}, "warnings": []}
    assert _comparison_markdown(comparison).isascii()
