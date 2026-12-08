"""Unit tests for configuration loading."""

import os
from unittest import mock

from agent.config import load_config


def test_load_config_defaults(tmp_path, monkeypatch):
    from agent.artifacts import artifact_path

    monkeypatch.delenv("ADA_AGENT_STATE_DIR", raising=False)
    config = load_config(tmp_path)
    assert config.workspace == str(tmp_path.resolve())
    assert config.state_dir == str(artifact_path("runtime", "state"))
    assert config.command_timeout_seconds == 30.0
    assert config.provider == "deterministic"
    assert config.max_token_estimate == 20_000
    assert config.context_mode == "baseline"


def test_context_mode_config_accepts_compact_and_rejects_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("ADA_CONTEXT_MODE", "compact")
    assert load_config(tmp_path).context_mode == "compact"
    monkeypatch.setenv("ADA_CONTEXT_MODE", "aggressive")
    import pytest
    with pytest.raises(ValueError, match="ADA_CONTEXT_MODE"):
        load_config(tmp_path)
    from agent.models import AgentConfig
    with pytest.raises(ValueError, match="context_mode"):
        AgentConfig(workspace=str(tmp_path), context_mode="other")


def test_load_config_env_overrides(tmp_path):
    env = {
        "ADA_AGENT_STATE_DIR": "custom-state",
        "ADA_AGENT_COMMAND_TIMEOUT": "45.5",
        "ADA_AGENT_PROVIDER": "custom_provider",
        "ADA_AGENT_MAX_TOKEN_ESTIMATE": "42000",
        "ADA_OLLAMA_THINK": "true",
        "ADA_OLLAMA_NUM_GPU": "12",
        "ADA_GEMINI_THINKING_LEVEL": "high",
    }
    with mock.patch.dict(os.environ, env):
        config = load_config(tmp_path)
        assert config.state_dir == "custom-state"
        assert config.command_timeout_seconds == 45.5
        assert config.provider == "custom_provider"
        assert config.max_token_estimate == 42_000
        assert config.ollama_think is True
        assert config.ollama_num_gpu == 12
        assert config.gemini_thinking_level == "high"


def test_load_config_provider_dependent_model_default(tmp_path):
    with mock.patch.dict(os.environ, {"ADA_AGENT_PROVIDER": "gemini"}, clear=False):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ADA_LLM_MODEL", None)
            config = load_config(tmp_path)
    assert config.llm_model == "gemini-3.6-flash"
    assert config.ollama_think is False


def test_load_config_rejects_ambiguous_ollama_thinking_value(tmp_path):
    with mock.patch.dict(os.environ, {"ADA_OLLAMA_THINK": "sometimes"}, clear=False):
        import pytest
        with pytest.raises(ValueError, match="must be a boolean"):
            load_config(tmp_path)


def test_orchestrator_selects_ollama_provider_from_config(tmp_path):
    from agent.models import AgentConfig
    from agent.orchestrator import Orchestrator

    provider = object()
    config = AgentConfig(
        workspace=str(tmp_path), provider="ollama", ollama_host="http://ollama.local:11434",
        llm_model="qwen3:8b",
    )
    with mock.patch("agent.llm.ollama.OllamaProvider", return_value=provider) as factory:
        orchestrator = Orchestrator(config)

    factory.assert_called_once_with(host="http://ollama.local:11434", model="qwen3:8b", think=False, num_gpu=999)
    assert orchestrator.provider is provider
    assert orchestrator.planner.provider is provider


def test_orchestrator_selects_gemini_provider_from_config(tmp_path):
    from agent.models import AgentConfig
    from agent.orchestrator import Orchestrator

    provider = object()
    config = AgentConfig(
        workspace=str(tmp_path), provider="gemini", llm_model="gemini-3.8-flash",
        gemini_thinking_level="high", gemini_timeout_seconds=45,
    )
    with mock.patch("agent.llm.gemini.GeminiProvider", return_value=provider) as factory:
        orchestrator = Orchestrator(config)
    factory.assert_called_once_with(
        model="gemini-3.8-flash", thinking_level="high", timeout=45,
    )
    assert orchestrator.provider is provider
    assert orchestrator.planner.provider is provider
