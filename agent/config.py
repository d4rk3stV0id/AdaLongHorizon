"""Configuration loading from explicit values and environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from .artifacts import default_state_dir
from .models import AgentConfig


def load_config(workspace: str | Path = ".") -> AgentConfig:
    provider = os.getenv("ADA_AGENT_PROVIDER", "deterministic")
    default_model = "gemini-3.6-flash" if provider == "gemini" else "qwen3:8b"
    think_value = os.getenv("ADA_OLLAMA_THINK", "false").strip().lower()
    if think_value not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
        raise ValueError("ADA_OLLAMA_THINK must be a boolean value")
    context_mode = os.getenv("ADA_CONTEXT_MODE", "baseline").strip().lower()
    if context_mode not in {"baseline", "compact", "adaptive"}:
        raise ValueError("ADA_CONTEXT_MODE must be 'baseline', 'compact', or 'adaptive'")
    return AgentConfig(workspace=str(Path(workspace).resolve()),
                       state_dir=os.getenv("ADA_AGENT_STATE_DIR") or default_state_dir(),
                       command_timeout_seconds=float(os.getenv("ADA_AGENT_COMMAND_TIMEOUT", "30")),
                       provider=provider,
                       ollama_host=os.getenv("ADA_OLLAMA_HOST", "http://localhost:11434"),
                       ollama_num_gpu=int(os.getenv("ADA_OLLAMA_NUM_GPU", "999")),
                       llm_model=os.getenv("ADA_LLM_MODEL", default_model),
                       ollama_think=think_value in {"true", "1", "yes", "on"},
                       gemini_thinking_level=os.getenv("ADA_GEMINI_THINKING_LEVEL", "medium").strip().lower(),
                       gemini_timeout_seconds=float(os.getenv("ADA_GEMINI_TIMEOUT", "120")),
                       max_rounds=int(os.getenv("ADA_AGENT_MAX_ROUNDS", "12")),
                       max_replans=int(os.getenv("ADA_AGENT_MAX_REPLANS", "2")),
                       max_safe_retries=int(os.getenv("ADA_AGENT_MAX_SAFE_RETRIES", "1")),
                       no_progress_threshold=int(os.getenv("ADA_AGENT_NO_PROGRESS_THRESHOLD", "2")),
                       max_token_estimate=int(os.getenv("ADA_AGENT_MAX_TOKEN_ESTIMATE", "20000")),
                       context_mode=context_mode)
