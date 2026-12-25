"""TOML/JSON configuration loading, writing, presets, and provenance resolution."""

from __future__ import annotations

import json
import math
import os
import tomllib
from dataclasses import fields
from pathlib import Path
from typing import Any

from ..artifacts import artifact_root
from ..config import load_config
from ..models import AgentConfig


class ConfigError(ValueError):
    """Raised when configuration discovery, parsing, or validation fails."""


DEFAULT_PRESET = "compact-ll"

PRESETS: dict[str, dict[str, Any]] = {
    "compact-ll": {
        "provider": "gemini",
        "llm_model": "gemini-3.5-flash-lite",
        "context_mode": "compact",
        "planner_thinking": "low",
        "executor_thinking": "low",
        "max_token_estimate": 60000,
        "max_rounds": 6,
        "max_replans": 2,
    },
    "adaptive-ll": {
        "provider": "gemini",
        "llm_model": "gemini-3.5-flash-lite",
        "context_mode": "adaptive",
        "planner_thinking": "low",
        "executor_thinking": "low",
        "max_token_estimate": 60000,
        "max_rounds": 6,
        "max_replans": 2,
    },
    "compact-lh": {
        "provider": "gemini",
        "llm_model": "gemini-3.5-flash-lite",
        "context_mode": "compact",
        "planner_thinking": "low",
        "executor_thinking": "high",
        "max_token_estimate": 60000,
        "max_rounds": 6,
        "max_replans": 2,
    },
    "local-ollama": {
        "provider": "ollama",
        "llm_model": "qwen3:8b",
        "context_mode": "compact",
        "ollama_think": False,
        "ollama_num_ctx": 16384,
        "temperature": 0.0,
        "max_token_estimate": 60000,
        "max_rounds": 6,
        "max_replans": 2,
    },
    "deterministic": {
        "provider": "deterministic",
        "context_mode": "compact",
        "max_rounds": 6,
        "max_replans": 2,
    },
}

USER_CONFIG_FIELDS: tuple[str, ...] = (
    "provider",
    "llm_model",
    "context_mode",
    "planner_llm_model",
    "executor_llm_model",
    "planner_thinking",
    "executor_thinking",
    "gemini_thinking_level",
    "ollama_think",
    "ollama_host",
    "ollama_num_gpu",
    "ollama_num_ctx",
    "temperature",
    "planner_temperature",
    "executor_temperature",
    "max_token_estimate",
    "max_rounds",
    "max_replans",
    "max_safe_retries",
    "no_progress_threshold",
    "command_timeout_seconds",
    "gemini_timeout_seconds",
    "state_dir",
)

_USER_CONFIG_SET = frozenset(USER_CONFIG_FIELDS)
_ALLOWED_SECTIONS = frozenset({"agent", "provider", "roles", "budgets", "runtime"})
_VALID_PROVIDERS = frozenset({"deterministic", "ollama", "gemini"})
_VALID_CONTEXT_MODES = frozenset({"baseline", "compact", "adaptive"})
_VALID_GEMINI_THINKING = frozenset({"low", "medium", "high"})
_BOOL_STRINGS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_OLLAMA_ROLE_THINKING = _BOOL_STRINGS | frozenset({"none", "low", "medium", "high"})

_ENV_TO_FIELD: dict[str, str] = {
    "ADA_AGENT_PROVIDER": "provider",
    "ADA_LLM_MODEL": "llm_model",
    "ADA_CONTEXT_MODE": "context_mode",
    "ADA_OLLAMA_THINK": "ollama_think",
    "ADA_OLLAMA_HOST": "ollama_host",
    "ADA_OLLAMA_NUM_GPU": "ollama_num_gpu",
    "ADA_GEMINI_THINKING_LEVEL": "gemini_thinking_level",
    "ADA_GEMINI_TIMEOUT": "gemini_timeout_seconds",
    "ADA_AGENT_COMMAND_TIMEOUT": "command_timeout_seconds",
    "ADA_AGENT_MAX_ROUNDS": "max_rounds",
    "ADA_AGENT_MAX_REPLANS": "max_replans",
    "ADA_AGENT_MAX_SAFE_RETRIES": "max_safe_retries",
    "ADA_AGENT_NO_PROGRESS_THRESHOLD": "no_progress_threshold",
    "ADA_AGENT_MAX_TOKEN_ESTIMATE": "max_token_estimate",
}

_TOML_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Provider & Model",
        (
            "provider",
            "llm_model",
            "gemini_thinking_level",
            "gemini_timeout_seconds",
            "ollama_host",
            "ollama_think",
            "ollama_num_gpu",
            "ollama_num_ctx",
        ),
    ),
    (
        "Context & Role Routing",
        (
            "context_mode",
            "planner_llm_model",
            "executor_llm_model",
            "planner_thinking",
            "executor_thinking",
            "temperature",
            "planner_temperature",
            "executor_temperature",
        ),
    ),
    (
        "Budgets & Timeouts",
        (
            "max_token_estimate",
            "max_rounds",
            "max_replans",
            "max_safe_retries",
            "no_progress_threshold",
            "command_timeout_seconds",
            "state_dir",
        ),
    ),
)


def _flatten_config_mapping(raw: dict[str, Any], source: Path) -> dict[str, Any]:
    """Flatten top-level keys and recognized section tables, rejecting unknowns."""
    flat: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            if key not in _ALLOWED_SECTIONS:
                raise ConfigError(f"Unknown config section '[{key}]' in {source}")
            for sub_key, sub_val in value.items():
                if sub_key not in _USER_CONFIG_SET:
                    raise ConfigError(f"Unknown config field '{sub_key}' in section '[{key}]' of {source}")
                if sub_key in flat:
                    raise ConfigError(f"Duplicate config field '{sub_key}' in {source}")
                flat[sub_key] = sub_val
        else:
            if key not in _USER_CONFIG_SET:
                raise ConfigError(f"Unknown config field '{key}' in {source}")
            if key in flat:
                raise ConfigError(f"Duplicate config field '{key}' in {source}")
            flat[key] = value
    return flat


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a TOML (or .json fallback) configuration file into a flat field dict."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise ConfigError(f"Config file not found: {target}")
    try:
        text = target.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Could not read config file {target}: {exc}") from exc

    if target.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON in config file {target}: {exc}") from exc
    else:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Invalid TOML in config file {target}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Config file {target} must decode to a table/object")
    return _flatten_config_mapping(data, target)


def _toml_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"Non-finite float cannot be serialized to TOML: {value}")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise ConfigError(f"Unsupported TOML value type: {type(value).__name__}")


def serialize_config_toml(values: dict[str, Any], *, comment_header: str | None = None) -> str:
    """Serialize user-facing config values into clean UTF-8 TOML text."""
    for key in values:
        if key not in _USER_CONFIG_SET and key != "workspace":
            raise ConfigError(f"Unknown config field '{key}'")

    lines: list[str] = []
    if comment_header:
        for line in comment_header.splitlines():
            lines.append(f"# {line}" if line else "#")
    else:
        lines.append("# AdaLongHorizon configuration (generated by ada-cli)")

    for group_title, keys in _TOML_GROUPS:
        group_entries = [
            (key, values[key])
            for key in keys
            if key in values and values[key] is not None
        ]
        if not group_entries:
            continue
        lines.append("")
        lines.append(f"# {group_title}")
        for key, val in group_entries:
            lines.append(f"{key} = {_toml_literal(val)}")

    return "\n".join(lines) + "\n"


def write_config_toml(
    path: str | Path,
    values: dict[str, Any],
    *,
    comment_header: str | None = None,
) -> Path:
    """Validate and write configuration values to a UTF-8 TOML file without BOM."""
    target = Path(path).expanduser()
    clean_values = {k: v for k, v in values.items() if k in _USER_CONFIG_SET and v is not None}
    validate_agent_config_dict({"workspace": ".", **clean_values})
    content = serialize_config_toml(clean_values, comment_header=comment_header)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _BOOL_STRINGS:
            return norm in _TRUE_STRINGS
    raise ConfigError(f"Field '{field_name}' must be a boolean value")


def _parse_int(value: Any, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Field '{field_name}' must be an integer (got {value!r})")
    if value < minimum:
        raise ConfigError(f"Field '{field_name}' must be >= {minimum} (got {value})")
    return value


def _parse_float(
    value: Any,
    field_name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Field '{field_name}' must be a number (got {value!r})")
    num = float(value)
    if not math.isfinite(num):
        raise ConfigError(f"Field '{field_name}' must be a finite number")
    if minimum is not None:
        if (exclusive_min and num <= minimum) or (not exclusive_min and num < minimum):
            op = ">" if exclusive_min else ">="
            raise ConfigError(f"Field '{field_name}' must be {op} {minimum} (got {num})")
    if maximum is not None and num > maximum:
        raise ConfigError(f"Field '{field_name}' must be <= {maximum} (got {num})")
    return num


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Field '{field_name}' must be a non-empty string")
    return value.strip()


def _normalize_role_thinking(value: Any, field_name: str, provider: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        if provider == "ollama":
            return "true" if value else "false"
        raise ConfigError(f"Field '{field_name}' cannot be a boolean for provider '{provider}'")
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Field '{field_name}' must be a non-empty string or null")
    norm = value.strip().lower()
    if provider == "gemini" and norm not in _VALID_GEMINI_THINKING:
        raise ConfigError(
            f"Field '{field_name}' for gemini must be one of: low, medium, high (got {value!r})"
        )
    if provider == "ollama" and norm not in _OLLAMA_ROLE_THINKING:
        raise ConfigError(
            f"Field '{field_name}' for ollama must be boolean or low/medium/high (got {value!r})"
        )
    return norm


def validate_agent_config_dict(values: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a full AgentConfig field dictionary."""
    allowed = {f.name for f in fields(AgentConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ConfigError(f"Unknown config field(s): {', '.join(sorted(unknown))}")

    defaults = AgentConfig(workspace=str(values.get("workspace", ".")))
    normalized: dict[str, Any] = {f.name: getattr(defaults, f.name) for f in fields(AgentConfig)}
    normalized.update(values)

    normalized["workspace"] = _require_nonempty_str(normalized["workspace"], "workspace")
    provider = _require_nonempty_str(normalized["provider"], "provider").lower()
    if provider not in _VALID_PROVIDERS:
        raise ConfigError(
            f"Field 'provider' must be one of {sorted(_VALID_PROVIDERS)} (got {provider!r})"
        )
    normalized["provider"] = provider

    context_mode = _require_nonempty_str(normalized["context_mode"], "context_mode").lower()
    if context_mode not in _VALID_CONTEXT_MODES:
        raise ConfigError(
            f"Field 'context_mode' must be one of {sorted(_VALID_CONTEXT_MODES)} (got {context_mode!r})"
        )
    normalized["context_mode"] = context_mode

    normalized["llm_model"] = _require_nonempty_str(normalized["llm_model"], "llm_model")
    normalized["ollama_host"] = _require_nonempty_str(normalized["ollama_host"], "ollama_host")
    normalized["state_dir"] = _require_nonempty_str(normalized["state_dir"], "state_dir")

    for model_field in ("planner_llm_model", "executor_llm_model"):
        if normalized[model_field] is not None:
            normalized[model_field] = _require_nonempty_str(normalized[model_field], model_field)

    normalized["ollama_think"] = _parse_bool(normalized["ollama_think"], "ollama_think")
    gemini_level = _require_nonempty_str(normalized["gemini_thinking_level"], "gemini_thinking_level").lower()
    if gemini_level not in _VALID_GEMINI_THINKING:
        raise ConfigError(
            f"Field 'gemini_thinking_level' must be one of: low, medium, high (got {gemini_level!r})"
        )
    normalized["gemini_thinking_level"] = gemini_level

    for role_field in ("planner_thinking", "executor_thinking"):
        normalized[role_field] = _normalize_role_thinking(normalized[role_field], role_field, provider)

    normalized["max_file_bytes"] = _parse_int(normalized["max_file_bytes"], "max_file_bytes", minimum=1)
    normalized["max_snapshot_files"] = _parse_int(normalized["max_snapshot_files"], "max_snapshot_files", minimum=1)
    normalized["ollama_num_gpu"] = _parse_int(normalized["ollama_num_gpu"], "ollama_num_gpu", minimum=0)
    if normalized["ollama_num_ctx"] is not None:
        normalized["ollama_num_ctx"] = _parse_int(normalized["ollama_num_ctx"], "ollama_num_ctx", minimum=1)

    normalized["max_rounds"] = _parse_int(normalized["max_rounds"], "max_rounds", minimum=1)
    normalized["max_replans"] = _parse_int(normalized["max_replans"], "max_replans", minimum=0)
    normalized["max_safe_retries"] = _parse_int(normalized["max_safe_retries"], "max_safe_retries", minimum=0)
    normalized["no_progress_threshold"] = _parse_int(
        normalized["no_progress_threshold"], "no_progress_threshold", minimum=1
    )
    normalized["max_token_estimate"] = _parse_int(
        normalized["max_token_estimate"], "max_token_estimate", minimum=1
    )

    normalized["command_timeout_seconds"] = _parse_float(
        normalized["command_timeout_seconds"], "command_timeout_seconds", minimum=0.0, exclusive_min=True
    )
    normalized["gemini_timeout_seconds"] = _parse_float(
        normalized["gemini_timeout_seconds"], "gemini_timeout_seconds", minimum=0.0, exclusive_min=True
    )
    for temp_field in ("temperature", "planner_temperature", "executor_temperature"):
        if normalized[temp_field] is not None:
            normalized[temp_field] = _parse_float(
                normalized[temp_field], temp_field, minimum=0.0, maximum=2.0
            )

    return normalized


def resolve_agent_config(
    workspace: str | Path = ".",
    config_path: str | Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
    *,
    preset: str | None = None,
) -> tuple[AgentConfig, dict[str, str]]:
    """Resolve AgentConfig using CLI > env > file > defaults and return provenance."""
    resolved_workspace = str(Path(workspace).resolve())
    base_defaults = AgentConfig(workspace=resolved_workspace)

    values: dict[str, Any] = {"workspace": resolved_workspace}
    provenance: dict[str, str] = {"workspace": "default"}
    for name in USER_CONFIG_FIELDS:
        values[name] = getattr(base_defaults, name)
        provenance[name] = "default"

    # 1. File layer (explicit --config or <workspace>/ada.toml if present)
    file_data: dict[str, Any] = {}
    if config_path is not None:
        file_data = load_config_file(config_path)
    else:
        default_toml = Path(resolved_workspace) / "ada.toml"
        if default_toml.is_file():
            file_data = load_config_file(default_toml)

    for key, val in file_data.items():
        if val is not None:
            values[key] = val
            provenance[key] = "file"

    # 2. Environment layer (reuses load_config() parsing semantics)
    try:
        env_cfg = load_config(resolved_workspace)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    for env_name, field_name in _ENV_TO_FIELD.items():
        if env_name in os.environ:
            values[field_name] = getattr(env_cfg, field_name)
            provenance[field_name] = "env"
    if os.environ.get("ADA_AGENT_STATE_DIR"):
        values["state_dir"] = env_cfg.state_dir
        provenance["state_dir"] = "env"

    # 3. CLI / preset layer
    if preset is not None:
        if preset not in PRESETS:
            raise ConfigError(
                f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}"
            )
        for key, val in PRESETS[preset].items():
            values[key] = val
            provenance[key] = "cli"

    if cli_overrides:
        for key, val in cli_overrides.items():
            if key not in _USER_CONFIG_SET:
                raise ConfigError(f"Unknown config override '{key}'")
            if val is not None:
                values[key] = val
                provenance[key] = "cli"

    # Match load_config() provider-dependent default model when llm_model wasn't overridden
    if provenance["llm_model"] == "default" and str(values.get("provider", "")).strip().lower() == "gemini":
        values["llm_model"] = "gemini-3.6-flash"

    normalized = validate_agent_config_dict(values)
    return AgentConfig(**normalized), provenance


def environment_readiness(config: AgentConfig) -> dict[str, Any]:
    """Return safe, redacted environment readiness metadata (never prints secret values)."""
    api_key_set = bool(os.getenv("GEMINI_API_KEY", "").strip())
    env_artifacts = os.getenv("ADA_ARTIFACTS_DIR")
    return {
        "gemini_api_key": "set" if api_key_set else "unset",
        "ada_artifacts_dir": env_artifacts if env_artifacts else str(artifact_root()),
        "ada_artifacts_dir_source": "env" if env_artifacts else "default",
        "provider": config.provider,
    }
