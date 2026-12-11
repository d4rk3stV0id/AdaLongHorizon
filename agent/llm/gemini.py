"""Google Gemini Developer API provider using the optional google-genai SDK."""

from __future__ import annotations

import json
import os
import re
import socket
from time import perf_counter, sleep as time_sleep
from typing import Any, Callable

from ..errors import LLMConnectionError, LLMResponseError
from ..models import BudgetLedger, IssueSpec, PlanStep, RepositorySnapshot, TaskState
from .base import LLMResponse


def _resolve_api_version(model: str, explicit_api_version: str | None = None) -> str:
    """Choose the stable API by default, opting preview models into v1beta."""
    configured = explicit_api_version
    if configured is None:
        configured = os.getenv("GEMINI_API_VERSION")
        if configured is not None and not configured.strip():
            configured = None
    if configured is not None:
        version = configured.strip()
        if version not in {"v1", "v1beta"}:
            raise ValueError("Gemini api_version must be 'v1' or 'v1beta'")
        return version
    return "v1beta" if "preview" in model.strip().lower() else "v1"


class GeminiProvider:
    """Normalize Gemini structured JSON responses to AdaLongHorizon's LLMResponse."""

    RETRYABLE_HTTP_STATUS_CODES = {429, 503, 504}

    def __init__(
        self,
        model: str = "gemini-3.6-flash",
        *,
        api_key: str | None = None,
        thinking_level: str = "medium",
        temperature: float | None = None,
        api_version: str | None = None,
        timeout: float = 120.0,
        client: Any | None = None,
        max_retries: int = 5,
        sleep: Callable[[float], None] | None = None,
        retry_base_delay: float = 3.0,
        retry_max_delay: float = 30.0,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Gemini model must be a non-empty string")
        if thinking_level not in {"low", "medium", "high"}:
            raise ValueError("Gemini thinking level must be low, medium, or high")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("Gemini timeout must be a positive number of seconds")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("Gemini max_retries must be a non-negative integer")
        if (not isinstance(retry_base_delay, (int, float)) or isinstance(retry_base_delay, bool)
                or retry_base_delay <= 0):
            raise ValueError("Gemini retry_base_delay must be positive")
        if (not isinstance(retry_max_delay, (int, float)) or isinstance(retry_max_delay, bool)
                or retry_max_delay <= 0):
            raise ValueError("Gemini retry_max_delay must be positive")
        self.model = model.strip()
        self.api_version = _resolve_api_version(self.model, api_version)
        self.thinking_level = thinking_level
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.sleep = sleep or time_sleep
        self.retry_base_delay = float(retry_base_delay)
        self.retry_max_delay = float(retry_max_delay)
        self.client = client if client is not None else self._make_client(api_key, timeout, self.api_version)

    @staticmethod
    def _make_client(api_key: str | None, timeout: float, api_version: str = "v1") -> Any:
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise LLMConnectionError("GEMINI_API_KEY is required when ADA_AGENT_PROVIDER=gemini")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMConnectionError(
                "Gemini support requires the optional dependency; install ada-long-horizon[gemini]"
            ) from exc
        # One attempt prevents SDK retries from multiplying calls or consuming
        # free-tier quota invisibly. Orchestration owns any later retry decision.
        http_options = types.HttpOptions(
            api_version=api_version,
            timeout=round(timeout * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        return genai.Client(api_key=key, http_options=http_options)

    @staticmethod
    def _field(value: Any, *names: str) -> Any:
        for name in names:
            if isinstance(value, dict) and name in value:
                return value[name]
            found = getattr(value, name, None)
            if found is not None:
                return found
        return None

    @classmethod
    def _gemini_response_schema(cls, value: Any) -> Any:
        """Remove JSON Schema keywords the Gemini API Schema type rejects.

        Plan structure is still checked locally by Planner after decoding.
        In particular, Gemini's response_schema does not accept
        ``additionalProperties`` (including its snake_case wire form).
        """
        if isinstance(value, dict):
            return {
                key: cls._gemini_response_schema(item)
                for key, item in value.items()
                if key != "additionalProperties"
            }
        if isinstance(value, list):
            return [cls._gemini_response_schema(item) for item in value]
        return value

    def chat(
        self,
        messages: list[dict[str, str]],
        format: str | dict[str, Any] = "json",
        options: dict[str, Any] | None = None,
    ) -> LLMResponse:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            text = message.get("content")
            if not isinstance(text, str):
                raise LLMResponseError("Gemini message content must be text")
            if role == "system":
                system_parts.append(text)
            elif role in {"user", "assistant", "model"}:
                contents.append({
                    "role": "model" if role in {"assistant", "model"} else "user",
                    "parts": [{"text": text}],
                })
            else:
                raise LLMResponseError(f"Unsupported Gemini message role: {role}")

        config: dict[str, Any] = {
            "response_mime_type": "application/json",
            "thinking_config": {"thinking_level": self.thinking_level},
        }
        # Gemini 3.6+ rejects/does not support custom sampling controls; leave
        # its model defaults intact. Retain historical deterministic settings
        # for earlier model generations.
        if self.temperature is not None:
            config["temperature"] = self.temperature
        elif not self._uses_gemini_3_sampling_defaults():
            config["temperature"] = 0.0
        if system_parts:
            config["system_instruction"] = "\n\n".join(system_parts)
        if isinstance(format, dict):
            config["response_schema"] = self._gemini_response_schema(format)
        if (self.temperature is None and options and isinstance(options.get("temperature"), (int, float))
                and not self._uses_gemini_3_sampling_defaults()):
            config["temperature"] = options["temperature"]

        started = perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=contents, config=config,
                )
                break
            except Exception as exc:
                code = getattr(exc, "code", None)
                diagnostics = self._safe_error_diagnostics(exc, messages)
                if isinstance(code, int) and not isinstance(code, bool) and code in self.RETRYABLE_HTTP_STATUS_CODES:
                    label = "rate limited" if code == 429 else "transient API error"
                    if attempt < self.max_retries:
                        delay = min(self.retry_base_delay * (2 ** attempt), self.retry_max_delay)
                        self.sleep(delay)
                        continue
                    raise self._provider_error(
                        LLMConnectionError, f"Gemini API {label} (HTTP {code}) after {attempt + 1} attempts",
                        diagnostics,
                    ) from exc
                if isinstance(code, int) and not isinstance(code, bool) and (code == 408 or code >= 500):
                    raise self._provider_error(
                        LLMConnectionError, f"Gemini API request failed (HTTP {code})", diagnostics,
                    ) from exc
                if isinstance(exc, (TimeoutError, socket.timeout, ConnectionError)):
                    raise self._provider_error(
                        LLMConnectionError, "Gemini API request timed out or could not connect", diagnostics,
                    ) from exc
                if isinstance(code, int) and not isinstance(code, bool):
                    raise self._provider_error(
                        LLMResponseError, f"Gemini API rejected the request (HTTP {code})", diagnostics,
                    ) from exc
                # Avoid exposing SDK exception text, which may include request details.
                raise self._provider_error(
                    LLMConnectionError, f"Gemini API request failed ({type(exc).__name__})", diagnostics,
                ) from exc

        try:
            text = self._field(response, "text")
        except Exception as exc:
            raise LLMResponseError("Gemini returned an unreadable response") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMResponseError("Gemini returned no structured text response")
        try:
            content = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMResponseError("Gemini returned malformed JSON") from exc
        if not isinstance(content, dict):
            raise LLMResponseError("Gemini JSON response must be an object")

        usage = self._field(response, "usage_metadata", "usageMetadata")
        prompt_tokens = self._field(usage, "prompt_token_count", "promptTokenCount")
        candidate_tokens = self._field(usage, "candidates_token_count", "candidatesTokenCount")
        thoughts_tokens = self._field(usage, "thoughts_token_count", "thoughtsTokenCount") or 0
        total_tokens = self._field(usage, "total_token_count", "totalTokenCount")
        valid_usage = all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in (prompt_tokens, candidate_tokens, thoughts_tokens)
        )
        if valid_usage:
            output_tokens = candidate_tokens + thoughts_tokens
            total_tokens = (
                total_tokens
                if isinstance(total_tokens, int) and not isinstance(total_tokens, bool) and total_tokens >= 0
                else prompt_tokens + output_tokens
            )
        else:
            prompt_tokens = output_tokens = total_tokens = 0

        actual_model = self._field(response, "model_version", "modelVersion")
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            duration_ms=round((perf_counter() - started) * 1000, 3),
            duration_source="locally_measured",
            model=actual_model if isinstance(actual_model, str) else self.model,
            provider="gemini",
            usage_available=valid_usage,
            effective_thinking=True,
            reasoning_config=self.thinking_level,
        )

    def _uses_gemini_3_sampling_defaults(self) -> bool:
        match = re.match(r"^gemini-(\d+)(?:\.(\d+))?", self.model.lower())
        if not match:
            return False
        major, minor = int(match.group(1)), int(match.group(2) or 0)
        return major >= 4 or (major == 3 and minor >= 6)

    @classmethod
    def _safe_error_diagnostics(cls, exc: Exception, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Keep actionable SDK error metadata while excluding request payloads/secrets."""
        code = getattr(exc, "code", None)
        status = getattr(exc, "status", None)
        if not isinstance(status, (str, int, float, bool, type(None))):
            status = None
        prompt_text = [item.get("content", "") for item in messages if isinstance(item.get("content"), str)]

        def scrub(value: Any) -> str | None:
            if not isinstance(value, str):
                return None
            safe = value[:1000]
            for secret in (os.getenv("GEMINI_API_KEY", ""), *prompt_text):
                if secret:
                    safe = safe.replace(secret, "[REDACTED]")
            safe = re.sub(r"(?i)(AIza[0-9A-Za-z_-]{20,})", "[REDACTED]", safe)
            safe = re.sub(r"(?i)(bearer\s+)[^\s,;]+", r"\1[REDACTED]", safe)
            return safe

        result: dict[str, Any] = {"exception_type": type(exc).__name__}
        if isinstance(code, int) and not isinstance(code, bool):
            result["http_code"] = code
        if status is not None:
            result["api_status"] = status
        message = scrub(getattr(exc, "message", None)) or scrub(str(exc))
        if message:
            result["api_message"] = message
        details = getattr(exc, "details", None)
        if isinstance(details, list):
            violations = []
            for detail in details:
                if not isinstance(detail, dict):
                    continue
                for violation in detail.get("fieldViolations", detail.get("field_violations", [])):
                    if isinstance(violation, dict):
                        item = {
                            key: scrub(violation.get(key))
                            for key in ("field", "description")
                            if scrub(violation.get(key))
                        }
                        if item:
                            violations.append(item)
            if violations:
                result["field_violations"] = violations[:10]
        return result

    @staticmethod
    def _provider_error(error_type: type[Exception], message: str, diagnostics: dict[str, Any]) -> Exception:
        error = error_type(message)
        error.provider_diagnostics = diagnostics
        return error

    def propose_action(
        self, issue: IssueSpec, step: PlanStep, snapshot: RepositorySnapshot, state: TaskState,
    ) -> LLMResponse:
        from .ollama import OllamaProvider, action_response_schema

        return self.chat(
            OllamaProvider.build_action_messages(issue, step, snapshot, state),
            format=action_response_schema(
                getattr(step, "action_type", None),
                getattr(step, "expected_files", None),
            ),
        )

    def propose_plan(
        self,
        issue: IssueSpec,
        snapshot: RepositorySnapshot,
        state: TaskState,
        budget: BudgetLedger,
        response_schema: dict[str, Any],
    ) -> LLMResponse:
        from .ollama import OllamaProvider

        return self.chat(
            OllamaProvider.build_plan_messages(issue, snapshot, state, budget),
            format=response_schema,
            options={"temperature": 0.0, "num_predict": 1536},
        )
