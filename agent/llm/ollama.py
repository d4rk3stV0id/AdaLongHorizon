"""Ollama provider for local LLM inference via HTTP API."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any

from ..errors import LLMConnectionError, LLMResponseError
from ..models import BudgetLedger, IssueSpec, PlanStep, RepositorySnapshot, TaskState
from .base import LLMResponse


class OllamaProvider:
    """Connects to a locally running Ollama instance (default: http://localhost:11434).

    Produces structured JSON responses and extracts real token usage metadata.
    Does NOT enforce action/plan domain validity—that is left to the validation layer.
    """

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "qwen3:8b",
        timeout: float = 120.0,
        think: bool = False,
        num_gpu: int = 999,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.think = think
        self.num_gpu = num_gpu
        self._thinking_supported: bool | None = None
        self._thinking_capability_checked = False

    def _check_thinking_capability(self) -> bool | None:
        """Read Ollama's per-model thinking metadata when available."""
        if self._thinking_capability_checked:
            return self._thinking_supported
        self._thinking_capability_checked = True
        req = urllib.request.Request(
            f"{self.host}/api/show",
            data=json.dumps({"model": self.model}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            thinking = data.get("thinking") if isinstance(data, dict) else None
            values = thinking.get("values") if isinstance(thinking, dict) else None
            if isinstance(values, list):
                self._thinking_supported = any(
                    value is True or isinstance(value, str) and bool(value.strip())
                    for value in values
                )
        except Exception:
            # Older Ollama versions may not expose thinking metadata. In that
            # case, try the documented chat option and use its bounded fallback.
            self._thinking_supported = None
        return self._thinking_supported

    def chat(
        self,
        messages: list[dict[str, str]],
        format: str | dict[str, Any] = "json",
        options: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat request to Ollama and parse structured JSON output and telemetry."""
        thinking_supported = self._check_thinking_capability() if self.think else False
        effective_thinking = self.think and thinking_supported is not False
        url = f"{self.host}/api/chat"
        request_options = {"temperature": 0.0, "num_gpu": self.num_gpu}
        if options:
            request_options.update(options)
        payload = {
            "model": self.model,
            "messages": messages,
            "format": format,
            "stream": False,
            "think": effective_thinking,
            "options": request_options,
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_bytes = resp.read()
                try:
                    raw_response = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise LLMResponseError(f"Ollama returned malformed JSON: {exc}") from exc
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            # Older servers or model templates may reject the optional thinking
            # control. Retry exactly once without it only for an explicit
            # unsupported-thinking error; unrelated HTTP errors keep their usual path.
            lowered = body.lower()
            if effective_thinking and exc.code == 400 and "think" in lowered and any(
                phrase in lowered for phrase in ("unsupported", "not support", "unknown field", "invalid")
            ):
                payload["think"] = False
                fallback = urllib.request.Request(
                    url, data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(fallback, timeout=self.timeout) as resp:
                        raw_bytes = resp.read()
                        raw_response = json.loads(raw_bytes.decode("utf-8"))
                except urllib.error.HTTPError as retry_exc:
                    retry_body = retry_exc.read().decode("utf-8", errors="replace")
                    raise LLMResponseError(f"Ollama HTTP {retry_exc.code}: {retry_body}") from retry_exc
                except (urllib.error.URLError, socket.timeout, TimeoutError) as retry_exc:
                    raise LLMConnectionError(f"Failed to connect to Ollama at {self.host}: {retry_exc}") from retry_exc
                parsed = self._parse_chat_response(raw_response)
                parsed.effective_thinking = False
                parsed.reasoning_config = "unsupported_fallback_disabled"
                return parsed
            raise LLMResponseError(f"Ollama HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise LLMConnectionError(
                f"Failed to connect to Ollama at {self.host}: {exc}"
            ) from exc

        parsed = self._parse_chat_response(raw_response)
        parsed.effective_thinking = (
            effective_thinking if not self.think or thinking_supported is not None else None
        )
        if self.think and thinking_supported is False:
            parsed.reasoning_config = "unsupported_disabled"
        elif self.think and thinking_supported is None:
            parsed.reasoning_config = "enabled_capability_unknown"
        return parsed

    def _parse_chat_response(self, raw: dict[str, Any]) -> LLMResponse:
        """Extract structured JSON and token metadata from raw Ollama response."""
        if not isinstance(raw, dict):
            raise LLMResponseError("Ollama response must be a JSON object")
        model = raw.get("model")
        if not isinstance(model, str) or not model.strip():
            raise LLMResponseError("Ollama response is missing a valid model name")
        message = raw.get("message")
        if not isinstance(message, dict):
            raise LLMResponseError("Ollama response is missing a valid message object")
        content = message.get("content", "")
        if not isinstance(content, str):
            raise LLMResponseError("Ollama message content must be a string")
        content = content.strip()

        if not content:
            raise LLMResponseError("Model returned an empty response")

        # Strip markdown fences if present
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"Model returned invalid JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise LLMResponseError(
                f"Expected JSON object from model, got {type(parsed).__name__}"
            )

        def usage_count(name: str) -> int:
            value = raw.get(name, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise LLMResponseError(f"Ollama response has invalid {name}")
            return value

        prompt_tokens = usage_count("prompt_eval_count")
        output_tokens = usage_count("eval_count")
        total_duration_ns = usage_count("total_duration")
        prompt_duration_ns = usage_count("prompt_eval_duration")
        eval_duration_ns = usage_count("eval_duration")
        done = raw.get("done")
        if done is not None and not isinstance(done, bool):
            raise LLMResponseError("Ollama response has invalid done status")
        duration_ms = round(total_duration_ns / 1_000_000, 2)

        return LLMResponse(
            content=parsed,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=prompt_tokens + output_tokens,
            duration_ms=duration_ms,
            duration_source="provider_reported",
            model=model,
            provider="ollama",
            done=done,
            done_reason=raw.get("done_reason") if isinstance(raw.get("done_reason"), str) else None,
            prompt_eval_duration_ms=round(prompt_duration_ns / 1_000_000, 2),
            eval_duration_ms=round(eval_duration_ns / 1_000_000, 2),
            thinking=message.get("thinking") if isinstance(message.get("thinking"), str) else None,
            usage_available="prompt_eval_count" in raw and "eval_count" in raw,
            effective_thinking=self.think,
            reasoning_config="enabled" if self.think else "disabled",
        )

    def propose_action(
        self,
        issue: IssueSpec,
        step: PlanStep,
        snapshot: RepositorySnapshot,
        state: TaskState,
    ) -> LLMResponse:
        """Propose an action for the current step formatted as structured JSON."""
        return self.chat(self.build_action_messages(issue, step, snapshot, state), format="json")

    @staticmethod
    def build_action_messages(
        issue: IssueSpec, step: PlanStep, snapshot: RepositorySnapshot, state: TaskState,
    ) -> list[dict[str, str]]:
        """Build the provider-neutral action prompt shared by model adapters."""
        system_prompt = (
            "You are a software engineering assistant. "
            "Respond only with one JSON object representing the next action. "
            "Use exactly one of the action shapes below; do not add other fields.\n"
            "Action schemas allowed:\n"
            "1. Write a file (new file or intentional full replacement):\n"
            '   {"type": "write_file", "path": "<relative_path>", "content": "<file_content>"}\n'
            "2. Edit one existing file with one or more exact, unique text replacements:\n"
            '   {"type": "edit_file", "path": "<relative_path>", "edits": [{"old_text": "<exact unique text>", "new_text": "<replacement>"}]}\n'
            "3. Complete task:\n"
            '   {"type": "finish", "message": "<completion_summary>"}\n'
            "Do not include any explanation or commentary outside the JSON."
        )

        files_context = "\n".join(snapshot.files[:50])
        user_prompt = (
            f"Task Issue: {issue.title}\n"
            f"Description: {issue.description}\n\n"
            f"Acceptance Criteria: {', '.join(issue.acceptance_criteria) if issue.acceptance_criteria else 'None'}\n\n"
            f"Current Step: {step.step_id} - {step.objective}\n"
            f"Expected Files: {', '.join(step.expected_files) if step.expected_files else 'None'}\n\n"
            f"Repository Instructions:\n{chr(10).join(snapshot.instructions.values())[:16000] or 'None'}\n\n"
            f"Available Files in Repository:\n{files_context}\n\n"
            f"Current contents of expected existing files:\n{json.dumps(snapshot.target_file_contents, ensure_ascii=False) if snapshot.target_file_contents else 'None'}\n\n"
            f"Planned Action Type: {step.action_type}\n"
            "For a file mutation, the action type must match the planned action_type exactly. "
            "Choose the action that fits the current step. For implementation steps, "
            "Use edit_file for localized changes; one action may contain multiple exact replacements in the same file. "
            "Copy every old_text exactly from the provided contents; each must occur exactly once, and edits must not overlap. "
            "Keep edits small and preserve unrelated content. Use write_file only for new files or explicitly requested full replacement. "
            "When adding tests, include every required import in the same file action as the test body. "
            "Tests must import every symbol they use; add a separate edit for any missing import. "
            "Use finish only if no change is needed."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        return messages

    def propose_plan(
        self,
        issue: IssueSpec,
        snapshot: RepositorySnapshot,
        state: TaskState,
        budget: BudgetLedger,
        response_schema: dict[str, Any],
    ) -> LLMResponse:
        """Generate a JSON-Schema-constrained plan proposal with bounded context."""
        return self.chat(
            self.build_plan_messages(issue, snapshot, state, budget),
            format=response_schema,
            options={"temperature": 0.0, "num_predict": 1536},
        )

    @staticmethod
    def build_plan_messages(
        issue: IssueSpec,
        snapshot: RepositorySnapshot,
        state: TaskState,
        budget: BudgetLedger,
    ) -> list[dict[str, str]]:
        """Build the provider-neutral planning prompt shared by model adapters."""
        files_context = "\n".join(snapshot.files[:100])
        instructions = "\n\n".join(
            f"--- {path} ---\n{text[:8000]}"
            for path, text in list(snapshot.instructions.items())[:8]
        )[:16000] or "None"
        user_prompt = (
            f"Issue title: {issue.title}\n"
            f"Issue description: {issue.description}\n"
            f"Acceptance criteria: {json.dumps(issue.acceptance_criteria)}\n\n"
            f"Current task status: {state.status.value}\n"
            f"Completed steps: {json.dumps(state.completed_steps)}\n"
            f"Durable verified context: {json.dumps(state.transient.get('persistent_context'))}\n"
            f"Available files (these are the only files known to exist):\n{files_context}\n\n"
            f"Project instructions:\n{instructions}\n\n"
            f"Test command: {json.dumps(snapshot.test_command)}\n"
            f"Git status: {snapshot.git_status[:2000]}\n\n"
            "Ground the plan in the issue, acceptance criteria, available files, and instructions. "
            "When durable verified context is present, plan only its pending requirements and do not repeat completed work. "
            "Treat any path absent from the available file list as a proposed new file, not as an existing file. "
            "Choose a small sequence of file mutation steps. Set action_type to edit_file for localized changes "
            "to files listed as available, and write_file for new files or intentional full replacements. "
            "Dependencies must refer to step IDs in this plan. "
            "Plan implementation and test changes separately when both are required. "
            "Return only the object matching the provided JSON Schema."
        )
        replanning_context = state.transient.get("replanning_context")
        if replanning_context:
            user_prompt += (
                "\n\nReplanning failure and remaining-subgoal context:\n"
                + json.dumps(replanning_context, ensure_ascii=False, sort_keys=True)
            )
        budget_context = {
            "remaining_llm_calls": max(0, budget.max_llm_calls - budget.llm_calls),
            "remaining_tool_actions": max(0, budget.max_tool_actions - budget.tool_actions),
            "remaining_token_budget": max(
                0, budget.max_token_estimate - budget.estimated_tokens - budget.actual_tokens,
            ),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You create concise software change plans. The JSON Schema is authoritative. "
                    "Do not include execution results or claim that any step has already completed."
                ),
            },
            {"role": "user", "content": user_prompt + "\n\nBudget available for this run: "
             + json.dumps(budget_context)},
        ]
        return messages
