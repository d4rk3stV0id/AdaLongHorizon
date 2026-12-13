"""Ollama provider for local LLM inference via HTTP API."""

from __future__ import annotations

import copy
import json
import re
import socket
import urllib.error
import urllib.request
from typing import Any

from ..errors import LLMConnectionError, LLMResponseError
from ..models import BudgetLedger, IssueSpec, PlanStep, RepositorySnapshot, TaskState
from .base import LLMResponse


_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_PATH_HINT = re.compile(r"(?<![\w.-])(?:[\w.-]+[\\/])+[\w.-]+(?:\.py|\.toml|\.yml|\.yaml|\.json|\.md)?")
_STATIC_DOCS = {"readme.md", "contributing.md", "code_of_conduct.md", "license", "license.md"}
_UNSET = object()
_ACTION_BRANCH_SCHEMAS: dict[str, dict[str, Any]] = {
    "write_file": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["write_file"]},
            "path": {"type": "string", "minLength": 1},
            "content": {"type": "string"},
        },
        "required": ["type", "path", "content"],
        "additionalProperties": False,
    },
    "edit_file": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["edit_file"]},
            "path": {"type": "string", "minLength": 1},
            "edits": {"type": "array", "minItems": 1, "items": {
                "type": "object",
                "properties": {
                    "old_text": {"type": "string", "minLength": 1},
                    "new_text": {"type": "string"},
                },
                "required": ["old_text", "new_text"],
                "additionalProperties": False,
            }},
        },
        "required": ["type", "path", "edits"],
        "additionalProperties": False,
    },
    "finish": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["finish"]},
            "message": {"type": "string"},
        },
        "required": ["type", "message"],
        "additionalProperties": False,
    },
    "read_file": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["read_file"]},
            "path": {"type": "string", "minLength": 1},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        "required": ["type", "path"],
        "additionalProperties": False,
    },
    "search_code": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["search_code"]},
            "query": {"type": "string", "minLength": 1},
            "path_prefix": {"type": "string"},
            "max_matches": {"type": "integer"},
        },
        "required": ["type", "query"],
        "additionalProperties": False,
    },
}

ACTION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"type": {"type": "string", "enum": ["write_file", "edit_file", "read_file", "search_code", "finish"]}},
    "required": ["type"],
    "anyOf": [
        copy.deepcopy(_ACTION_BRANCH_SCHEMAS[name])
        for name in ("write_file", "edit_file", "read_file", "search_code", "finish")
    ],
}


def action_response_schema(
    expected_action_type: str | None = None,
    expected_files: list[str] | None = None,
) -> dict[str, Any]:
    """Return the Executor JSON schema, pinned to ``expected_action_type`` when provided."""
    if expected_action_type is None:
        return copy.deepcopy(ACTION_RESPONSE_SCHEMA)
    if expected_action_type not in _ACTION_BRANCH_SCHEMAS:
        raise ValueError(f"unsupported expected_action_type: {expected_action_type!r}")
    schema = copy.deepcopy(_ACTION_BRANCH_SCHEMAS[expected_action_type])
    if expected_action_type in {"edit_file", "write_file"} and expected_files:
        allowed_paths = list(dict.fromkeys(
            p.strip() for p in expected_files if isinstance(p, str) and p.strip()
        ))
        if allowed_paths:
            schema["properties"]["path"] = {"type": "string", "enum": allowed_paths}
    return schema


def _compact_text(value: Any, limit: int = 1800) -> str:
    """Remove hidden HTML comments and bound prose included in compact prompts."""
    text = _HTML_COMMENT.sub(" ", str(value or ""))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip() + " …[trimmed]"
    return text


def _path_hints(*values: Any) -> set[str]:
    text = " ".join(str(value or "") for value in values)
    hints = {match.group(0).replace("\\", "/").lower() for match in _PATH_HINT.finditer(text)}
    hints.update(token.lower() for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", text))
    return hints


def _relevant_paths(paths: list[str], hints: set[str], limit: int, *, omit_docs: bool = False) -> list[str]:
    indexed = list(dict.fromkeys(str(path) for path in paths if path))
    def score(path: str, idx: int) -> tuple[int, int]:
        normalized = path.replace("\\", "/").lower()
        if omit_docs and normalized.rsplit("/", 1)[-1] in _STATIC_DOCS:
            return (-100, -idx)
        basename = normalized.rsplit("/", 1)[-1]
        value = 0
        if normalized in hints:
            value += 100
        value += sum(6 for hint in hints if "/" not in hint and len(hint) > 3 and hint in basename)
        value += sum(4 for hint in hints if "/" in hint and (hint in normalized or normalized in hint))
        if basename == "agents.md":
            value += 20
        if basename.endswith(".py"):
            value += 2
        return value, -idx
    scored = [(score(path, idx), path) for idx, path in enumerate(indexed)]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [path for key, path in scored if key[0] >= 0][:limit]


def _compact_requirements(issue: IssueSpec, persistent: Any = None) -> list[str]:
    issue_text = _compact_text(issue.description, 4500)
    issue_key = " ".join(issue_text.lower().split())
    criteria: list[str] = []
    seen = {issue_key} if issue_key else set()
    for item in issue.acceptance_criteria:
        compact = _compact_text(item, 500)
        key = " ".join(compact.lower().split())
        if compact and key not in seen and key not in issue_key and issue_key not in key:
            criteria.append(compact)
            seen.add(key)
    return criteria


def _compact_persistent_context(persistent: Any, issue: IssueSpec) -> dict[str, Any] | None:
    if not isinstance(persistent, dict):
        return None
    issue_key = " ".join(_compact_text(issue.description, 4500).lower().split())
    pending = []
    raw_pending = persistent.get("pending_requirements", [])
    for item in raw_pending[:8] if isinstance(raw_pending, list) else []:
        if isinstance(item, dict):
            requirement_id = item.get("requirement_id", item.get("id"))
            description = _compact_text(item.get("description"), 4500)
            normalized = " ".join(description.lower().split())
            record = {"requirement_id": requirement_id}
            if normalized and normalized != issue_key and normalized not in issue_key and issue_key not in normalized:
                record["description"] = _compact_text(description, 350)
            else:
                record["reference"] = "issue description above"
            pending.append(record)
        elif item:
            description = _compact_text(item, 4500)
            normalized = " ".join(description.lower().split())
            pending.append({"reference": "issue description above"} if normalized and normalized in issue_key
                           else {"description": _compact_text(description, 350)})
    return {
        "pending_requirements": pending,
        "verified_facts": [_compact_text(item, 250) for item in persistent.get("verified_facts", [])[:5]],
        "constraints": [_compact_text(item, 250) for item in persistent.get("constraints", [])[:5]],
        "artifacts": [_compact_text(item, 180) for item in persistent.get("artifacts", [])[:5]],
    }


def _compact_replanning_context(context: Any, tier: int = 0) -> dict[str, Any]:
    if not isinstance(context, dict):
        return {}
    contract = context.get("contract") if isinstance(context.get("contract"), dict) else {}
    subgoals = []
    subgoal_limit = 1 if tier >= 2 else 3 if tier == 1 else 8
    for item in context.get("remaining_subgoals", [])[:subgoal_limit] if isinstance(context.get("remaining_subgoals"), list) else []:
        if isinstance(item, dict):
            subgoals.append({key: _compact_text(item.get(key), 400) if key in {"objective", "description"}
                             else item.get(key) for key in ("step_id", "objective", "description", "expected_files", "action_type")
                             if item.get(key) is not None})
    outcomes = []
    outcome_limit = 1 if tier >= 2 else 2 if tier == 1 else 3
    for item in context.get("recent_outcomes", [])[-outcome_limit:] if isinstance(context.get("recent_outcomes"), list) else []:
        if isinstance(item, dict):
            outcomes.append({key: (_compact_text(item.get(key), 400) if key == "detail" else item.get(key))
                             for key in ("step_id", "kind", "reason", "detail") if item.get(key) is not None})
    constraints = contract.get("constraints")
    if isinstance(constraints, list):
        constraints = [_compact_text(value, 250) for value in constraints[:6]]
    elif constraints is not None:
        constraints = [_compact_text(constraints, 250)]
    return {
        "selected_requirement_ids": context.get("selected_requirement_ids", [])[:(2 if tier >= 2 else 6 if tier == 1 else 12)],
        "objective": _compact_text(context.get("objective"), 500),
        "remaining_subgoals": subgoals,
        "recent_outcomes": outcomes,
        "remaining_budget": context.get("remaining_budget", {}),
        "contract": {
            **{key: contract.get(key) for key in ("requirement_ids",)
               if contract.get(key) is not None},
            **({"verification_condition": _compact_text(contract["verification_condition"], 300)}
               if contract.get("verification_condition") is not None else {}),
            **({"constraints": constraints} if constraints is not None else {}),
        },
    }


def _render_target_file_blocks(target_file_contents: dict[str, str]) -> str:
    """Render target file contents as raw fenced blocks without JSON string-escaping bloat."""
    if not target_file_contents:
        return "None"
    blocks: list[str] = []
    for path, text in target_file_contents.items():
        fence = "````" if "```" in text else "```"
        blocks.append(f"--- {path} ---\n{fence}\n{text}\n{fence}")
    return "\n\n".join(blocks)


def _target_file_context(snapshot: RepositorySnapshot) -> tuple[str, str, str]:
    """Render target file contents with an honest full-vs-excerpt header and diagnostics."""
    target_contents = _render_target_file_blocks(snapshot.target_file_contents)
    notes = getattr(snapshot, "target_file_notes", None) or {}
    has_excerpt = any(
        "# [EXCERPT:" in value or "[content truncated" in value
        for value in snapshot.target_file_contents.values()
    )
    if has_excerpt or notes:
        header = (
            "Current contents of expected existing files (partial excerpts or missing/unreadable targets noted below "
            "— copy old_text verbatim ONLY from shown lines):"
        )
        notes_block = f"\nTarget File Status:\n{json.dumps(notes, ensure_ascii=False)}\n" if notes else ""
    else:
        header = "Current contents of expected existing files (full contents):"
        notes_block = ""
    return header, target_contents, notes_block


def _previous_action_error_block(step: PlanStep, state: TaskState, *, limit: int) -> str:
    """Return a bounded diagnostic block for retries after validation or tool failures."""
    messages: list[str] = []
    for key in ("last_action_validation_error", "last_action_error"):
        record = state.transient.get(key)
        if not isinstance(record, dict):
            continue
        record_step = record.get("step_id")
        if record_step not in (None, step.step_id):
            continue
        detail = record.get("message") or record.get("error")
        if isinstance(detail, str) and detail.strip():
            messages.append(detail.strip())
    if not messages:
        return ""
    joined = _compact_text(" | ".join(dict.fromkeys(messages)), limit)
    joined_lower = joined.lower()
    if "no-op edit" in joined_lower or "requires a non-empty 'old_text'" in joined_lower:
        reminder = (
            " Reminder: 'old_text' must be a non-empty verbatim snippet copied from the shown file lines "
            "and 'new_text' must differ from 'old_text'."
        )
        if len(joined) + len(reminder) <= limit + len(reminder):
            joined = joined + reminder
    return f"\nPrevious Attempt Error (fix this in your next action):\n{joined}\n"


def _observation_memory_block(
    state: TaskState,
    *,
    limit: int,
    expected_files: list[str] | None = None,
    action_type: str | None = None,
) -> str:
    """Render bounded read-only observations, modified files, and prior-round feedback."""
    sections: list[str] = []
    observations = state.transient.get("inspection_observations")
    if isinstance(observations, list) and observations:
        filtered = [item for item in observations if isinstance(item, dict)]
        if action_type in {"edit_file", "write_file"} and expected_files:
            target_set = {
                p.replace("\\", "/").strip().lstrip("./")
                for p in expected_files
                if isinstance(p, str) and p.strip()
            }
            if target_set:
                matching_read: list[dict[str, Any]] = []
                matching_search: list[dict[str, Any]] = []
                other_obs: list[dict[str, Any]] = []
                for item in filtered:
                    obs_kind = item.get("action_type")
                    if obs_kind == "read_file":
                        obs_target = str(item.get("target") or "").replace("\\", "/").strip().lstrip("./")
                        if obs_target in target_set:
                            matching_read.append(item)
                    elif obs_kind == "search_code":
                        obs_target = str(item.get("target") or "").replace("\\", "/").strip().lstrip("./")
                        summary_norm = str(item.get("summary") or "").replace("\\", "/")
                        if obs_target in target_set or any(t in summary_norm for t in target_set):
                            matching_search.append(item)
                        else:
                            other_obs.append(item)
                    else:
                        other_obs.append(item)
                filtered = matching_read + matching_search + other_obs
        chunks: list[str] = []
        used = 0
        for item in filtered:
            summary = str(item.get("summary") or "").strip()
            if not summary:
                continue
            label = f"[{item.get('action_type', 'inspect')}: {item.get('target', '')}]"
            entry = f"{label}\n{summary}"
            if used + len(entry) > limit:
                remaining = max(0, limit - used - len(label) - 24)
                if remaining > 80:
                    chunks.append(f"{label}\n{summary[:remaining].rstrip()} ...[truncated]")
                break
            chunks.append(entry)
            used += len(entry) + 2
        if chunks:
            sections.append("Recent Inspection Observations:\n" + "\n\n".join(chunks))

    modified = state.transient.get("modified_files_summary")
    if isinstance(modified, list) and modified:
        sections.append("Currently Modified Files:\n" + ", ".join(str(p) for p in modified[:20]))

    prior_feedback = state.transient.get("prior_round_feedback")
    if isinstance(prior_feedback, str) and prior_feedback.strip():
        sections.append("Prior Round Diagnostic (address this):\n" + prior_feedback.strip()[:2000])

    if not sections:
        return ""
    return "\n" + "\n\n".join(sections) + "\n"


def _prior_round_diff_block(state: TaskState, *, limit: int = 1_500) -> str:
    """Render bounded prior-round workspace diff continuity for Round 2+ planning."""
    raw = state.transient.get("prior_round_diff_summary")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    text = raw.strip()
    suffix = "\n# ... (diff truncated)"
    if len(text) > limit:
        text = text[: max(0, limit - len(suffix))].rstrip() + suffix
    return (
        "\nPrior Round Workspace Diff (existing workspace edits from earlier rounds are already applied on disk—"
        "preserve valid edits and only modify or extend what is still needed rather than reverting them):\n"
        f"{text}\n"
    )


def _compact_action_messages(
    issue: IssueSpec, step: PlanStep, snapshot: RepositorySnapshot, state: TaskState,
) -> list[dict[str, str]]:
    system_prompt = (
        "You are a software engineering assistant. Respond only with one JSON object representing the next action. "
        "Use exactly one allowed action shape: write_file(path, content), edit_file(path, edits[{old_text,new_text}]), "
        "read_file(path, start_line?, end_line?), search_code(query, path_prefix?, max_matches?), "
        "or finish(message). Do not add other fields or commentary. Copy old_text exactly and keep edits localized."
    )
    hints = _path_hints(issue.title, issue.description, step.objective, step.expected_files,
                        snapshot.git_status, state.transient.get("replanning_context"))
    tier = int(state.transient.get("adaptive_tier", 0)) if state.transient.get("context_mode") == "adaptive" else 0
    if tier:
        hints.update(path.lower().replace("\\", "/") for path in step.expected_files)
        hints.update(_path_hints(state.transient.get("last_verification_failure")))
    files = _relevant_paths(snapshot.files, hints, (20, 10, 6)[min(tier, 2)], omit_docs=True)
    instruction_items = [(path, text) for path, text in snapshot.instructions.items()
                         if path.replace("\\", "/").rsplit("/", 1)[-1].lower() not in {"readme.md", "contributing.md"}]
    instruction_items.sort(key=lambda pair: (0 if pair[0].replace("\\", "/").lower().endswith("agents.md") else 1,
                                              pair[0].lower()))
    instructions = "\n\n".join(f"--- {path} ---\n{_compact_text(text, 700)}"
                                for path, text in instruction_items[:3])[:1800] or "None"
    issue_description = _compact_text(issue.description, 1000 if tier == 2 else 2500 if tier == 1 else 3500)
    criteria = _compact_requirements(issue)
    target_header, target_contents, target_notes_block = _target_file_context(snapshot)
    error_block = _previous_action_error_block(step, state, limit=900)
    obs_limit = 2000 if tier >= 2 else 3000 if tier == 1 else 4000
    obs_block = _observation_memory_block(
        state, limit=obs_limit, expected_files=step.expected_files, action_type=step.action_type,
    )
    files_text = "\n".join(files) if files else "None"
    user_prompt = (
        f"Task Issue: {issue.title}\nDescription: {issue_description}\n"
        f"Acceptance Criteria: {json.dumps(criteria, ensure_ascii=False) if criteria else 'See issue description'}\n\n"
        f"Current Step: {step.step_id} - {_compact_text(step.objective, 900)}\n"
        f"Expected Files: {', '.join(step.expected_files) if step.expected_files else 'None'}\n\n"
        f"Relevant Repository Instructions:\n{instructions}\n\n"
        f"Relevant Available Files:\n{files_text}\n\n"
        f"{target_header}\n{target_contents}{target_notes_block}\n"
        f"{obs_block}"
        f"{error_block}"
        f"Planned Action Type: {step.action_type}\n"
        "The action type must match the planned action_type exactly. Use edit_file for localized changes, write_file "
        "only for new files or explicitly requested full replacement, and read_file/search_code for read-only inspection. "
        "For edit_file, provide a non-empty 'edits' list with non-empty verbatim 'old_text' and a different 'new_text' "
        "(no-op edits where new_text == old_text are rejected). "
        "Include all imports required by tests."
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def _compact_plan_messages(issue: IssueSpec, snapshot: RepositorySnapshot, state: TaskState,
                           budget: BudgetLedger) -> list[dict[str, str]]:
    replanning = state.transient.get("replanning_context")
    persistent = state.transient.get("persistent_context")
    hints = _path_hints(issue.title, issue.description, issue.acceptance_criteria,
                        snapshot.git_status, replanning, persistent)
    tier = int(state.transient.get("adaptive_tier", 0)) if state.transient.get("context_mode") == "adaptive" else 0
    if tier:
        hints.update(_path_hints(replanning, state.transient.get("last_verification_failure")))
        hints.update(path.lower().replace("\\", "/") for path in state.transient.get("active_target_files", []))
    files = _relevant_paths(snapshot.files, hints, (35, 15, 8)[min(tier, 2)], omit_docs=True)
    instructions_items = [(path, text) for path, text in snapshot.instructions.items()
                          if path.replace("\\", "/").rsplit("/", 1)[-1].lower() not in {"readme.md", "contributing.md"}]
    instructions_items.sort(key=lambda pair: (0 if pair[0].replace("\\", "/").lower().endswith("agents.md") else 1,
                                               pair[0].lower()))
    instructions = "\n\n".join(f"--- {path} ---\n{_compact_text(text, 600)}"
                                for path, text in instructions_items[:3])[:1800] or "None"
    description = _compact_text(issue.description, 350 if tier == 2 else 1500 if tier == 1 else 600 if replanning else 4500)
    criteria = _compact_requirements(issue)
    compact_persistent = _compact_persistent_context(persistent, issue)
    remaining_llm = max(0, budget.max_llm_calls - budget.llm_calls)
    remaining_tools = max(0, budget.max_tool_actions - budget.tool_actions)
    budget_context = {
        "remaining_llm_calls": remaining_llm,
        "remaining_tool_actions": remaining_tools,
        "remaining_token_budget": max(0, budget.max_token_estimate - budget.estimated_tokens - budget.actual_tokens),
        "max_allowed_plan_steps": max(1, min(remaining_llm, max(0, remaining_tools - 1))),
    }
    obs_limit = 2000 if tier >= 2 else 3000 if tier == 1 else 4000
    obs_block = _observation_memory_block(state, limit=obs_limit)
    diff_block = _prior_round_diff_block(state, limit=1_500)
    files_text = "\n".join(files) if files else "None"
    user_prompt = (
        f"Issue title: {issue.title}\nIssue description: {description}\n"
        f"Additional acceptance criteria: {json.dumps(criteria, ensure_ascii=False) if criteria else 'None; use issue description'}\n\n"
        f"Current task status: {state.status.value}\nCompleted steps: {json.dumps(state.completed_steps)}\n"
        f"Durable verified context: {json.dumps(compact_persistent, ensure_ascii=False)}\n"
        f"Relevant available files (other repository paths are omitted):\n{files_text}\n\n"
        f"Project instructions:\n{instructions}\n\n"
        f"Test command: {json.dumps(snapshot.test_command)}\nGit status: {_compact_text(snapshot.git_status, 900)}\n"
        f"{obs_block}"
        f"{diff_block}"
        "Ground the plan in the issue, available files, and instructions. Plan only pending requirements; absent paths are new files. "
        "Edit the relevant repository source files directly; do NOT create standalone reproduction scripts (such as reproduce_issue.py) "
        "because the Executor cannot run arbitrary scripts and untracked scripts pollute the patch. "
        "Available read-only inspection actions: read_file(path, start_line, end_line) and search_code(query, path_prefix, max_matches). "
        "If the target file and exact edit are already clear from context, plan edit_file directly without wasting calls on inspection; "
        "if the target file/symbol is uncertain or truncated, plan 1-2 focused search_code/read_file steps first, then edit in the next step or next round. "
        "When locating a symbol or method in a large or unfamiliar file, use search_code first rather than guessing line ranges with read_file. "
        "Use small file mutation steps with exact non-empty expected_files: always use edit_file (never write_file) for existing files, and reserve write_file strictly for brand-new files. "
        "Verification and tests run automatically after steps—never emit a write_file or edit_file step to run tests. "
        "Dependencies must refer to step IDs in this plan. Return only the object matching the provided JSON Schema."
    )
    if replanning:
        user_prompt += "\n\nReplanning failure and remaining-subgoal delta:\n" + json.dumps(
            _compact_replanning_context(replanning, tier), ensure_ascii=False, sort_keys=True)
    return [
        {"role": "system", "content": "You create concise software change plans. The JSON Schema is authoritative. Do not claim steps are complete."},
        {"role": "user", "content": user_prompt + "\n\nBudget available for this run: " + json.dumps(budget_context)},
    ]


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
        think: bool | str | None | object = _UNSET,
        num_gpu: int = 999,
        temperature: float | None = None,
        num_ctx: int | None = None,
        thinking: bool | str | None | object = _UNSET,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.think = (False if think is _UNSET else think) if thinking is _UNSET else thinking
        self.num_gpu = num_gpu
        self.temperature = temperature
        self.num_ctx = num_ctx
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
        think_value = self._think_value(self.think)
        thinking_supported = self._check_thinking_capability() if think_value is True else (
            False if think_value in (None, False) else None
        )
        effective_thinking = bool(think_value) and thinking_supported is not False
        think_payload = think_value if effective_thinking else False
        url = f"{self.host}/api/chat"
        request_options = {"temperature": 0.0, "num_gpu": self.num_gpu}
        if self.temperature is not None:
            request_options["temperature"] = self.temperature
        if self.num_ctx is not None:
            request_options["num_ctx"] = self.num_ctx
        if options:
            request_options.update(options)
        if self.temperature is not None:
            request_options["temperature"] = self.temperature
        if self.num_ctx is not None:
            request_options["num_ctx"] = self.num_ctx
        payload = {
            "model": self.model,
            "messages": messages,
            "format": format,
            "stream": False,
            "options": request_options,
        }
        if think_value is not None:
            payload["think"] = think_payload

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

    @staticmethod
    def _think_value(value: bool | str | None) -> bool | str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        lowered = value.strip().lower()
        if lowered in {"none", "off", "false"}:
            return False
        if lowered in {"on", "true"}:
            return True
        if lowered in {"low", "medium", "high"}:
            return lowered
        raise ValueError("Ollama thinking must be a boolean value or one of: low, medium, high")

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
        content = message.get("content", raw.get("response", ""))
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
        return self.chat(
            self.build_action_messages(issue, step, snapshot, state),
            format=action_response_schema(
                getattr(step, "action_type", None),
                getattr(step, "expected_files", None),
            ),
        )

    @staticmethod
    def build_action_messages(
        issue: IssueSpec, step: PlanStep, snapshot: RepositorySnapshot, state: TaskState,
    ) -> list[dict[str, str]]:
        """Build the provider-neutral action prompt shared by model adapters."""
        if state.transient.get("context_mode", "baseline") in {"compact", "adaptive"}:
            return _compact_action_messages(issue, step, snapshot, state)
        system_prompt = (
            "You are a software engineering assistant. "
            "Respond only with one JSON object representing the next action. "
            "Use exactly one of the action shapes below; do not add other fields.\n"
            "Action schemas allowed:\n"
            "1. Write a file (new file or intentional full replacement):\n"
            '   {"type": "write_file", "path": "<relative_path>", "content": "<file_content>"}\n'
            "2. Edit one existing file with one or more exact, unique text replacements:\n"
            '   {"type": "edit_file", "path": "<relative_path>", "edits": [{"old_text": "<exact unique text>", "new_text": "<replacement>"}]}\n'
            "3. Read a bounded line range from an existing file (read-only):\n"
            '   {"type": "read_file", "path": "<relative_path>", "start_line": 1, "end_line": 120}\n'
            "4. Search repository code for a literal symbol or text (read-only):\n"
            '   {"type": "search_code", "query": "<substring>", "path_prefix": "<optional_dir_or_file>", "max_matches": 25}\n'
            "5. Complete task:\n"
            '   {"type": "finish", "message": "<completion_summary>"}\n'
            "Do not include any explanation or commentary outside the JSON."
        )

        files_context = "\n".join(snapshot.files[:50])
        target_header, target_contents, target_notes_block = _target_file_context(snapshot)
        obs_block = _observation_memory_block(
            state, limit=12000, expected_files=step.expected_files, action_type=step.action_type,
        )
        error_block = _previous_action_error_block(step, state, limit=1500)
        user_prompt = (
            f"Task Issue: {issue.title}\n"
            f"Description: {issue.description}\n\n"
            f"Acceptance Criteria: {', '.join(issue.acceptance_criteria) if issue.acceptance_criteria else 'None'}\n\n"
            f"Current Step: {step.step_id} - {step.objective}\n"
            f"Expected Files: {', '.join(step.expected_files) if step.expected_files else 'None'}\n\n"
            f"Repository Instructions:\n{chr(10).join(snapshot.instructions.values())[:16000] or 'None'}\n\n"
            f"Available Files in Repository:\n{files_context}\n\n"
            f"{target_header}\n{target_contents}{target_notes_block}\n"
            f"{obs_block}"
            f"{error_block}"
            f"Planned Action Type: {step.action_type}\n"
            "For a file mutation, the action type must match the planned action_type exactly. "
            "Choose the action that fits the current step. For implementation steps, "
            "Use edit_file for localized changes; one action may contain multiple exact replacements in the same file. "
            "For edit_file, provide a non-empty 'edits' list with non-empty verbatim 'old_text' and a different 'new_text' "
            "(no-op edits where new_text == old_text are rejected). "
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
        if state.transient.get("context_mode", "baseline") in {"compact", "adaptive"}:
            return _compact_plan_messages(issue, snapshot, state, budget)
        files_context = "\n".join(snapshot.files[:100])
        instructions = "\n\n".join(
            f"--- {path} ---\n{text[:8000]}"
            for path, text in list(snapshot.instructions.items())[:8]
        )[:16000] or "None"
        obs_block = _observation_memory_block(state, limit=12000)
        diff_block = _prior_round_diff_block(state, limit=1_500)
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
            f"Git status: {snapshot.git_status[:2000]}\n"
            f"{obs_block}"
            f"{diff_block}\n"
            "Ground the plan in the issue, acceptance criteria, available files, and instructions. "
            "When durable verified context is present, plan only its pending requirements and do not repeat completed work. "
            "Treat any path absent from the available file list as a proposed new file, not as an existing file. "
            "Choose a small sequence of file mutation steps. Edit the relevant repository source files directly; do NOT create "
            "standalone throwaway reproduction scripts (such as reproduce_issue.py) because the Executor cannot execute arbitrary "
            "shell scripts and untracked scripts pollute the final patch. "
            "Read-only inspection actions available when needed: read_file (path, start_line, end_line) and search_code (query, path_prefix, max_matches). "
            "If the target file and exact edit are already clear from context, plan edit_file directly without wasting calls on inspection; "
            "if the target file/symbol is uncertain or truncated, plan 1-2 focused search_code/read_file steps first, then edit in the next step or next round. "
            "When locating a symbol or method in a large or unfamiliar file, use search_code first rather than guessing line ranges with read_file. "
            "Set action_type to edit_file (never write_file) for existing files listed as available, "
            "reserve write_file strictly for brand-new files, and always list exact non-empty expected_files on mutation steps. "
            "Verification and tests run automatically after steps—never emit a write_file or edit_file step to run tests. "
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
        remaining_llm = max(0, budget.max_llm_calls - budget.llm_calls)
        remaining_tools = max(0, budget.max_tool_actions - budget.tool_actions)
        budget_context = {
            "remaining_llm_calls": remaining_llm,
            "remaining_tool_actions": remaining_tools,
            "remaining_token_budget": max(
                0, budget.max_token_estimate - budget.estimated_tokens - budget.actual_tokens,
            ),
            "max_allowed_plan_steps": max(1, min(remaining_llm, max(0, remaining_tools - 1))),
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
