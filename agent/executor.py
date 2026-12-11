"""Bounded executor: selects eligible steps, calls the LLM adapter,
validates responses, performs allowed operations, and captures results.

The executor does NOT certify completion (SDD §5.3).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass, replace
from time import perf_counter
from uuid import uuid4

from typing import Any

from .errors import ActionValidationError, BudgetExceeded, RepositoryError
from .llm.base import LLMProvider, LLMResponse
from .models import (
    ExecutionRecord, MUTATION_ACTION_TYPES, ObservationBundle,
    PLAN_ACTION_TYPES, PlanStep, READ_ONLY_ACTION_TYPES,
    RepositorySnapshot, StepStatus, TaskState, ToolResult,
)
from .tools.repository import RepositoryAdapter


_EXCERPT_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
    "should", "must", "not", "are", "was", "were", "has", "have", "had", "can",
    "will", "def", "class", "return", "self", "none", "true", "false", "import",
    "file", "edit", "line", "lines", "error", "issue", "fix", "bug", "test",
    "tests", "step", "expected", "write", "change", "add", "update", "use",
})


def _format_fn_sig(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Format a compact parameter list for symbol outline headers."""
    parts: list[str] = [arg.arg for arg in fn.args.posonlyargs]
    parts.extend(arg.arg for arg in fn.args.args)
    if fn.args.vararg is not None:
        parts.append(f"*{fn.args.vararg.arg}")
    parts.extend(arg.arg for arg in fn.args.kwonlyargs)
    if fn.args.kwarg is not None:
        parts.append(f"**{fn.args.kwarg.arg}")
    sig = ", ".join(parts)
    if len(sig) > 56:
        sig = sig[:53].rstrip(", ") + "..."
    return sig


def _python_symbol_outline(content: str, max_chars: int = 1_600) -> str:
    """Return a compact 1-based symbol outline comment block for a Python file."""
    if max_chars <= 0 or not content.strip():
        return ""
    entries: list[str] = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        decl_re = re.compile(r"^(\s*)(class|async\s+def|def)\s+([A-Za-z_][A-Za-z0-9_]*)(.*)")
        for lineno, raw_line in enumerate(content.splitlines(), start=1):
            match = decl_re.match(raw_line)
            if not match:
                continue
            indent, kind, name, rest = match.groups()
            kind_norm = re.sub(r"\s+", " ", kind.strip())
            sig_part = rest.split(":", 1)[0].strip()
            prefix = "#   " if indent else "# "
            entry = f"{prefix}L{lineno}: {kind_norm} {name}{sig_part}"
            if len(entry) > 90:
                entry = entry[:87] + "..."
            entries.append(entry + "\n")
    else:
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                end = getattr(node, "end_lineno", None)
                line_tag = f"L{node.lineno}-L{end}" if isinstance(end, int) and end > node.lineno else f"L{node.lineno}"
                entries.append(f"# {line_tag}: class {node.name}\n")
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        kw = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                        entries.append(f"#   L{child.lineno}: {kw} {child.name}({_format_fn_sig(child)})\n")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                entries.append(f"# L{node.lineno}: {kw} {node.name}({_format_fn_sig(node)})\n")

    if not entries:
        return ""
    header = "# --- File symbol outline (1-based lines; use read_file for omitted ranges) ---\n"
    full = header + "".join(entries)
    if len(full) <= max_chars:
        return full

    kept: list[str] = []
    used = len(header)
    for idx, entry in enumerate(entries):
        remaining = len(entries) - idx - 1
        footer = f"# ... ({remaining} more symbols omitted)\n" if remaining > 0 else ""
        if used + len(entry) + len(footer) > max_chars:
            break
        kept.append(entry)
        used += len(entry)
    if not kept:
        return ""
    omitted = len(entries) - len(kept)
    footer = f"# ... ({omitted} more symbols omitted)\n" if omitted > 0 else ""
    return (header + "".join(kept) + footer)[:max_chars]


def _expand_span_window(
    lines: list[str], a_start_idx: int, a_end_idx: int, window_budget: int,
) -> tuple[int, int]:
    """Expand a half-open line span ``[a_start_idx, a_end_idx)`` within ``window_budget`` chars."""
    total_lines = len(lines)
    if total_lines == 0 or window_budget <= 0:
        return 0, 0
    a_start_idx = max(0, min(a_start_idx, total_lines - 1))
    a_end_idx = max(a_start_idx + 1, min(a_end_idx, total_lines))
    mid_idx = (a_start_idx + a_end_idx - 1) // 2

    anchor_chars = sum(len(lines[idx]) for idx in range(a_start_idx, a_end_idx))
    if anchor_chars <= window_budget:
        start_idx = a_start_idx
        end_idx = a_end_idx
        rem = window_budget - anchor_chars
        before_budget = int(rem * 0.35)
        after_budget = rem - before_budget
        before_used = 0
        while start_idx > 0 and before_used + len(lines[start_idx - 1]) <= before_budget:
            start_idx -= 1
            before_used += len(lines[start_idx])
        after_used = 0
        while end_idx < total_lines and after_used + len(lines[end_idx]) <= after_budget + (before_budget - before_used):
            after_used += len(lines[end_idx])
            end_idx += 1
        total_used = anchor_chars + before_used + after_used
        while start_idx > 0 and total_used + len(lines[start_idx - 1]) <= window_budget:
            start_idx -= 1
            total_used += len(lines[start_idx])
        while end_idx < total_lines and total_used + len(lines[end_idx]) <= window_budget:
            total_used += len(lines[end_idx])
            end_idx += 1
        return start_idx, end_idx

    before_budget = int(window_budget * 0.35)
    after_budget = window_budget - before_budget
    start_idx = mid_idx
    before_used = 0
    while start_idx > 0 and before_used + len(lines[start_idx - 1]) <= before_budget:
        start_idx -= 1
        before_used += len(lines[start_idx])
    end_idx = mid_idx
    after_used = 0
    while end_idx < total_lines and after_used + len(lines[end_idx]) <= after_budget + (before_budget - before_used):
        after_used += len(lines[end_idx])
        end_idx += 1
    total_used = before_used + after_used
    while start_idx > 0 and total_used + len(lines[start_idx - 1]) <= window_budget:
        start_idx -= 1
        total_used += len(lines[start_idx])
    return start_idx, end_idx


def _expand_line_window(lines: list[str], center_idx: int, window_budget: int) -> tuple[int, int]:
    """Expand a window around ``center_idx`` within ``window_budget`` chars."""
    return _expand_span_window(lines, center_idx, center_idx + 1, window_budget)


def _extract_anchored_excerpt(
    contents: str, budget: int, query_text: str, *, is_python: bool = False, max_windows: int = 3,
) -> tuple[str, int, int, int]:
    """Extract up to ``max_windows`` keyword-anchored line windows within ``budget`` chars."""
    lines = contents.splitlines(keepends=True)
    total_lines = len(lines)
    if total_lines == 0 or budget <= 0:
        return "", 1, 1, total_lines

    tokens = [
        tok for tok in dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query_text))
        if tok.lower() not in _EXCERPT_STOPWORDS
    ]
    df: dict[str, int] = {}
    if tokens:
        lower_lines = [ln.lower() for ln in lines]
        for tok in tokens:
            low = tok.lower()
            count = sum(1 for ln in lower_lines if low in ln)
            if count > 0:
                df[low] = count

    decl_re = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
    scored_lines: list[tuple[float, int]] = []
    if df:
        lower_tokens = [tok.lower() for tok in tokens]
        for idx, raw_line in enumerate(lines):
            low_line = raw_line.lower()
            score = 0.0
            for tok in tokens:
                low = tok.lower()
                if low in df and low in low_line:
                    weight = 10.0 / df[low]
                    if tok in raw_line:
                        weight *= 2.0
                    score += weight
            if score > 0.0:
                decl_match = decl_re.match(raw_line)
                if decl_match:
                    score *= 1.5
                    decl_low = decl_match.group(1).lower()
                    if any(lt == decl_low for lt in lower_tokens):
                        score += 10.0
                    elif any(lt in decl_low for lt in lower_tokens):
                        score += 5.0
                scored_lines.append((score, idx))

    # Break score ties strictly in favor of earlier definitions in the file.
    scored_lines.sort(key=lambda pair: (-pair[0], pair[1]))
    min_gap = max(30, min(80, total_lines // 6))
    anchors: list[int] = []
    for _, idx in scored_lines:
        if all(abs(idx - existing) >= min_gap for existing in anchors):
            anchors.append(idx)
            if len(anchors) >= max(1, max_windows):
                break
    if not anchors:
        anchors = [0]

    outline_budget = min(1_600, int(budget * 0.20)) if is_python else 0
    outline = _python_symbol_outline(contents, max_chars=outline_budget) if outline_budget >= 200 else ""

    range_sample = ", ".join(f"{total_lines}-{total_lines}" for _ in anchors)
    reserve_header = len(f"# [EXCERPT: lines {range_sample} of {total_lines}; file truncated to fit budget]\n")
    sep_sample = f"# ... [lines {total_lines}-{total_lines} omitted; use read_file to inspect] ...\n"
    sep_reserve = len(sep_sample) * max(0, len(anchors) - 1)
    content_budget = budget - reserve_header - len(outline) - sep_reserve
    if content_budget <= 120 and outline:
        outline = ""
        content_budget = budget - reserve_header - sep_reserve
    if content_budget <= 120:
        first_idx = anchors[0]
        header = f"# [EXCERPT: lines {first_idx + 1}-{first_idx + 1} of {total_lines}; file truncated to fit budget]\n"
        clipped = lines[first_idx][:max(0, budget - len(header))]
        return header + clipped, first_idx + 1, first_idx + 1, total_lines

    win_budget = max(1, content_budget // len(anchors))
    raw_windows = [_expand_line_window(lines, anchor_idx, win_budget) for anchor_idx in anchors]
    raw_windows = [(s, e) for s, e in raw_windows if e > s]
    if not raw_windows:
        first_idx = anchors[0]
        header = f"# [EXCERPT: lines {first_idx + 1}-{first_idx + 1} of {total_lines}; file truncated to fit budget]\n"
        clipped = lines[first_idx][:max(0, budget - len(header))]
        return header + clipped, first_idx + 1, first_idx + 1, total_lines

    raw_windows.sort(key=lambda span: (span[0], span[1]))
    merged: list[list[int]] = []
    for s_idx, e_idx in raw_windows:
        if merged and s_idx <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e_idx)
        else:
            merged.append([s_idx, e_idx])

    body_parts: list[str] = []
    for win_idx, (s_idx, e_idx) in enumerate(merged):
        if win_idx > 0:
            prev_end = merged[win_idx - 1][1]
            if body_parts and not body_parts[-1].endswith("\n"):
                body_parts.append("\n")
            body_parts.append(
                f"# ... [lines {prev_end + 1}-{s_idx} omitted; use read_file to inspect] ...\n"
            )
        body_parts.append("".join(lines[s_idx:e_idx]))
    body = "".join(body_parts)

    ranges_str = ", ".join(f"{s + 1}-{e}" for s, e in merged)
    header = f"# [EXCERPT: lines {ranges_str} of {total_lines}; file truncated to fit budget]\n"
    max_body = max(0, budget - len(header) - len(outline))
    if len(body) > max_body:
        body = body[:max_body]
    return header + outline + body, merged[0][0] + 1, merged[-1][1], total_lines


def _normalize_rel_path(path: str) -> str:
    return path.replace("\\", "/").strip().lstrip("./")


def _observed_target_anchors(observations: Any, path: str) -> tuple[list[tuple[int, int]], list[int]]:
    """Extract observed read_file line ranges and search_code line hits for ``path``."""
    if not isinstance(observations, list) or not observations:
        return [], []
    target_norm = _normalize_rel_path(path)
    read_ranges: list[tuple[int, int]] = []
    search_lines: list[int] = []
    for item in observations:
        if not isinstance(item, dict):
            continue
        action_type = item.get("action_type")
        summary = str(item.get("summary") or "")
        if action_type == "read_file":
            obs_target = _normalize_rel_path(str(item.get("target") or ""))
            if obs_target != target_norm:
                continue
            match = re.search(r"\(lines\s+(\d+)-(\d+)\s+of\s+\d+", summary)
            if match:
                s_line, e_line = int(match.group(1)), int(match.group(2))
                if s_line >= 1 and e_line >= s_line:
                    read_ranges.append((s_line, e_line))
                continue
            key = str(item.get("key") or "")
            if key.startswith("read_file:"):
                parts = key.rsplit(":", 2)
                if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                    s_line, e_line = int(parts[1]), int(parts[2])
                    if s_line >= 1 and e_line >= s_line:
                        read_ranges.append((s_line, e_line))
        elif action_type == "search_code":
            for raw_line in summary.splitlines():
                match = re.match(r"^([^\r\n:]+):(\d+):", raw_line)
                if not match:
                    continue
                if _normalize_rel_path(match.group(1)) == target_norm:
                    lineno = int(match.group(2))
                    if lineno >= 1:
                        search_lines.append(lineno)
    return read_ranges, search_lines


def _extract_line_anchored_excerpt(
    contents: str, budget: int, anchor_start: int, anchor_end: int, *, is_python: bool = False,
) -> tuple[str, int, int, int]:
    """Extract a contiguous line window centered around 1-based ``[anchor_start, anchor_end]``."""
    lines = contents.splitlines(keepends=True)
    total_lines = len(lines)
    if total_lines == 0 or budget <= 0:
        return "", 1, 1, total_lines

    clamped_start = max(1, min(anchor_start, total_lines))
    clamped_end = max(clamped_start, min(anchor_end, total_lines))
    a_start_idx = clamped_start - 1
    a_end_idx = clamped_end
    mid_idx = (a_start_idx + a_end_idx - 1) // 2

    outline_budget = min(1_600, int(budget * 0.20)) if is_python else 0
    outline = _python_symbol_outline(contents, max_chars=outline_budget) if outline_budget >= 200 else ""

    reserve_header = len(f"# [EXCERPT: lines {total_lines}-{total_lines} of {total_lines}; file truncated to fit budget]\n")
    content_budget = budget - reserve_header - len(outline)
    if content_budget <= 120 and outline:
        outline = ""
        content_budget = budget - reserve_header
    if content_budget <= 120:
        header = f"# [EXCERPT: lines {clamped_start}-{clamped_start} of {total_lines}; file truncated to fit budget]\n"
        body = lines[a_start_idx][:max(0, budget - len(header))]
        return header + body, clamped_start, clamped_start, total_lines

    start_idx, end_idx = _expand_span_window(lines, a_start_idx, a_end_idx, content_budget)
    if end_idx <= start_idx:
        header = f"# [EXCERPT: lines {mid_idx + 1}-{mid_idx + 1} of {total_lines}; file truncated to fit budget]\n"
        clipped = lines[mid_idx][:max(0, budget - len(header))]
        return header + clipped, mid_idx + 1, mid_idx + 1, total_lines

    start_line = start_idx + 1
    end_line = end_idx
    header = f"# [EXCERPT: lines {start_line}-{end_line} of {total_lines}; file truncated to fit budget]\n"
    body = "".join(lines[start_idx:end_idx])
    max_body = max(0, budget - len(header) - len(outline))
    if len(body) > max_body:
        body = body[:max_body]
    return header + outline + body, start_line, end_line, total_lines


def _describe_expected_files(repository: RepositoryAdapter, expected_files: list[str]) -> str:
    """Format expected file paths with on-disk existence status for action error feedback."""
    if not expected_files:
        return "none"
    parts: list[str] = []
    for path in expected_files[:10]:
        try:
            exists = repository._path(path).is_file()
        except RepositoryError:
            exists = False
        parts.append(f"{path} (exists={exists})")
    return ", ".join(parts)


def record_inspection_observation(
    observations: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    max_items: int = 4,
    max_total_chars: int = 12_000,
) -> tuple[list[dict[str, Any]], bool]:
    """Append a bounded, deduplicated read-only observation summary and report novelty."""
    key = str(entry.get("key") or "")
    existing_keys = {str(item.get("key") or "") for item in observations if isinstance(item, dict)}
    is_new_unique = bool(key) and key not in existing_keys

    summary = str(entry.get("summary") or "")
    if len(summary) > max_total_chars:
        summary = summary[: max_total_chars - 20].rstrip() + "\n... [truncated]"
    normalized = {**entry, "key": key, "summary": summary}

    updated = [dict(item) for item in observations if isinstance(item, dict) and str(item.get("key") or "") != key]
    updated.append(normalized)
    while len(updated) > max_items:
        updated.pop(0)
    while len(updated) > 1 and sum(len(str(item.get("summary") or "")) for item in updated) > max_total_chars:
        updated.pop(0)
    return updated, is_new_unique


def _observation_key(action: "Action") -> str:
    if action.type == "read_file":
        return f"read_file:{action.path}:{action.start_line or 1}:{action.end_line or ''}"
    return f"search_code:{action.query}:{action.path_prefix or ''}:{action.max_matches or 25}"


# ---------------------------------------------------------------------------
# Action schema
# ---------------------------------------------------------------------------

ALLOWED_ACTION_TYPES = PLAN_ACTION_TYPES | {"finish"}


@dataclass
class Action:
    type: str
    path: str | None = None
    content: str | None = None
    message: str | None = None
    edits: list[dict[str, str]] | None = None
    start_line: int | None = None
    end_line: int | None = None
    query: str | None = None
    path_prefix: str | None = None
    max_matches: int | None = None

    @classmethod
    def validate(cls, value: dict[str, object]) -> "Action":
        """Parse and validate an action dict from the provider.

        Raises ``ValueError`` on malformed input.
        """
        if not isinstance(value, dict):
            raise ActionValidationError("action payload must be a JSON object")
        kind = value.get("type")
        if not isinstance(kind, str) or kind not in ALLOWED_ACTION_TYPES:
            raise ActionValidationError(f"unknown action type: {kind}")
        if kind == "write_file":
            if not isinstance(value.get("path"), str) or not value["path"]:
                raise ActionValidationError("write_file action requires a non-empty 'path'")
            if not isinstance(value.get("content"), str):
                raise ActionValidationError("write_file action requires a string 'content'")
            return cls(kind, value["path"], value["content"])
        if kind == "edit_file":
            if not isinstance(value.get("path"), str) or not value["path"]:
                raise ActionValidationError("edit_file action requires a non-empty 'path'")
            edits = value.get("edits")
            if not isinstance(edits, list):
                raise ActionValidationError("edit_file action 'edits' must be a list")
            if not edits:
                raise ActionValidationError("edit_file action requires a non-empty 'edits' list")
            normalized_edits: list[dict[str, str]] = []
            for index, edit in enumerate(edits):
                if not isinstance(edit, dict):
                    raise ActionValidationError(f"edit_file edit {index} must be an object")
                if not isinstance(edit.get("old_text"), str) or not edit["old_text"]:
                    raise ActionValidationError(f"edit_file edit {index} requires a non-empty 'old_text'")
                if not isinstance(edit.get("new_text"), str):
                    raise ActionValidationError(f"edit_file edit {index} requires a string 'new_text'")
                normalized_edits.append({"old_text": edit["old_text"], "new_text": edit["new_text"]})
            if all(
                edit["old_text"].replace("\r\n", "\n") == edit["new_text"].replace("\r\n", "\n")
                for edit in normalized_edits
            ):
                raise ActionValidationError("no-op edit: new_text is identical to old_text")
            return cls(kind, path=value["path"], edits=normalized_edits)
        if kind == "read_file":
            if not isinstance(value.get("path"), str) or not value["path"].strip():
                raise ActionValidationError("read_file action requires a non-empty 'path'")
            start_line = value.get("start_line", 1)
            if start_line is None:
                start_line = 1
            if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
                raise ActionValidationError("read_file action 'start_line' must be an integer >= 1")
            end_line = value.get("end_line")
            if end_line is not None and (
                isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < start_line
            ):
                raise ActionValidationError("read_file action 'end_line' must be an integer >= start_line")
            return cls(kind, path=value["path"].strip(), start_line=start_line, end_line=end_line)
        if kind == "search_code":
            if not isinstance(value.get("query"), str) or not value["query"].strip():
                raise ActionValidationError("search_code action requires a non-empty 'query'")
            raw_prefix = value.get("path_prefix")
            if raw_prefix is not None and not isinstance(raw_prefix, str):
                raise ActionValidationError("search_code action 'path_prefix' must be a string")
            path_prefix = raw_prefix.strip() if isinstance(raw_prefix, str) and raw_prefix.strip() else None
            max_matches = value.get("max_matches", 25)
            if max_matches is None:
                max_matches = 25
            if isinstance(max_matches, bool) or not isinstance(max_matches, int) or max_matches < 1:
                raise ActionValidationError("search_code action 'max_matches' must be an integer >= 1")
            return cls(kind, query=value["query"], path_prefix=path_prefix, max_matches=max_matches)
        if kind == "finish":
            return cls(kind, message=str(value.get("message", "")))
        raise ActionValidationError("provider returned an invalid action schema")


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

class Executor:
    def __init__(self, repository: RepositoryAdapter, provider: LLMProvider, journal=None, telemetry=None,
                 round_number: int | None = None, context_mode: str = "baseline"):
        if context_mode not in {"baseline", "compact", "adaptive"}:
            raise ValueError("context_mode must be 'baseline', 'compact', or 'adaptive'")
        self.repository = repository
        self.provider = provider
        self.journal = journal
        self.telemetry = telemetry
        self.round_number = round_number
        self.context_mode = context_mode

    def eligible_step(self, state: TaskState) -> PlanStep | None:
        """Return the next step whose dependencies are all completed."""
        if state.plan is None:
            return None
        for step in state.plan.steps:
            if step.status == StepStatus.PENDING and all(
                dep in state.completed_steps for dep in step.dependencies
            ):
                return step
        return None

    def execute_next(
        self, state: TaskState, snapshot: RepositorySnapshot, observations: ObservationBundle,
    ) -> bool:
        """Execute the next eligible step.  Returns True if a step was executed."""
        state.transient["context_mode"] = self.context_mode
        if self.context_mode == "adaptive":
            from .context import resolve_adaptive_context_tier
            tier, reason = resolve_adaptive_context_tier(
                state.budget.actual_tokens + state.budget.estimated_tokens,
                state.budget.max_token_estimate,
                int(state.transient.get("round_index", 1)),
                int(state.transient.get("replan_count", 0)),
                bool(state.transient.get("last_verification_failed", False)),
            )
            state.transient.update(adaptive_tier=tier, adaptive_reason=reason)
            state.transient.setdefault("adaptive_tiers_used", []).append(tier)
            self._last_adaptive_tier, self._last_adaptive_reason = tier, reason
        step = self.eligible_step(state)
        if step is None:
            return False

        # Mark in-progress
        step.status = StepStatus.IN_PROGRESS
        step.attempts += 1

        # Budget: LLM call
        state.budget.check("llm")

        # Build bounded context — keep full snapshot file list for provider path scoring
        context = replace(
            snapshot,
            files=snapshot.files,
            instructions={k: v[:8000] for k, v in list(snapshot.instructions.items())[:8]},
            git_status=snapshot.git_status[:2000],
            baseline_status=snapshot.baseline_status[:2000],
        )
        target_file_contents: dict[str, str] = {}
        target_file_notes: dict[str, str] = {}
        remaining_chars = 12_000
        query_parts = [state.issue.title, state.issue.description, step.objective, *step.acceptance_checks]
        for err_key in ("last_action_validation_error", "last_action_error"):
            err_rec = state.transient.get(err_key)
            if isinstance(err_rec, dict) and err_rec.get("step_id") in (None, step.step_id):
                query_parts.append(str(err_rec.get("message") or err_rec.get("error") or ""))
        query_text = "\n".join(query_parts)

        readable_files: list[tuple[str, str]] = []
        if step.action_type not in READ_ONLY_ACTION_TYPES:
            for path in step.expected_files[:10]:
                try:
                    contents = self.repository.read_file(path)
                    readable_files.append((path, contents))
                except (RepositoryError, UnicodeError, OSError) as exc:
                    if isinstance(exc, UnicodeError):
                        target_file_notes[path] = f"unreadable: binary or non-UTF-8 file ({exc})"
                        continue
                    try:
                        resolved = self.repository._path(path)
                    except RepositoryError:
                        target_file_notes[path] = f"unreadable: {exc}"
                    else:
                        if not resolved.is_file():
                            target_file_notes[path] = "file does not exist on disk (new file or wrong path)"
                        elif resolved.stat().st_size > self.repository.max_file_bytes:
                            target_file_notes[path] = (
                                f"unreadable: file size {resolved.stat().st_size} bytes exceeds "
                                f"max_file_bytes ({self.repository.max_file_bytes})"
                            )
                        else:
                            target_file_notes[path] = f"unreadable: {exc}"

        allocated: dict[str, str] = {}
        pending = sorted(readable_files, key=lambda pair: len(pair[1]))
        observations_list = state.transient.get("inspection_observations")
        for idx, (path, contents) in enumerate(pending):
            read_ranges, search_lines = _observed_target_anchors(observations_list, path)
            total_lines = len(contents.splitlines())
            if read_ranges:
                obs_start, obs_end = read_ranges[-1]
                if total_lines > 0 and obs_start <= 1 and obs_end >= total_lines:
                    target_file_notes[path] = (
                        f"omitted duplicate: full file already shown in Recent Inspection Observations "
                        f"(lines {obs_start}-{obs_end} of {total_lines})"
                    )
                    continue
            if remaining_chars <= 0:
                target_file_notes[path] = f"omitted: target file character budget exhausted ({len(contents)} chars)"
                continue
            files_left = len(pending) - idx
            file_budget = remaining_chars if files_left == 1 else max(1, remaining_chars // files_left)
            file_budget = min(file_budget, remaining_chars)
            is_python = path.lower().endswith(".py")
            if read_ranges and len(contents) > min(file_budget, 4_000):
                obs_start, obs_end = read_ranges[-1]
                obs_window_budget = min(file_budget, 4_000)
                excerpt, start_line, end_line, total_lines = _extract_line_anchored_excerpt(
                    contents, obs_window_budget, obs_start, obs_end, is_python=is_python,
                )
                allocated[path] = excerpt
                remaining_chars -= len(excerpt)
                target_file_notes[path] = (
                    f"excerpt (lines {start_line}-{end_line} of {total_lines}; "
                    f"anchored to recent read_file lines {obs_start}-{obs_end}; "
                    f"truncated from {len(contents)} to {len(excerpt)} chars)"
                )
            elif not read_ranges and search_lines and len(contents) > file_budget:
                anchor_start = min(search_lines)
                anchor_end = min(max(search_lines), anchor_start + 80)
                excerpt, start_line, end_line, total_lines = _extract_line_anchored_excerpt(
                    contents, file_budget, anchor_start, anchor_end, is_python=is_python,
                )
                allocated[path] = excerpt
                remaining_chars -= len(excerpt)
                target_file_notes[path] = (
                    f"excerpt (lines {start_line}-{end_line} of {total_lines}; "
                    f"anchored to search_code line {anchor_start}; "
                    f"truncated from {len(contents)} to {len(excerpt)} chars)"
                )
            elif len(contents) <= file_budget:
                allocated[path] = contents
                remaining_chars -= len(contents)
            else:
                excerpt, start_line, end_line, total_lines = _extract_anchored_excerpt(
                    contents, file_budget, query_text, is_python=is_python,
                )
                allocated[path] = excerpt
                remaining_chars -= len(excerpt)
                target_file_notes[path] = (
                    f"excerpt (lines {start_line}-{end_line} of {total_lines}; "
                    f"truncated from {len(contents)} to {len(excerpt)} chars)"
                )

        for path, _ in readable_files:
            if path in allocated:
                target_file_contents[path] = allocated[path]
        context = replace(
            context,
            target_file_contents=target_file_contents,
            target_file_notes=target_file_notes,
        )
        issue = replace(
            state.issue,
            title=state.issue.title[:500],
            description=state.issue.description[:4000],
            acceptance_criteria=[item[:500] for item in state.issue.acceptance_criteria[:20]],
        )

        # Token estimate
        estimate = len(repr((issue, step, context.files[:100], context.instructions,
                             context.target_file_contents))) // 4
        estimate = max(1, estimate)
        state.budget.check("tokens", estimate)
        state.budget.record("llm")
        state.budget.record("tokens", max(1, estimate))

        # Call provider
        invocation_started = perf_counter()
        try:
            provider_response = self.provider.propose_action(issue, step, context, state)
        except Exception as exc:
            usage = {
                "purpose": "action", "success": False,
                "provider": type(self.provider).__name__,
                "estimated_tokens": estimate,
                "error": f"{type(exc).__name__}: {exc}",
            }
            self._record_usage(state, usage)
            self._emit("llm_invocation_completed", {"role": "action", "success": False,
                "provider": type(self.provider).__name__, "token_measurement_source": "unavailable",
                "local_duration_ms": round((perf_counter() - invocation_started) * 1000, 3),
                "error": type(exc).__name__})
            raise
        if isinstance(provider_response, LLMResponse):
            usage = {
                "purpose": "action", "success": True,
                "provider": provider_response.provider,
                "model": provider_response.model,
                "usage_available": provider_response.usage_available,
                "latency_ms": provider_response.duration_ms,
                "done": provider_response.done,
                "done_reason": provider_response.done_reason,
                "thinking_present": bool(provider_response.thinking),
            }
            if provider_response.usage_available:
                usage.update({
                    "input_tokens": provider_response.prompt_tokens,
                    "output_tokens": provider_response.output_tokens,
                    "total_tokens": provider_response.total_tokens,
                })
            else:
                output_estimate = max(1, len(json.dumps(provider_response.content, default=str)) // 4)
                usage["estimated_tokens"] = estimate + output_estimate
            self._record_usage(state, usage)
            self._emit("llm_invocation_completed", {"role": "action", "success": True,
                "provider": provider_response.provider, "model": provider_response.model,
                "usage_available": provider_response.usage_available,
                "input_tokens": provider_response.prompt_tokens if provider_response.usage_available else None,
                "output_tokens": provider_response.output_tokens if provider_response.usage_available else None,
                "total_tokens": provider_response.total_tokens if provider_response.usage_available else None,
                "token_measurement_source": "provider_reported" if provider_response.usage_available else "estimated",
                "estimated_tokens": None if provider_response.usage_available else usage.get("estimated_tokens"),
                "provider_duration_ms": provider_response.duration_ms,
                "provider_duration_source": provider_response.duration_source,
                "effective_thinking": provider_response.effective_thinking,
                "reasoning_config": provider_response.reasoning_config,
                "local_duration_ms": round((perf_counter() - invocation_started) * 1000, 3),
                "local_duration_source": "locally_measured"})
            state.transient["last_llm_response"] = {
                "provider": provider_response.provider,
                "model": provider_response.model,
                "prompt_tokens": provider_response.prompt_tokens if provider_response.usage_available else None,
                "output_tokens": provider_response.output_tokens if provider_response.usage_available else None,
                "total_tokens": provider_response.total_tokens if provider_response.usage_available else None,
                "duration_ms": provider_response.duration_ms,
                "done": provider_response.done,
                "done_reason": provider_response.done_reason,
                "thinking_present": bool(provider_response.thinking),
                "usage_available": provider_response.usage_available,
                "effective_thinking": provider_response.effective_thinking,
                "reasoning_config": provider_response.reasoning_config,
            }
            if provider_response.usage_available:
                state.budget.record_actual_usage(
                    provider_response.prompt_tokens, provider_response.output_tokens,
                    replace_estimated=estimate,
                )
            else:
                state.budget.record_estimated_tokens(output_estimate)
            action_value = provider_response.content
        else:
            action_value = provider_response
            output_estimate = max(1, len(json.dumps(provider_response, default=str)) // 4)
            self._record_usage(state, {
                "purpose": "action", "success": True,
                "provider": type(self.provider).__name__, "usage_available": False,
                "estimated_tokens": estimate + output_estimate,
            })
            self._emit("llm_invocation_completed", {"role": "action", "success": True,
                "provider": type(self.provider).__name__, "token_measurement_source": "estimated",
                "estimated_tokens": estimate + output_estimate,
                "local_duration_ms": round((perf_counter() - invocation_started) * 1000, 3),
                "local_duration_source": "locally_measured"})
            state.budget.record_estimated_tokens(output_estimate)
        expected_files_desc = _describe_expected_files(self.repository, step.expected_files)
        try:
            action = Action.validate(action_value)
        except ActionValidationError as exc:
            failure = ActionValidationError(
                f"{exc}; expected action_type='{step.action_type}', expected_files=[{expected_files_desc}]",
                step_id=step.step_id,
            )
            state.transient.setdefault("action_validation_failures", []).append({
                "step_id": step.step_id,
                "error": str(failure),
                "action_type": action_value.get("type") if isinstance(action_value, dict) else None,
            })
            self._emit("action_validation_failed", {
                "step_id": step.step_id,
                "error": str(failure),
                "action_type": action_value.get("type") if isinstance(action_value, dict) else None,
            })
            raise failure from exc
        if action.type != "finish" and action.type != step.action_type:
            failure = ActionValidationError(
                f"action type '{action.type}' does not match planned action_type '{step.action_type}'; "
                f"expected action_type='{step.action_type}', expected_files=[{expected_files_desc}]",
                step_id=step.step_id,
            )
            state.transient.setdefault("action_validation_failures", []).append({
                "step_id": step.step_id, "error": str(failure), "action_type": action.type,
            })
            self._emit("action_validation_failed", {
                "step_id": step.step_id, "error": str(failure), "action_type": action.type,
            })
            raise failure
        state.transient.pop("last_action_validation_error", None)
        state.transient["last_action"] = asdict(action)
        state.transient.setdefault("generated_actions", []).append(asdict(action))

        if action.type == "finish":
            state.transient["provider_message"] = action.message
            state.transient["finish_requested"] = {
                "step_id": step.step_id,
                "message": action.message or "",
            }
            step.status = StepStatus.SKIPPED
            return False

        # Tool action
        state.budget.record("tool")
        if action.type in READ_ONLY_ACTION_TYPES:
            action_id = uuid4().hex
            action_started = perf_counter()
            self._emit("tool_action_started", {
                "action_id": action_id, "step_id": step.step_id,
                "action_type": action.type, "path": action.path, "query": action.query,
            })
            try:
                if action.type == "read_file":
                    output = self.repository.read_file_range(
                        action.path or "",
                        start_line=action.start_line or 1,
                        end_line=action.end_line,
                    )
                else:
                    output = self.repository.search_code(
                        action.query or "",
                        path_prefix=action.path_prefix,
                        max_matches=action.max_matches or 25,
                    )
                result = ToolResult(action.type, True, stdout=output, changed_files=[])
            except RepositoryError as exc:
                result = ToolResult(action.type, False, stderr=str(exc), changed_files=[])
            self._emit("tool_action_completed", {
                "action_id": action_id, "step_id": step.step_id,
                "action_type": action.type, "success": result.success, "exit_code": result.exit_code,
                "timed_out": result.timed_out, "changed_files": [],
                "local_duration_ms": round((perf_counter() - action_started) * 1000, 3),
                "duration_source": "locally_measured",
            })
            observations.results.append(result)
            observations.execution_records.append(ExecutionRecord(
                step_id=step.step_id,
                expected_files=list(step.expected_files),
                action=asdict(action),
                before_content=None,
                tool_result=result,
            ))
            if result.success:
                obs_key = _observation_key(action)
                updated_obs, _ = record_inspection_observation(
                    state.transient.get("inspection_observations", []),
                    {
                        "key": obs_key,
                        "action_type": action.type,
                        "target": action.path or action.query or "",
                        "summary": result.stdout,
                    },
                )
                state.transient["inspection_observations"] = updated_obs
                state.transient.setdefault("round_observation_keys", []).append(obs_key)
                step.status = StepStatus.COMPLETED
                step.evidence_refs.append(f"{action.type}:{action.path or action.query}")
                state.completed_steps.append(step.step_id)
                state.transient.pop("last_action_error", None)
                state.transient.pop("last_action_validation_error", None)
            else:
                step.status = StepStatus.FAILED
                state.transient["last_action_error"] = {
                    "step_id": step.step_id,
                    "operation": action.type,
                    "path": action.path or action.query,
                    "error": result.stderr or f"{action.type} failed",
                }
            state.transient["last_step"] = step.step_id
            return True

        before_content = None
        if action.type == "edit_file":
            try:
                before_content = self.repository.read_file(action.path or "")
            except RepositoryError:
                pass
        action_id = uuid4().hex
        action_started = perf_counter()
        self._emit("tool_action_started", {"action_id": action_id, "step_id": step.step_id,
            "action_type": action.type, "path": action.path})
        if self.journal is not None:
            # Must succeed before the mutation is permitted.
            self.journal.intent(action_id, state, step, asdict(action), before_content)
        try:
            if action.type == "edit_file":
                result = self.repository.edit_file(action.path or "", action.edits or [])
            else:
                result = self.repository.write_file(action.path or "", action.content or "")
        except Exception as exc:
            if self.journal is not None:
                self.journal.outcome(action_id, state, "ambiguous", None, step_id=step.step_id)
            self._emit("tool_action_completed", {"action_id": action_id, "step_id": step.step_id,
                "action_type": action.type, "success": False, "error": type(exc).__name__,
                "local_duration_ms": round((perf_counter() - action_started) * 1000, 3),
                "duration_source": "locally_measured"})
            raise
        if self.journal is not None:
            self.journal.outcome(action_id, state, "succeeded" if result.success else "failed", result, step_id=step.step_id)
        self._emit("tool_action_completed", {"action_id": action_id, "step_id": step.step_id,
            "action_type": action.type, "success": result.success, "exit_code": result.exit_code,
            "timed_out": result.timed_out, "changed_files": result.changed_files,
            "local_duration_ms": round((perf_counter() - action_started) * 1000, 3),
            "duration_source": "locally_measured"})
        observations.results.append(result)
        observations.execution_records.append(ExecutionRecord(
            step_id=step.step_id,
            expected_files=list(step.expected_files),
            action=asdict(action),
            before_content=before_content,
            tool_result=result,
        ))

        # Evaluate basic acceptance checks
        checks_passed = self._evaluate_acceptance(step, result)

        if checks_passed:
            step.status = StepStatus.COMPLETED
            step.evidence_refs.append(f"{action.type}:{action.path}")
            state.completed_steps.append(step.step_id)
            state.transient.pop("last_action_error", None)
            state.transient.pop("last_action_validation_error", None)
        else:
            step.status = StepStatus.FAILED
            state.transient["last_action_error"] = {
                "step_id": step.step_id,
                "operation": action.type,
                "path": action.path,
                "error": result.stderr or f"step acceptance check failed for {action.path}",
            }

        state.transient["last_step"] = step.step_id
        return True

    @staticmethod
    def _record_usage(state: TaskState, usage: dict) -> None:
        state.transient.setdefault("llm_usage", []).append(usage)
        state.transient["last_llm_usage"] = usage

    def _emit(self, event_type: str, payload: dict) -> None:
        if self.telemetry is not None:
            if event_type == "llm_invocation_completed":
                payload["role"] = "executor"
                payload["stage"] = "execution"
                payload["model"] = getattr(self.provider, "model", payload.get("model"))
                payload["thinking"] = getattr(self.provider, "thinking_level", getattr(self.provider, "think", None))
                payload["context_mode"] = self.context_mode
            if self.context_mode == "adaptive":
                payload["adaptive_tier"] = getattr(self, "_last_adaptive_tier", None)
                payload["adaptive_reason"] = getattr(self, "_last_adaptive_reason", None)
            self.telemetry.emit(event_type, payload, round_number=self.round_number)

    @staticmethod
    def _evaluate_acceptance(step: PlanStep, result: ToolResult) -> bool:
        """Check basic step acceptance criteria against the tool result.

        For Phase 3 this is limited to checking that the write succeeded
        and the expected files were produced.  Full acceptance evaluation
        (test results, syntax checks, etc.) belongs to Phase 4.
        """
        if not result.success:
            return False
        # If expected_files are listed, check the write produced one of them
        if step.expected_files and result.changed_files:
            produced = {f.replace("\\", "/") for f in result.changed_files}
            expected = {f.replace("\\", "/") for f in step.expected_files}
            if not produced & expected:
                return False
        return True
