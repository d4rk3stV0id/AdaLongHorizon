from __future__ import annotations

from difflib import SequenceMatcher
import os
from pathlib import Path

from ..errors import RepositoryError
from ..models import RepositorySnapshot, ToolResult
from .command_runner import CommandRunner


def _nearest_candidate_hint(content_lines: list[str], old_lines: list[str]) -> str:
    """Return a concise line hint when ``old_text`` fails to match."""
    if not old_lines or not content_lines:
        return ""
    if len(old_lines) >= 2:
        first_anchor = next(
            ((idx, line.strip()) for idx, line in enumerate(old_lines) if len(line.strip()) >= 6),
            None,
        )
        if first_anchor is not None:
            anchor_offset, anchor_stripped = first_anchor
            candidate_starts = [
                idx - anchor_offset
                for idx, raw_line in enumerate(content_lines)
                if raw_line.strip() == anchor_stripped and 0 <= idx - anchor_offset < len(content_lines)
            ]
            if candidate_starts:
                def _match_score(start: int) -> tuple[int, int]:
                    matched = sum(
                        1
                        for k, old_line in enumerate(old_lines)
                        if start + k < len(content_lines)
                        and content_lines[start + k].rstrip(" \t\r\n") == old_line.rstrip(" \t")
                    )
                    return matched, -start

                best_start = max(candidate_starts, key=_match_score)
                for k, old_line in enumerate(old_lines):
                    file_idx = best_start + k
                    if file_idx >= len(content_lines):
                        return f" (first mismatch at line {file_idx + 1}: file ends before {old_line[:80]!r})"
                    file_line = content_lines[file_idx].rstrip("\r\n")
                    if file_line != old_line:
                        return (
                            f" (first mismatch at line {file_idx + 1}: "
                            f"file has {file_line[:80]!r}, old_text has {old_line[:80]!r})"
                        )

    anchors = [line.strip() for line in old_lines if len(line.strip()) >= 6]
    if not anchors:
        return ""
    anchor = max(anchors, key=len)
    best_line = 0
    best_score = 0.0
    best_text = ""
    for idx, raw_line in enumerate(content_lines, start=1):
        candidate = raw_line.strip()
        if not candidate:
            continue
        if anchor in candidate or candidate in anchor:
            score = 0.95
        else:
            score = SequenceMatcher(None, anchor[:120], candidate[:120]).ratio()
        if score > best_score:
            best_score = score
            best_line = idx
            best_text = candidate
    if best_line and best_score >= 0.55:
        preview = best_text[:80] + ("..." if len(best_text) > 80 else "")
        return f" (nearest candidate at line {best_line}: {preview!r})"
    return ""


def _resolve_edit_span(content: str, old_text: str, index: int) -> tuple[int, int]:
    """Find a unique span for ``old_text`` via exact match or unique trailing-ws line match."""
    old_norm_text = old_text.replace("\r\n", "\n")
    positions: list[int] = []
    pos = content.find(old_norm_text)
    while pos >= 0:
        positions.append(pos)
        pos = content.find(old_norm_text, pos + 1)
    if len(positions) == 1:
        return positions[0], positions[0] + len(old_norm_text)
    if len(positions) > 1:
        line_nums = ", ".join(str(content[:p].count("\n") + 1) for p in positions)
        raise ValueError(
            f"edit {index} old_text was found multiple times ({len(positions)} matches) "
            f"at lines {line_nums}; include more surrounding lines"
        )

    content_lines = content.splitlines(keepends=True)
    old_lines = old_norm_text.splitlines()
    if old_lines and any(line.strip() for line in old_lines):
        line_starts: list[int] = []
        offset = 0
        for raw_line in content_lines:
            line_starts.append(offset)
            offset += len(raw_line)
        old_stripped = [line.rstrip(" \t") for line in old_lines]
        old_ends_nl = old_norm_text.endswith("\n")
        span_len = len(old_stripped)
        matched_starts: list[int] = []
        for idx in range(len(content_lines) - span_len + 1):
            if old_ends_nl and not content_lines[idx + span_len - 1].endswith("\n"):
                continue
            if all(content_lines[idx + k].rstrip(" \t\r\n") == old_stripped[k] for k in range(span_len)):
                matched_starts.append(idx)
        if len(matched_starts) == 1:
            s_idx = matched_starts[0]
            e_idx = s_idx + span_len - 1
            start = line_starts[s_idx]
            tail = content_lines[e_idx] if old_ends_nl else content_lines[e_idx].rstrip("\r\n")
            return start, line_starts[e_idx] + len(tail)
        if len(matched_starts) > 1:
            line_nums = ", ".join(str(idx + 1) for idx in matched_starts)
            raise ValueError(
                f"edit {index} old_text was found multiple times ({len(matched_starts)} trailing-whitespace matches) "
                f"at lines {line_nums}; include more surrounding lines"
            )

    hint = _nearest_candidate_hint(content_lines, old_lines)
    raise ValueError(f"edit {index} old_text was not found in target file{hint}")


def apply_text_edits(content: str, edits: list[dict[str, str]]) -> str:
    """Validate and apply non-overlapping edits atomically to normalized LF content."""
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits must be a non-empty list")
    content = content.replace("\r\n", "\n")
    ranges: list[tuple[int, int, str]] = []
    for index, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise ValueError(f"edit {index} must be an object")
        old_text = edit.get("old_text")
        new_text = edit.get("new_text")
        if not isinstance(old_text, str) or not old_text:
            raise ValueError(f"edit {index} old_text must be a non-empty string")
        if not isinstance(new_text, str):
            raise ValueError(f"edit {index} new_text must be a string")
        start, end = _resolve_edit_span(content, old_text, index)
        ranges.append((start, end, new_text.replace("\r\n", "\n")))

    if all(
        edit["old_text"].replace("\r\n", "\n") == edit["new_text"].replace("\r\n", "\n")
        for edit in edits
    ):
        raise ValueError("no-op edit: new_text is identical to old_text")

    ordered_ranges = sorted(ranges, key=lambda item: item[0])
    for previous, current in zip(ordered_ranges, ordered_ranges[1:]):
        if current[0] < previous[1]:
            raise ValueError("requested edit ranges overlap")

    updated = content
    for start, end, replacement in sorted(ranges, key=lambda item: item[0], reverse=True):
        updated = updated[:start] + replacement + updated[end:]
    return updated


class RepositoryAdapter:
    """Bounded filesystem and Git operations behind a small replaceable interface."""

    INSTRUCTION_NAMES = ("AGENTS.md", "README.md", "CONTRIBUTING.md")
    IGNORED = {
        ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
        ".agent-state", ".ada_artifacts", "node_modules",
        ".tox", ".eggs", ".mypy_cache", ".ruff_cache",
    }

    def __init__(self, root: str | Path, max_file_bytes: int = 500_000,
                 max_snapshot_files: int = 2500, timeout: float = 30.0):
        candidate = Path(root).resolve(strict=True)
        if not candidate.is_dir():
            raise RepositoryError("workspace must be a directory")
        self.root = candidate
        self.max_file_bytes = max_file_bytes
        self.max_snapshot_files = max_snapshot_files
        self.runner = CommandRunner(candidate, timeout)

    def _path(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise RepositoryError("path must be relative to the workspace")
        candidate = self.root / path
        if any(part.is_symlink() for part in [candidate, *candidate.parents] if part != self.root.parent):
            raise RepositoryError("symlink paths are not permitted")
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root):
            raise RepositoryError("path escapes the workspace")
        return resolved

    def read_file(self, relative: str) -> str:
        path = self._path(relative)
        if not path.is_file() or path.stat().st_size > self.max_file_bytes:
            raise RepositoryError("file is missing or exceeds the read limit")
        return path.read_text(encoding="utf-8")

    def read_file_range(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        max_lines: int = 200,
        max_chars: int = 12_000,
    ) -> str:
        """Read a bounded 1-based line range from a repository-relative text file."""
        if not isinstance(path, str) or not path.strip():
            raise RepositoryError("path must be a non-empty string")
        if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
            raise RepositoryError("start_line must be an integer >= 1")
        if end_line is not None and (
            isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < start_line
        ):
            raise RepositoryError("end_line must be an integer >= start_line")
        if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
            raise RepositoryError("max_lines must be an integer >= 1")
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise RepositoryError("max_chars must be an integer >= 1")

        target = self._path(path)
        if not target.is_file():
            raise RepositoryError(f"target file does not exist: {path}")
        if target.stat().st_size > self.max_file_bytes:
            raise RepositoryError(
                f"target file exceeds the read limit ({self.max_file_bytes} bytes): {path}"
            )
        raw = target.read_bytes()
        if b"\x00" in raw:
            raise RepositoryError(f"target file appears to be binary: {path}")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RepositoryError(f"target file is not valid UTF-8 text: {path}") from exc

        rel = target.relative_to(self.root).as_posix()
        lines = text.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            header = f"# {rel} (0 lines total; empty file)"
            return header[:max_chars]
        if start_line > total_lines:
            header = f"# {rel} (lines {start_line}-{start_line} requested; file has {total_lines} lines total)"
            return header[:max_chars]

        requested_end = total_lines if end_line is None else min(end_line, total_lines)
        capped_end = min(requested_end, start_line + max_lines - 1)
        line_cap_truncated = capped_end < requested_end

        numbered: list[str] = []
        reserve = len(f"# {rel} (lines {start_line}-{total_lines} of {total_lines}; truncated to max_chars)\n")
        used = 0
        actual_end = start_line - 1
        char_truncated = False
        for lineno in range(start_line, capped_end + 1):
            entry = f"{lineno}: {lines[lineno - 1]}"
            extra = len(entry) + (1 if numbered else 0)
            if used + extra > max(0, max_chars - reserve):
                if not numbered:
                    budget = max(0, max_chars - reserve)
                    numbered.append(entry[:budget])
                    actual_end = lineno
                char_truncated = True
                break
            numbered.append(entry)
            used += extra
            actual_end = lineno

        notes: list[str] = []
        if line_cap_truncated:
            notes.append(f"capped at {max_lines} lines")
        if char_truncated:
            notes.append("truncated to max_chars")
        suffix = f"; {'; '.join(notes)}" if notes else ""
        if actual_end < start_line:
            header = f"# {rel} (lines {start_line}-{capped_end} of {total_lines}{suffix})"
            return header[:max_chars]
        header = f"# {rel} (lines {start_line}-{actual_end} of {total_lines}{suffix})"
        result = header + "\n" + "\n".join(numbered)
        return result[:max_chars]

    def search_code(
        self,
        query: str,
        path_prefix: str | None = None,
        max_matches: int = 25,
        max_chars: int = 8_000,
    ) -> str:
        """Search repository text files for a literal substring within strict size caps."""
        if not isinstance(query, str) or not query.strip():
            raise RepositoryError("search query must be a non-empty string")
        if isinstance(max_matches, bool) or not isinstance(max_matches, int) or max_matches < 1:
            raise RepositoryError("max_matches must be an integer >= 1")
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise RepositoryError("max_chars must be an integer >= 1")
        effective_max_matches = min(max_matches, 100)

        candidate_files: list[tuple[str, Path]] = []
        walk_root = self.root
        if path_prefix is not None and path_prefix.strip():
            base = self._path(path_prefix.strip())
            if not base.exists():
                return f"# No matches found for {query!r} under {path_prefix.strip()!r} (path does not exist)."[:max_chars]
            if base.is_file():
                candidate_files.append((base.relative_to(self.root).as_posix(), base))
                walk_root = None
            else:
                walk_root = base
        if walk_root is not None:
            for current, dirs, names in os.walk(walk_root, followlinks=False):
                dirs[:] = sorted(d for d in dirs if d not in self.IGNORED and not (Path(current) / d).is_symlink())
                for name in sorted(names):
                    p = Path(current) / name
                    if p.is_symlink():
                        continue
                    candidate_files.append((p.relative_to(self.root).as_posix(), p))

        candidate_files.sort(key=lambda item: (0 if item[0].endswith(".py") else 1, item[0]))

        def _collect_matches(case_sensitive: bool) -> tuple[list[str], int, bool]:
            hits: list[tuple[str, int, list[str]]] = []
            match_lines: list[str] = []
            truncated = False
            needle = query if case_sensitive else query.lower()
            used = 0
            reserve = 120
            for rel, file_path in candidate_files:
                try:
                    if not file_path.is_file() or file_path.stat().st_size > self.max_file_bytes:
                        continue
                    raw = file_path.read_bytes()
                    if b"\x00" in raw:
                        continue
                    text = raw.decode("utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                file_lines = text.splitlines()
                for lineno, raw_line in enumerate(file_lines, start=1):
                    haystack = raw_line if case_sensitive else raw_line.lower()
                    if needle in haystack:
                        formatted = f"{rel}:{lineno}: {raw_line.rstrip()[:300]}"
                        extra = len(formatted) + (1 if match_lines else 0)
                        if len(match_lines) >= effective_max_matches or used + extra > max(0, max_chars - reserve):
                            if not match_lines and used == 0:
                                match_lines.append(formatted[:max(0, max_chars - reserve)])
                                hits.append((rel, lineno, file_lines))
                            truncated = True
                            break
                        match_lines.append(formatted)
                        hits.append((rel, lineno, file_lines))
                        used += extra
                if truncated:
                    break

            hit_count = len(match_lines)
            if 1 <= hit_count <= 5 and not truncated:
                hit_set = {(rel, ln) for rel, ln, _ in hits}
                context_used = used
                expanded: list[str] = []
                seen_lines: set[tuple[str, int]] = set()
                for rel, lineno, file_lines in hits:
                    ctx_start = max(1, lineno - 2)
                    ctx_end = min(len(file_lines), lineno + 2)
                    for ln in range(ctx_start, ctx_end + 1):
                        if (rel, ln) in seen_lines:
                            continue
                        raw_text = file_lines[ln - 1].rstrip()[:300]
                        is_hit = (rel, ln) in hit_set
                        line_str = f"{rel}:{ln}: {raw_text}" if is_hit else f"{rel}-{ln}- {raw_text}"
                        if not is_hit:
                            extra_ctx = len(line_str) + (1 if expanded else 0)
                            if context_used + extra_ctx > max(0, max_chars - reserve):
                                continue
                            context_used += extra_ctx
                        seen_lines.add((rel, ln))
                        expanded.append(line_str)
                if expanded:
                    return expanded, hit_count, False
            return match_lines, hit_count, truncated

        exact_lines, exact_hits, truncated = _collect_matches(case_sensitive=True)
        if exact_lines:
            note = " (truncated to limit)" if truncated else ""
            header = f"# Matches for {query!r} ({exact_hits} shown{note}):"
            return (header + "\n" + "\n".join(exact_lines))[:max_chars]

        ci_lines, ci_hits, ci_truncated = _collect_matches(case_sensitive=False)
        if ci_lines:
            note = " (truncated to limit)" if ci_truncated else ""
            header = (
                f"# No exact case-sensitive matches for {query!r}; "
                f"showing case-insensitive matches ({ci_hits} shown{note}):"
            )
            return (header + "\n" + "\n".join(ci_lines))[:max_chars]

        scope = f" under {path_prefix.strip()!r}" if path_prefix and path_prefix.strip() else ""
        return f"# No matches found for {query!r}{scope}."[:max_chars]

    def write_file(self, relative: str, content: str) -> ToolResult:
        path = self._path(relative)
        encoded = content.encode("utf-8")
        if len(encoded) > self.max_file_bytes:
            raise RepositoryError("write exceeds file size limit")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded)
        return ToolResult("write_file", True, changed_files=[path.relative_to(self.root).as_posix()])

    def edit_file(self, relative: str, edits: list[dict[str, str]]) -> ToolResult:
        """Atomically replace exact, unique, non-overlapping spans in one file."""
        path = self._path(relative)
        if not path.is_file():
            return ToolResult("edit_file", False, stderr="target file does not exist")
        if not isinstance(edits, list) or not edits:
            return ToolResult("edit_file", False, stderr="edits must be a non-empty list")
        if path.stat().st_size > self.max_file_bytes:
            return ToolResult("edit_file", False, stderr="target file exceeds the read limit")

        raw_text = path.read_bytes().decode("utf-8")
        crlf_count = raw_text.count("\r\n")
        lf_only_count = raw_text.count("\n") - crlf_count
        uses_crlf = crlf_count > 0 and crlf_count >= lf_only_count
        content = raw_text.replace("\r\n", "\n")
        try:
            updated = apply_text_edits(content, edits)
        except ValueError as exc:
            return ToolResult("edit_file", False, stderr=str(exc))

        disk_text = updated.replace("\n", "\r\n") if uses_crlf else updated
        encoded = disk_text.encode("utf-8")
        if len(encoded) > self.max_file_bytes:
            return ToolResult("edit_file", False, stderr="edit exceeds file size limit")
        path.write_bytes(encoded)
        relative_path = path.relative_to(self.root).as_posix()
        return ToolResult(
            "edit_file", True,
            stdout=f"Applied {len(edits)} exact edit(s) to {relative_path}",
            changed_files=[relative_path],
        )

    def run_command(self, args: list[str], timeout: float | None = None) -> ToolResult:
        before = set(self.changed_files())
        proc = self.runner.run(args, timeout)
        changed = sorted(set(self.changed_files()) - before)
        return ToolResult("run_command", proc.returncode == 0, proc.stdout, proc.stderr,
                          proc.returncode, changed, proc.returncode == 124)

    def git(self, args: list[str]) -> str:
        result = self.run_command(["git", *args])
        if not result.success:
            return ""
        return result.stdout.strip()

    def changed_files(self) -> list[str]:
        result = self.run_command_raw(["git", "status", "--porcelain", "--untracked-files=all"])
        if result is None or result.returncode:
            return []
        files = []
        for line in result.stdout.splitlines():
            name = line[3:].split(" -> ")[-1]
            files.append(name.replace("\\", "/"))
        return sorted(set(files))

    def run_command_raw(self, args: list[str]):
        try:
            return self.runner.run(args)
        except RepositoryError:
            return None

    def inspect(self) -> RepositorySnapshot:
        status = self.git(["status", "--short", "--branch"])
        commit = self.git(["rev-parse", "HEAD"]) or None
        all_files: list[str] = []
        instructions: dict[str, str] = {}
        for current, dirs, names in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in self.IGNORED and not (Path(current) / d).is_symlink())
            for name in sorted(names):
                path = Path(current) / name
                if path.is_symlink():
                    continue
                rel = path.relative_to(self.root).as_posix()
                all_files.append(rel)
                if name in self.INSTRUCTION_NAMES and path.stat().st_size <= self.max_file_bytes:
                    instructions[rel] = path.read_text(encoding="utf-8", errors="replace")
        # Prioritize Python source files over non-code assets/fixtures when capping.
        prioritized = sorted(all_files, key=lambda rel: (0 if rel.endswith(".py") else 1, rel))
        files = prioritized[:self.max_snapshot_files]
        test_command = self.discover_test_command(all_files)
        return RepositorySnapshot(str(self.root), files, instructions, status, commit, status, test_command)

    @staticmethod
    def discover_test_command(files: list[str]) -> list[str] | None:
        if any(Path(p).name.startswith("test_") and p.endswith(".py") for p in files):
            return ["python", "-m", "pytest", "-q"]
        if "pyproject.toml" in files or "pytest.ini" in files:
            return ["python", "-m", "pytest", "-q"]
        return None

    def diff(self) -> str:
        """Return a complete patch, including new/deleted files and binary data."""
        return self.runner.diff_workspace()

    def compact_diff(self, changed_files: list[str] | None = None, *, max_chars: int = 1_500) -> str:
        """Return a bounded, read-only diff summary of modified non-ignored workspace files."""
        if max_chars <= 0:
            return ""
        raw_paths = self.changed_files() if changed_files is None else changed_files
        allowed_files: list[str] = []
        for raw in raw_paths:
            if not isinstance(raw, str):
                continue
            norm = raw.replace("\\", "/").strip().lstrip("./")
            if not norm:
                continue
            if any(part in self.IGNORED for part in Path(norm).parts) or norm.endswith((".pyc", ".pyo")):
                continue
            if norm not in allowed_files:
                allowed_files.append(norm)
        if not allowed_files:
            return ""
        allowed_set = set(allowed_files)

        sections: list[str] = []
        seen_in_diff: set[str] = set()
        res = self.run_command_raw(["git", "diff", "--unified=1", "--"])
        if res is not None and res.returncode == 0 and res.stdout.strip():
            current: list[str] = []
            raw_sections: list[list[str]] = []
            for line in res.stdout.splitlines():
                if line.startswith("diff --git "):
                    if current:
                        raw_sections.append(current)
                    current = [line]
                elif current or line.strip():
                    current.append(line)
            if current:
                raw_sections.append(current)

            for sec_lines in raw_sections:
                sec_path = ""
                for line in sec_lines:
                    if line.startswith("+++ b/"):
                        sec_path = line[6:].strip()
                        break
                    if line.startswith("--- a/"):
                        sec_path = line[6:].strip()
                if not sec_path and sec_lines[0].startswith("diff --git "):
                    parts = sec_lines[0].split(" b/", 1)
                    if len(parts) == 2:
                        sec_path = parts[1].strip()
                sec_norm = sec_path.replace("\\", "/").strip().lstrip("./")
                if sec_norm:
                    if any(part in self.IGNORED for part in Path(sec_norm).parts) or sec_norm.endswith((".pyc", ".pyo")):
                        continue
                    if sec_norm not in allowed_set:
                        continue
                    seen_in_diff.add(sec_norm)
                sections.append("\n".join(sec_lines))

        for rel in allowed_files:
            if rel in seen_in_diff:
                continue
            try:
                target = self._path(rel)
                if not target.is_file() or target.stat().st_size > self.max_file_bytes:
                    continue
                raw_bytes = target.read_bytes()
                if b"\x00" in raw_bytes:
                    continue
                text = raw_bytes.decode("utf-8")
            except (RepositoryError, OSError, UnicodeDecodeError):
                continue
            file_lines = text.splitlines()
            added_lines = [f"+{ln}" for ln in file_lines[:60]]
            block = f"--- /dev/null\n+++ b/{rel}\n" + "\n".join(added_lines)
            sections.append(block)

        summary = "\n".join(sections).strip()
        if not summary:
            return ""
        suffix = "\n# ... (diff truncated)"
        if len(summary) > max_chars:
            summary = summary[: max(0, max_chars - len(suffix))].rstrip() + suffix
        return summary

    def checkpoint(self) -> dict[str, str | None]:
        return {"commit": self.git(["rev-parse", "HEAD"]) or None,
                "status": self.git(["status", "--porcelain", "--untracked-files=all"])}
