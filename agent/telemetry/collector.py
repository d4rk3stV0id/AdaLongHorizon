"""Failure-isolated normalized telemetry persistence for M6-B."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

from ..models import RunEvent, utc_now


class TelemetryError(RuntimeError):
    """A telemetry persistence failure; callers must not alter agent decisions."""


class TelemetryCollector:
    """Append-only, per-execution collector with durable sequence continuity."""

    SCHEMA_VERSION = 1

    def __init__(self, state_root: str | Path, task_id: str, execution_id: str | None = None,
                 metadata: dict[str, Any] | None = None,
                 on_event: Callable[[RunEvent], None] | None = None):
        self.state_root = Path(state_root)
        self.task_id = task_id
        self.execution_id = execution_id or uuid4().hex
        self.segment_id = uuid4().hex
        self.started = perf_counter()
        self.root = Path(state_root) / "telemetry" / "executions" / self.execution_id
        self.path = self.root / "events.jsonl"
        self.manifest_path = self.root / "manifest.json"
        self.sequence_number = 0
        self.incomplete = False
        self.errors: list[str] = []
        self._on_event = on_event
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.sequence_number = self._last_sequence()
            self._write_manifest(metadata or {})
        except Exception as exc:  # observational persistence is never an execution prerequisite
            self._fail(exc)

    def emit(self, event_type: str, payload: dict[str, Any] | None = None, *,
             round_number: int | None = None, elapsed_ms: float | None = None) -> RunEvent | None:
        if self.incomplete:
            return None
        try:
            event = RunEvent(
                task_id=self.task_id, event_type=event_type, payload=payload or {},
                schema_version=self.SCHEMA_VERSION, event_id=uuid4().hex,
                execution_id=self.execution_id, segment_id=self.segment_id,
                sequence_number=self.sequence_number + 1,
                elapsed_ms=elapsed_ms if elapsed_ms is not None else round((perf_counter() - self.started) * 1000, 3),
                round_number=round_number,
            )
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event.to_dict(), sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.sequence_number += 1
        except Exception as exc:
            self._fail(exc)
            return None
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass
        return event

    def _last_sequence(self) -> int:
        if not self.path.exists():
            return 0
        last = 0
        raw = self.path.read_bytes().splitlines(keepends=True)
        for index, line in enumerate(raw):
            final = index == len(raw) - 1
            if not line.endswith((b"\n", b"\r")):
                if final:
                    break
                raise TelemetryError("malformed non-final telemetry record")
            try:
                record = json.loads(line)
                event = RunEvent.from_dict(record)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                if final:
                    break
                raise TelemetryError("malformed telemetry record") from exc
            if (event.schema_version != self.SCHEMA_VERSION or event.execution_id != self.execution_id
                    or event.sequence_number != last + 1):
                raise TelemetryError("telemetry sequence or identity integrity failure")
            last += 1
        return last

    def _write_manifest(self, metadata: dict[str, Any]) -> None:
        current: dict[str, Any] = {}
        if self.manifest_path.exists():
            current = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        current.update({
            "schema_version": self.SCHEMA_VERSION, "task_id": self.task_id,
            "execution_id": self.execution_id, "latest_segment_id": self.segment_id,
            "updated_at_utc": utc_now(), "telemetry_incomplete": self.incomplete,
            "telemetry_errors": list(self.errors),
        })
        current.setdefault("created_at_utc", utc_now())
        current.setdefault("metadata", {}).update(metadata)
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self.manifest_path)

    def write_summary(self) -> dict[str, Any] | None:
        """Persist derived summary.json; never raises or alters agent decisions."""
        from .summary import write_execution_summary

        summary, error = write_execution_summary(self.state_root, self.execution_id)
        if error is not None:
            self.errors.append(f"summary: {error}")
            return None
        return summary

    def update_metadata(self, metadata: dict[str, Any]) -> None:
        """Merge final run metadata into the manifest without affecting callers."""
        if self.incomplete:
            return
        try:
            self._write_manifest(metadata)
        except Exception as exc:
            self._fail(exc)

    def _fail(self, exc: Exception) -> None:
        self.incomplete = True
        self.errors.append(f"{type(exc).__name__}: {exc}")
        try:
            if self.root.exists():
                self._write_manifest({})
        except Exception:
            pass
