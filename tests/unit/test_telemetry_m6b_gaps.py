"""M6-B gap-closure tests for TelemetryCollector.

Covers the five previously-unverified behaviors:
1. Recovery identity continuity (execution_id stable, new segment_id, sequence continues).
2. Append failure isolation (agent decisions unaffected by JSONL write failure).
3. Manifest write failure isolation (agent decisions unaffected, state not falsely complete).
4. Fsync verification (flush+fsync called on successful emit, trailing incomplete record tolerance).
5. Concurrency / ownership assumptions (single-writer via task lock; independent executions independent).

Design rules kept:
- Telemetry must not influence agent decisions.
- Independent verification remains authoritative.
- No new external dependencies.
- No existing tests weakened.
"""
from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from unittest import mock

import pytest

from agent.llm.provider import DeterministicProvider
from agent.models import AgentConfig, IssueSpec, Lifecycle
from agent.orchestrator import Orchestrator
from agent.recovery import repository_identity
from agent.state.store import StateStore, TaskOwnershipError
from agent.telemetry import TelemetryCollector
from agent.tools.repository import RepositoryAdapter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _demo_issue() -> IssueSpec:
    return IssueSpec(
        title="Add normalize_whitespace",
        description="Add a function to normalize whitespace in strings and tests",
        acceptance_criteria=["function exists", "pytest passes"],
    )


def _exec_dir(state_root: Path, execution_id: str) -> Path:
    return state_root / "telemetry" / "executions" / execution_id


def _events(state_root: Path, execution_id: str) -> list[dict]:
    path = _exec_dir(state_root, execution_id) / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _manifest(state_root: Path, execution_id: str) -> dict:
    return json.loads(
        (_exec_dir(state_root, execution_id) / "manifest.json").read_text(encoding="utf-8")
    )


def _try_acquire_task_lock(state_root: str, task_id: str, result_queue) -> None:
    """Module-level worker for Windows spawn multiprocessing."""
    try:
        with StateStore(state_root).task_lock(task_id):
            result_queue.put("acquired")
    except TaskOwnershipError:
        result_queue.put("busy")


# ---------------------------------------------------------------------------
# 1. Recovery identity continuity
# ---------------------------------------------------------------------------

class TestRecoveryIdentityContinuity:
    """execution_id is stable across recovery segments; segment_id changes."""

    def test_resumed_collector_reuses_execution_id(self, tmp_path):
        """A new TelemetryCollector with the same execution_id reuses that id."""
        c1 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c1.emit("execution_started")
        c1.emit("checkpoint_created", {"journal_position": 0})

        c2 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c2.emit("recovery_started")

        assert c2.execution_id == "exec-X"

    def test_resumed_collector_has_new_segment_id(self, tmp_path):
        """Each TelemetryCollector instance gets a fresh segment_id."""
        c1 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c1.emit("execution_started")

        c2 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c2.emit("recovery_started")

        assert c1.segment_id != c2.segment_id

    def test_sequence_numbers_continue_after_recovery(self, tmp_path):
        """Events after recovery continue from the last persisted sequence number."""
        c1 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c1.emit("execution_started")       # seq 1
        c1.emit("checkpoint_created", {})  # seq 2

        c2 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        ev3 = c2.emit("recovery_started")  # seq 3
        ev4 = c2.emit("recovery_completed", {"success": True})  # seq 4

        assert ev3.sequence_number == 3
        assert ev4.sequence_number == 4

    def test_prior_events_survive_recovery_segment(self, tmp_path):
        """Events written in the first segment are still readable after a resumed segment."""
        c1 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c1.emit("execution_started")
        c1.emit("checkpoint_created", {})

        c2 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c2.emit("recovery_started")

        rows = _events(tmp_path, "exec-X")
        event_types = [r["event_type"] for r in rows]
        assert event_types[0] == "execution_started"
        assert event_types[2] == "recovery_started"
        assert [r["sequence_number"] for r in rows] == [1, 2, 3]

    def test_manifest_updated_with_new_segment_after_recovery(self, tmp_path):
        """The manifest's latest_segment_id reflects the new segment after resumption."""
        c1 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c1.emit("execution_started")
        seg1 = c1.segment_id

        c2 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c2.emit("recovery_started")
        seg2 = c2.segment_id

        m = _manifest(tmp_path, "exec-X")
        assert m["execution_id"] == "exec-X"
        assert m["latest_segment_id"] == seg2
        assert seg1 != seg2

    def test_all_events_carry_correct_execution_id_and_segment_id(self, tmp_path):
        """Events from each segment carry that segment's segment_id and the shared execution_id."""
        c1 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c1.emit("execution_started")
        c1.emit("checkpoint_created", {})
        seg1 = c1.segment_id

        c2 = TelemetryCollector(tmp_path, "task-A", execution_id="exec-X")
        c2.emit("recovery_started")
        seg2 = c2.segment_id

        rows = _events(tmp_path, "exec-X")
        assert all(r["execution_id"] == "exec-X" for r in rows)
        assert rows[0]["segment_id"] == seg1
        assert rows[1]["segment_id"] == seg1
        assert rows[2]["segment_id"] == seg2

    def test_orchestrator_interrupted_run_resume_preserves_execution_identity(self, git_repo: Path):
        """Actual interrupted run + Orchestrator.resume() preserves execution_id, rotates segment_id, and continues sequence."""
        (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
        orch1 = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
        original_write = orch1.repository.write_file
        interrupted = False

        def crash_on_test_write(path, content):
            nonlocal interrupted
            result = original_write(path, content)
            if "test_text_tools" in path and not interrupted:
                interrupted = True
                raise KeyboardInterrupt("simulated process crash before verification")
            return result

        with mock.patch.object(orch1.repository, "write_file", side_effect=crash_on_test_write):
            with pytest.raises(KeyboardInterrupt):
                orch1.run(_demo_issue())

        state_dir = git_repo / ".agent-state"
        checkpoints = list(state_dir.glob("*.recovery.json"))
        assert len(checkpoints) == 1
        task_id = checkpoints[0].name.replace(".recovery.json", "")

        snap = RepositoryAdapter(str(git_repo)).inspect()
        rid = repository_identity(snap.root, snap.baseline_commit)
        cp, _ = StateStore(state_dir).load_recovery_checkpoint(task_id, rid)
        assert cp.telemetry_execution_id is not None

        pre_rows = _events(state_dir, cp.telemetry_execution_id)
        assert len(pre_rows) >= 1
        pre_segment_ids = {r["segment_id"] for r in pre_rows}
        assert len(pre_segment_ids) == 1
        pre_segment_id = next(iter(pre_segment_ids))

        # Fresh orchestrator simulating a restarted process resuming the interrupted task.
        orch2 = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
        resumed_state, resumed_obs = orch2.resume(task_id)

        assert resumed_state.status == Lifecycle.COMPLETED
        assert resumed_obs.audit_result is not None
        assert resumed_obs.audit_result.verified is True
        assert orch2._last_recovery_telemetry is not None
        assert orch2._last_recovery_telemetry.execution_id == cp.telemetry_execution_id

        post_rows = _events(state_dir, cp.telemetry_execution_id)
        assert len(post_rows) > len(pre_rows)
        # Previously persisted events remain intact at the prefix.
        assert post_rows[:len(pre_rows)] == pre_rows
        # Sequence numbers are strictly contiguous across segments.
        assert [r["sequence_number"] for r in post_rows] == list(range(1, len(post_rows) + 1))
        # Resumed segment uses a new segment_id while keeping the same execution_id.
        resumed_segment_ids = {r["segment_id"] for r in post_rows[len(pre_rows):]}
        assert len(resumed_segment_ids) == 1
        resumed_segment_id = next(iter(resumed_segment_ids))
        assert resumed_segment_id != pre_segment_id
        assert all(r["execution_id"] == cp.telemetry_execution_id for r in post_rows)
        assert {"recovery_started", "recovery_completed", "verification_completed", "execution_completed"} <= {
            r["event_type"] for r in post_rows[len(pre_rows):]
        }

        manifest = _manifest(state_dir, cp.telemetry_execution_id)
        assert manifest["execution_id"] == cp.telemetry_execution_id
        assert manifest["latest_segment_id"] == resumed_segment_id
        assert manifest["telemetry_incomplete"] is False


# ---------------------------------------------------------------------------
# 2. Append failure isolation
# ---------------------------------------------------------------------------

class TestAppendFailureIsolation:
    """An unwritable telemetry JSONL file must not propagate into agent decisions."""

    def test_failed_emit_sets_incomplete_flag(self, tmp_path):
        collector = TelemetryCollector(tmp_path, "task-B", execution_id="exec-Y")
        original_open = Path.open

        def fail_telemetry_append(self, mode="r", **kwargs):
            if mode == "a" and self.name == "events.jsonl" and self.parent.parent.name == "executions":
                raise OSError("disk full")
            return original_open(self, mode, **kwargs)

        with mock.patch.object(Path, "open", fail_telemetry_append):
            result = collector.emit("execution_started")
        assert result is None
        assert collector.incomplete
        assert collector.errors

    def test_subsequent_emits_silently_no_op_after_failure(self, tmp_path):
        collector = TelemetryCollector(tmp_path, "task-B", execution_id="exec-Y")
        original_open = Path.open

        def fail_telemetry_append(self, mode="r", **kwargs):
            if mode == "a" and self.name == "events.jsonl" and self.parent.parent.name == "executions":
                raise OSError("disk full")
            return original_open(self, mode, **kwargs)

        with mock.patch.object(Path, "open", fail_telemetry_append):
            collector.emit("execution_started")
        result = collector.emit("checkpoint_created", {})
        assert result is None

    def test_agent_completes_despite_jsonl_append_failure(self, git_repo: Path):
        """The orchestrator reaches COMPLETED even when every telemetry JSONL append fails."""
        (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
        orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
        original_open = Path.open

        def fail_telemetry_append(self, mode="r", **kwargs):
            if mode == "a" and self.name == "events.jsonl" and self.parent.parent.name == "executions":
                raise OSError("disk full")
            return original_open(self, mode, **kwargs)

        with mock.patch.object(Path, "open", fail_telemetry_append):
            state, obs = orchestrator.run(_demo_issue())

        assert state.status == Lifecycle.COMPLETED
        assert state.transient["verification_result"]["verified"] is True
        manifests = list((git_repo / ".agent-state" / "telemetry" / "executions").glob("*/manifest.json"))
        assert len(manifests) == 1
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        assert manifest["telemetry_incomplete"] is True
        assert any("OSError" in e for e in manifest["telemetry_errors"])

    def test_append_failure_error_recorded_in_collector(self, tmp_path):
        """When emit fails, the error details are captured on the collector."""
        collector = TelemetryCollector(tmp_path, "task-B", execution_id="exec-Y")
        original_open = Path.open

        def fail_telemetry_append(self, mode="r", **kwargs):
            if mode == "a" and self.name == "events.jsonl" and self.parent.parent.name == "executions":
                raise OSError("simulated disk full")
            return original_open(self, mode, **kwargs)

        with mock.patch.object(Path, "open", fail_telemetry_append):
            collector.emit("execution_started")
        assert any("OSError" in e for e in collector.errors)

    def test_manifest_reports_incomplete_after_append_failure(self, tmp_path):
        """After a failed emit, the manifest's telemetry_incomplete flag is True."""
        collector = TelemetryCollector(tmp_path, "task-B", execution_id="exec-Y")
        original_open = Path.open

        def fail_telemetry_append(self, mode="r", **kwargs):
            if mode == "a" and self.name == "events.jsonl" and self.parent.parent.name == "executions":
                raise OSError("disk full")
            return original_open(self, mode, **kwargs)

        with mock.patch.object(Path, "open", fail_telemetry_append):
            collector.emit("execution_started")

        m = _manifest(tmp_path, "exec-Y")
        assert m["telemetry_incomplete"] is True
        assert any("disk full" in e for e in m["telemetry_errors"])

    def test_verification_result_independent_of_telemetry_failure(self, git_repo: Path):
        """The verifier's verdict is not influenced by telemetry state."""
        (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
        orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())

        call_count = 0
        original_open = Path.open

        def fail_after_first_telemetry_append(self, mode="r", **kwargs):
            nonlocal call_count
            if mode == "a" and self.name == "events.jsonl" and self.parent.parent.name == "executions":
                call_count += 1
                if call_count > 1:
                    raise OSError("disk full after first event")
            return original_open(self, mode, **kwargs)

        with mock.patch.object(Path, "open", fail_after_first_telemetry_append):
            state, _ = orchestrator.run(_demo_issue())

        assert state.status == Lifecycle.COMPLETED
        assert state.transient["verification_result"]["status"] == "verified"


# ---------------------------------------------------------------------------
# 3. Manifest write failure isolation
# ---------------------------------------------------------------------------

class TestManifestFailureIsolation:
    """Manifest write failures must not propagate into agent decisions."""

    def test_manifest_write_failure_does_not_raise_to_caller(self, tmp_path):
        """Collector __init__ succeeds even when _write_manifest fails."""
        with mock.patch.object(TelemetryCollector, "_write_manifest",
                               side_effect=OSError("manifest disk full")):
            collector = TelemetryCollector(tmp_path, "task-C", execution_id="exec-Z")
        assert collector.incomplete
        assert any("manifest disk full" in e for e in collector.errors)

    def test_manifest_failure_does_not_prevent_agent_completion(self, git_repo: Path):
        """orchestrator.run() completes even when every manifest write fails."""
        (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
        orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())

        with mock.patch.object(TelemetryCollector, "_write_manifest",
                               side_effect=OSError("manifest disk full")):
            state, obs = orchestrator.run(_demo_issue())

        assert state.status == Lifecycle.COMPLETED
        assert state.transient["verification_result"]["verified"] is True
        # Manifest was never written, so it is not falsely represented as persisted.
        manifests = list((git_repo / ".agent-state" / "telemetry" / "executions").glob("*/manifest.json"))
        assert manifests == []

    def test_manifest_failure_marks_collector_incomplete(self, tmp_path):
        """_write_manifest failure during __init__ leaves collector.incomplete True."""
        with mock.patch.object(TelemetryCollector, "_write_manifest",
                               side_effect=OSError("no space")):
            c = TelemetryCollector(tmp_path, "task-C", execution_id="exec-Z")
        assert c.incomplete

    def test_incomplete_collector_does_not_falsely_report_persisted(self, tmp_path):
        """An incomplete collector does not emit further events or create a false manifest."""
        with mock.patch.object(TelemetryCollector, "_write_manifest",
                               side_effect=OSError("no space")):
            c = TelemetryCollector(tmp_path, "task-C", execution_id="exec-Z")
        result = c.emit("execution_completed", {"status": "COMPLETED"})
        assert result is None
        assert not (_exec_dir(tmp_path, "exec-Z") / "manifest.json").exists()
        events_path = _exec_dir(tmp_path, "exec-Z") / "events.jsonl"
        if events_path.exists():
            assert events_path.read_text(encoding="utf-8").strip() == ""

    def test_subsequent_recovery_handles_missing_manifest_gracefully(self, tmp_path):
        """A new collector with the same execution_id but no manifest still starts up."""
        exec_dir = _exec_dir(tmp_path, "exec-NOMANI")
        exec_dir.mkdir(parents=True)
        event = {
            "task_id": "task-D", "event_type": "execution_started", "schema_version": 1,
            "execution_id": "exec-NOMANI", "segment_id": "seg1", "sequence_number": 1,
            "event_id": "ev1", "elapsed_ms": 0.0, "round_number": None,
            "payload": {}, "timestamp": "2026-01-01T00:00:00+00:00",
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
        }
        (exec_dir / "events.jsonl").write_text(
            json.dumps(event, sort_keys=True) + "\n", encoding="utf-8"
        )

        c2 = TelemetryCollector(tmp_path, "task-D", execution_id="exec-NOMANI")
        assert not c2.incomplete
        assert c2.sequence_number == 1


# ---------------------------------------------------------------------------
# 4. Fsync verification
# ---------------------------------------------------------------------------

class TestFsyncVerification:
    """Successful emit must flush and fsync; trailing incomplete record is tolerated."""

    def test_successful_emit_calls_flush_and_fsync(self, tmp_path):
        """Verify that flush() and os.fsync() are invoked on a successful emit."""
        collector = TelemetryCollector(tmp_path, "task-E", execution_id="exec-F")

        flush_calls = []
        fsync_calls = []
        original_open = Path.open

        class _TrackingStream:
            def __init__(self, inner):
                self._inner = inner

            def write(self, data):
                return self._inner.write(data)

            def flush(self):
                flush_calls.append(True)
                return self._inner.flush()

            def fileno(self):
                return self._inner.fileno()

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        def patched_open(self, mode="r", **kwargs):
            stream = original_open(self, mode, **kwargs)
            if mode == "a" and self.name == "events.jsonl" and self.parent.parent.name == "executions":
                return _TrackingStream(stream)
            return stream

        with mock.patch("os.fsync", side_effect=lambda fd: fsync_calls.append(fd)):
            with mock.patch.object(Path, "open", patched_open):
                result = collector.emit("execution_started")

        assert result is not None
        assert len(flush_calls) >= 1, "flush() was not called"
        assert len(fsync_calls) >= 1, "os.fsync() was not called"

    def test_incomplete_trailing_record_does_not_corrupt_sequence(self, tmp_path):
        """An incomplete trailing JSONL byte sequence is silently ignored on resume."""
        collector = TelemetryCollector(tmp_path, "task-E", execution_id="exec-F")
        collector.emit("execution_started")  # seq 1

        path = _exec_dir(tmp_path, "exec-F") / "events.jsonl"
        with path.open("ab") as f:
            f.write(b'{"sequence_number": 2, "event_type": "checkpoint_created"')

        resumed = TelemetryCollector(tmp_path, "task-E", execution_id="exec-F")
        assert not resumed.incomplete
        assert resumed.sequence_number == 1
        ev = resumed.emit("recovery_started")
        assert ev is not None
        assert ev.sequence_number == 2

    def test_non_final_malformed_record_marks_collector_incomplete(self, tmp_path):
        """A malformed (non-final) record makes the collector incomplete, not crashing."""
        TelemetryCollector(tmp_path, "task-E", execution_id="exec-F")
        path = _exec_dir(tmp_path, "exec-F") / "events.jsonl"
        path.write_text("not-json\n{}\n", encoding="utf-8")

        resumed = TelemetryCollector(tmp_path, "task-E", execution_id="exec-F")
        assert resumed.incomplete

    def test_fsync_failure_is_captured_not_propagated(self, tmp_path):
        """If os.fsync raises, the collector marks itself incomplete rather than raising."""
        collector = TelemetryCollector(tmp_path, "task-E", execution_id="exec-F")

        with mock.patch("os.fsync", side_effect=OSError("fsync failed")):
            result = collector.emit("execution_started")

        assert result is None
        assert collector.incomplete
        assert any("fsync" in e.lower() or "OSError" in e for e in collector.errors)


# ---------------------------------------------------------------------------
# 5. Concurrency and ownership assumptions
# ---------------------------------------------------------------------------

class TestConcurrencyAndOwnership:
    """Single-writer ownership via task lock; independent executions are independent."""

    def test_run_persistent_holds_task_lock_for_all_telemetry_emits(self, git_repo: Path):
        """run_persistent() acquires the task lock before creating or emitting to TelemetryCollector."""
        (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
        orchestrator = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())

        emits_while_locked: list[tuple[str, bool]] = []
        original_emit = TelemetryCollector.emit
        lock_depth = [0]
        original_task_lock = orchestrator.store.task_lock

        class _TrackingLock:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                lock_depth[0] += 1
                return self._inner.__enter__()

            def __exit__(self, *args):
                lock_depth[0] -= 1
                return self._inner.__exit__(*args)

        def tracked_task_lock(task_id):
            return _TrackingLock(original_task_lock(task_id))

        def tracked_emit(self, event_type, payload=None, **kwargs):
            emits_while_locked.append((event_type, lock_depth[0] > 0))
            return original_emit(self, event_type, payload, **kwargs)

        with (mock.patch.object(orchestrator.store, "task_lock", tracked_task_lock),
              mock.patch.object(TelemetryCollector, "emit", tracked_emit)):
            progress, _ = orchestrator.run_persistent(_demo_issue())

        assert progress.status.value == "completed"
        assert emits_while_locked, "no telemetry emits observed"
        assert all(locked for _, locked in emits_while_locked), (
            f"emits occurred outside task lock: {emits_while_locked}"
        )

    def test_recover_holds_task_lock_during_shared_telemetry_collector_lifecycle(self, git_repo: Path):
        """recover() acquires task_lock before instantiating TelemetryCollector on the shared execution_id."""
        (git_repo / "pyproject.toml").write_text("", encoding="utf-8")
        orch1 = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
        original_write = orch1.repository.write_file

        def crash_on_test_write(path, content):
            result = original_write(path, content)
            if "test_text_tools" in path:
                raise KeyboardInterrupt("simulated crash")
            return result

        with mock.patch.object(orch1.repository, "write_file", side_effect=crash_on_test_write):
            with pytest.raises(KeyboardInterrupt):
                orch1.run(_demo_issue())

        checkpoints = list((git_repo / ".agent-state").glob("*.recovery.json"))
        task_id = checkpoints[0].name.replace(".recovery.json", "")

        orch2 = Orchestrator(AgentConfig(workspace=str(git_repo)), DeterministicProvider())
        events_locked: list[tuple[str, bool]] = []
        lock_depth = [0]
        original_task_lock = orch2.store.task_lock
        original_emit = TelemetryCollector.emit

        class _TrackingLock:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                lock_depth[0] += 1
                return self._inner.__enter__()

            def __exit__(self, *args):
                lock_depth[0] -= 1
                return self._inner.__exit__(*args)

        def tracked_emit(self, event_type, payload=None, **kwargs):
            events_locked.append((event_type, lock_depth[0] > 0))
            return original_emit(self, event_type, payload, **kwargs)

        with (mock.patch.object(orch2.store, "task_lock", lambda tid: _TrackingLock(original_task_lock(tid))),
              mock.patch.object(TelemetryCollector, "emit", tracked_emit)):
            orch2.resume(task_id)

        assert events_locked
        assert all(locked for _, locked in events_locked), f"unlocked emits during resume: {events_locked}"

    def test_independent_executions_use_separate_directories(self, tmp_path):
        """Two TelemetryCollectors with different execution_ids do not share storage."""
        c1 = TelemetryCollector(tmp_path, "task-G", execution_id="exec-1")
        c2 = TelemetryCollector(tmp_path, "task-H", execution_id="exec-2")
        c1.emit("execution_started")
        c2.emit("execution_started")
        c2.emit("checkpoint_created", {})

        assert c1.root != c2.root
        assert len(_events(tmp_path, "exec-1")) == 1
        assert len(_events(tmp_path, "exec-2")) == 2

    def test_same_execution_id_continuation_does_not_interleave_sequence(self, tmp_path):
        """Two sequential collectors with the same execution_id produce a contiguous sequence."""
        c1 = TelemetryCollector(tmp_path, "task-I", execution_id="exec-3")
        c1.emit("execution_started")
        c1.emit("checkpoint_created", {})

        c2 = TelemetryCollector(tmp_path, "task-I", execution_id="exec-3")
        c2.emit("recovery_started")
        c2.emit("recovery_completed", {"success": True})

        rows = _events(tmp_path, "exec-3")
        assert [r["sequence_number"] for r in rows] == [1, 2, 3, 4]

    def test_cross_process_ownership_prevents_concurrent_telemetry_write(self, tmp_path):
        """The task lock prevents a second process from simultaneously owning the same task."""
        ctx = multiprocessing.get_context("spawn")
        store = StateStore(tmp_path)
        with store.task_lock("concurrent-task"):
            q = ctx.Queue()
            p = ctx.Process(target=_try_acquire_task_lock, args=(str(tmp_path), "concurrent-task", q))
            p.start()
            assert q.get(timeout=10) == "busy"
            p.join(timeout=10)
            assert p.exitcode == 0
