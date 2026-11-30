import json

from agent.models import RunEvent
from agent.telemetry import TelemetryCollector


def test_normalized_event_serializes_required_identity_fields():
    event = RunEvent("task", "execution_started", execution_id="execution", segment_id="segment",
                     event_id="event", sequence_number=1)
    decoded = RunEvent.from_dict(event.to_dict())
    assert decoded.execution_id == "execution"
    assert decoded.segment_id == "segment"
    assert event.to_dict()["schema_version"] == 1
    assert "timestamp_utc" in event.to_dict()


def test_collector_appends_ordered_events_and_reuses_execution_sequence(tmp_path):
    first = TelemetryCollector(tmp_path, "task", execution_id="execution")
    one = first.emit("execution_started")
    two = first.emit("round_started", round_number=1)
    second = TelemetryCollector(tmp_path, "task", execution_id="execution")
    three = second.emit("recovery_started")
    rows = [json.loads(line) for line in (tmp_path / "telemetry" / "executions" / "execution" / "events.jsonl").read_text().splitlines()]
    assert [row["sequence_number"] for row in rows] == [1, 2, 3]
    assert len({one.event_id, two.event_id, three.event_id}) == 3
    assert one.segment_id != three.segment_id


def test_incomplete_trailing_record_is_ignored_without_rewriting_history(tmp_path):
    collector = TelemetryCollector(tmp_path, "task", execution_id="execution")
    collector.emit("execution_started")
    path = tmp_path / "telemetry" / "executions" / "execution" / "events.jsonl"
    with path.open("ab") as stream:
        stream.write(b'{"sequence_number": 2')
    resumed = TelemetryCollector(tmp_path, "task", execution_id="execution")
    resumed.emit("recovery_started")
    assert resumed.sequence_number == 2


def test_malformed_nonfinal_record_marks_collector_incomplete(tmp_path):
    collector = TelemetryCollector(tmp_path, "task", execution_id="execution")
    path = tmp_path / "telemetry" / "executions" / "execution" / "events.jsonl"
    path.write_text("not-json\n{}\n", encoding="utf-8")
    resumed = TelemetryCollector(tmp_path, "task", execution_id="execution")
    assert resumed.incomplete
