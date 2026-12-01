"""Append-only task event telemetry and derived execution summaries."""
from .collector import TelemetryCollector, TelemetryError
from .summary import (
    SUMMARY_SCHEMA_VERSION,
    build_execution_summary,
    get_execution_segments,
    get_execution_summary,
    list_execution_summaries,
    write_execution_summary,
)

__all__ = [
    "SUMMARY_SCHEMA_VERSION",
    "TelemetryCollector",
    "TelemetryError",
    "build_execution_summary",
    "get_execution_segments",
    "get_execution_summary",
    "list_execution_summaries",
    "write_execution_summary",
]
