"""Planning-only Gemini integration diagnostic (never executes plan actions)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

from .artifacts import ensure_artifact_dir
from .config import load_config
from .llm.gemini import GeminiProvider
from .llm.ollama import OllamaProvider
from .models import BudgetLedger, IssueSpec, RepositorySnapshot, TaskState
from .planner import Planner
from .telemetry.collector import TelemetryCollector

DIAGNOSTIC_MODEL = "gemini-3.6-flash"


def _usage_provenance(usage: dict[str, Any] | None) -> str:
    if not isinstance(usage, dict):
        return "unavailable"
    if usage.get("usage_available") is True:
        return "provider_reported"
    if usage.get("estimated_tokens") is not None:
        return "estimated"
    return "unavailable"


def run_planning_diagnostic(
    *, config=None, provider=None, output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Make one planner call, persist isolated evidence, and return without execution.

    ``provider`` and ``output_root`` are injectable for mocked tests. An explicit
    output root must not already exist, preventing accidental artifact reuse.
    """
    config = config or load_config()
    if config.provider not in {"gemini", "ollama"}:
        raise ValueError("planning-only diagnostic requires ADA_AGENT_PROVIDER=gemini or ollama")

    provider_name = config.provider
    model_name = DIAGNOSTIC_MODEL if provider_name == "gemini" else config.llm_model

    if output_root is None:
        parent = ensure_artifact_dir("diagnostics", provider_name, "planning")
        run_root = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    else:
        run_root = Path(output_root).expanduser().resolve()
        run_root.mkdir(parents=True, exist_ok=False)

    issue = IssueSpec(
        title="Planning diagnostic example",
        description="Propose a small, bounded plan for adding a utility and a test.",
        acceptance_criteria=["The plan contains a small implementation step and a test step."],
        issue_id="gemini-planning-diagnostic",
    )
    # Synthetic context keeps this diagnostic independent of target repository
    # contents and ensures the command cannot inspect or modify that repository.
    snapshot = RepositorySnapshot(
        root="<isolated-planning-diagnostic>",
        files=["src/example.py", "tests/test_example.py"],
        instructions={},
        git_status="synthetic diagnostic snapshot",
        baseline_commit=None,
        baseline_status="synthetic diagnostic snapshot",
        test_command=["python", "-m", "pytest", "-q"],
    )
    budget = BudgetLedger()
    state = TaskState(issue, budget=budget)
    collector = TelemetryCollector(
        run_root, state.task_id, metadata={
            "diagnostic": "planning_only",
            "provider": provider_name,
            "model": model_name,
            "requested_model": model_name,
            "phase": "planning",
        },
    )
    collector.emit(
        "execution_started", {"provider": provider_name, "model": model_name}, round_number=1,
    )
    started = perf_counter()
    plan = None
    failure: Exception | None = None
    planner_invoked = False
    try:
        if provider is not None:
            active_provider = provider
        elif provider_name == "gemini":
            active_provider = GeminiProvider(
                model=DIAGNOSTIC_MODEL,
                # The current adapter supports low/medium/high; low is its least
                # intensive setting and the closest supported option to minimal.
                thinking_level="low",
                timeout=config.gemini_timeout_seconds,
            )
        else:
            active_provider = OllamaProvider(
                host=config.ollama_host, model=config.llm_model, think=config.ollama_think,
                num_gpu=config.ollama_num_gpu,
            )
        planner = Planner(active_provider)
        # Exactly one call site; no orchestrator, executor, or action dispatch.
        planner_invoked = True
        plan = planner.create_plan(issue, snapshot, state, budget)
    except Exception as exc:
        failure = exc
    local_duration_ms = round((perf_counter() - started) * 1000, 3)

    usage = state.transient.get("last_llm_usage")
    success = failure is None and plan is not None
    if isinstance(usage, dict) and usage.get("usage_available") is True:
        token_evidence = {
            key: usage.get(key) for key in ("input_tokens", "output_tokens", "total_tokens")
        }
    elif isinstance(usage, dict) and usage.get("estimated_tokens") is not None:
        token_evidence = {"estimated_tokens": usage["estimated_tokens"]}
    else:
        token_evidence = None
    metadata = {
        "diagnostic": "planning_only",
        "provider": provider_name,
        "model": (usage.get("model") if isinstance(usage, dict) and usage.get("model") else model_name),
        "requested_model": model_name,
        "phase": "planning",
        "request_count": budget.llm_calls,
        "request_success": success,
        "usage_provenance": _usage_provenance(usage),
        "token_usage": token_evidence,
        "latency_ms": usage.get("latency_ms") if isinstance(usage, dict) else local_duration_ms,
    }
    collector.update_metadata(metadata)
    if planner_invoked:
        collector.emit("planning_completed", {
            "success": success,
            "request_count": budget.llm_calls,
            "local_duration_ms": local_duration_ms,
            "duration_source": "locally_measured",
        }, round_number=1)
    event_payload: dict[str, Any] = {
        "role": "planning",
        "phase": "planning",
        "success": success,
        "request_count": budget.llm_calls,
        "local_duration_ms": local_duration_ms,
        "usage": usage or {"usage_available": False},
        "token_measurement_source": _usage_provenance(usage),
    }
    if failure is not None:
        event_payload["error"] = f"{type(failure).__name__}: {failure}"
        diagnostics = getattr(failure, "provider_diagnostics", None)
        if isinstance(diagnostics, dict):
            event_payload["provider_diagnostics"] = diagnostics
    if budget.llm_calls > 0:
        collector.emit("llm_invocation_completed", event_payload, round_number=1)
    collector.emit("execution_completed", {
        "status": "PLANNING_ONLY", "success": success,
        "request_count": budget.llm_calls,
    }, round_number=1)
    summary = collector.write_summary()

    result: dict[str, Any] = {
        "success": success,
        "provider": provider_name,
        "model": metadata["model"],
        "phase": "planning",
        "request_count": budget.llm_calls,
        "latency_ms": metadata["latency_ms"],
        "usage_provenance": metadata["usage_provenance"],
        "usage": usage,
        "run_directory": str(collector.root.resolve()),
        "manifest_path": str(collector.manifest_path.resolve()),
        "events_path": str(collector.path.resolve()),
        "summary": summary,
    }
    if failure is not None:
        result["error"] = f"{type(failure).__name__}: {failure}"
        diagnostics = getattr(failure, "provider_diagnostics", None)
        if isinstance(diagnostics, dict):
            result["provider_diagnostics"] = diagnostics
    else:
        result["plan"] = asdict(plan)
        result["plan_valid"] = plan.validate() == []
    return result


def main(*, expected_provider: str | None = None) -> int:
    """CLI entry point for the isolated planning-only diagnostic."""
    try:
        config = load_config()
        if expected_provider and config.provider != expected_provider:
            raise ValueError(f"{expected_provider} diagnostic requires ADA_AGENT_PROVIDER={expected_provider}")
        result = run_planning_diagnostic(config=config)
    except Exception as exc:
        print(json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 1
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["success"] else 1
