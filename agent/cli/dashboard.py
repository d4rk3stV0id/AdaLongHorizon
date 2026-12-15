"""Live Rich telemetry dashboard and final run summary renderer."""

from __future__ import annotations

from collections import deque
from time import perf_counter
from typing import Any

from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..models import AgentConfig, RunEvent
from ..telemetry.summary import _extract_llm_tokens


def format_verification_badge(internal_verified: bool, host_test_status: str | None) -> str:
    """Return an honest, explicit verification status label."""
    if internal_verified:
        return "internal_verified=True (host_test_status=passed)"
    if host_test_status == "env_unavailable":
        return "internal_verified=False (ENV_UNAVAILABLE: host tests unavailable -- unverified)"
    if host_test_status == "test_failed":
        return "internal_verified=False (TEST_FAILED: host tests failed)"
    return f"internal_verified=False (host_test_status={host_test_status or 'not_run'})"


def _ascii_progress_bar(used: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return "[" + ("-" * width) + "] 0%"
    ratio = min(1.0, max(0.0, used / total))
    filled = int(round(ratio * width))
    pct = int(round((used / total) * 100))
    return f"[{'#' * filled}{'-' * (width - filled)}] {pct}%"


def _stage_and_role(payload: dict[str, Any]) -> tuple[str, str]:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    stage = payload.get("stage") or payload.get("phase")
    role = payload.get("role")
    stage_str = stage if isinstance(stage, str) and stage else ""
    role_str = role if isinstance(role, str) and role else ""
    if stage_str not in {"planning", "replanning", "execution", "other"}:
        if role_str in {"planning", "planner"} or usage.get("purpose") == "planning":
            stage_str = "replanning" if payload.get("phase") == "replanning" else "planning"
        elif role_str in {"action", "executor"} or usage.get("purpose") == "action":
            stage_str = "execution"
        else:
            stage_str = "other"
    norm_role = {"planning": "planner", "action": "executor"}.get(role_str, role_str or "unknown")
    return stage_str, norm_role


class LiveRunDashboard:
    """Subscribes to RunEvent callbacks and renders live or degraded CLI output."""

    _LINE_EVENTS = frozenset({
        "execution_started",
        "round_started",
        "planning_completed",
        "replanning_completed",
        "action_validation_failed",
        "verification_completed",
        "round_completed",
        "budget_exhausted",
        "execution_completed",
    })

    def __init__(
        self,
        config: AgentConfig,
        *,
        console: Console | None = None,
        no_live: bool = False,
        json_output: bool = False,
    ):
        self.config = config
        self.console = console or Console(soft_wrap=True, safe_box=True)
        self.no_live = no_live
        self.json_output = json_output
        self.live_enabled = (not no_live) and (not json_output) and bool(self.console.is_terminal)

        self._started = perf_counter()
        self._live: Live | None = None

        self.task_id: str | None = None
        self.execution_id: str | None = None
        self.active_round: int = 0
        self.rounds_completed: int = 0
        self.max_rounds: int = config.max_rounds
        self.current_stage: str = "initializing"
        self.active_role: str = "planner"
        self.active_model: str = config.planner_llm_model or config.llm_model
        self.context_mode: str = config.context_mode
        self.adaptive_tier: int | None = None
        self.adaptive_reason: str | None = None
        self.max_adaptive_tier: int | None = None

        self.provider_input_tokens: int = 0
        self.provider_output_tokens: int = 0
        self.provider_total_tokens: int = 0
        self.estimated_tokens: int = 0
        self.has_reported_tokens: bool = False
        self.has_estimated_tokens: bool = False
        self.has_unavailable_tokens: bool = False

        self.llm_calls: int = 0
        self.plan_calls: int = 0
        self.replan_calls: int = 0
        self.exec_calls: int = 0
        self._planning_completed_unmatched: dict[int | None, int] = {}

        self.stage_tokens: dict[str, dict[str, int | None]] = {
            name: {"calls": 0, "input_tokens": None, "output_tokens": None, "total_tokens": 0}
            for name in ("planning", "replanning", "execution", "other")
        }

        self.ave_count: int = 0
        self.replan_count: int = 0
        self.tool_count: int = 0
        self.verification_status: str | None = None
        self.host_test_status: str | None = None
        self.static_check_passed: bool | None = None
        self.final_status: str | None = None
        self.stop_reason: str | None = None
        self.error: str | None = None
        self.elapsed_seconds: float = 0.0
        self.timeline: deque[str] = deque(maxlen=8)

    def __enter__(self) -> "LiveRunDashboard":
        self._started = perf_counter()
        if self.live_enabled:
            self._live = Live(
                self.build_renderable(),
                console=self.console,
                refresh_per_second=8,
                transient=False,
            )
            self._live.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._live is not None:
            try:
                self._live.update(self.build_renderable(), refresh=True)
            finally:
                self._live.__exit__(exc_type, exc, tb)
                self._live = None

    @property
    def internal_verified(self) -> bool:
        return self.verification_status == "verified"

    @property
    def token_measurement_source(self) -> str:
        if self.has_reported_tokens and self.has_estimated_tokens:
            return "mixed"
        if self.has_reported_tokens:
            return "provider_reported"
        if self.has_estimated_tokens:
            return "estimated"
        return "unavailable"

    @property
    def tracked_total_tokens(self) -> int:
        if self.has_reported_tokens or self.has_estimated_tokens:
            return self.provider_total_tokens + self.estimated_tokens
        return 0

    def _update_adaptive(self, payload: dict[str, Any]) -> None:
        if "context_mode" in payload and isinstance(payload["context_mode"], str):
            self.context_mode = payload["context_mode"]
        tier = payload.get("adaptive_tier")
        if tier in {0, 1, 2}:
            self.adaptive_tier = tier
            self.max_adaptive_tier = tier if self.max_adaptive_tier is None else max(self.max_adaptive_tier, tier)
        reason = payload.get("adaptive_reason")
        if isinstance(reason, str) and reason:
            self.adaptive_reason = reason

    def _record_stage_tokens(
        self, stage: str, inp: int | None, out: int | None, tot: int | None, est: int | None
    ) -> None:
        bucket = self.stage_tokens[stage]
        bucket["calls"] = int(bucket["calls"] or 0) + 1
        added_total = tot if tot is not None else est
        if added_total is not None:
            bucket["total_tokens"] = int(bucket["total_tokens"] or 0) + added_total
        if inp is not None:
            bucket["input_tokens"] = int(bucket["input_tokens"] or 0) + inp
        if out is not None:
            bucket["output_tokens"] = int(bucket["output_tokens"] or 0) + out

    def _format_line(self, event: RunEvent) -> str:
        rlabel = f"R{event.round_number}" if event.round_number is not None else "R-"
        sec = f"+{self.elapsed_seconds:.1f}s"
        payload = event.payload if isinstance(event.payload, dict) else {}
        etype = event.event_type
        if etype == "execution_started":
            return f"[{rlabel} {sec}] execution_started (provider={payload.get('provider', self.config.provider)})"
        if etype == "round_started":
            return f"[{rlabel} {sec}] round_started (pending={payload.get('pending_requirements', '?')})"
        if etype == "planning_completed":
            tier = payload.get("adaptive_tier")
            tier_txt = f", tier={tier}" if tier is not None else ""
            return f"[{rlabel} {sec}] planning_completed (model={payload.get('model', self.active_model)}{tier_txt})"
        if etype == "llm_invocation_completed":
            stage, role = _stage_and_role(payload)
            return f"[{rlabel} {sec}] llm_call ({role}/{stage}, model={payload.get('model', self.active_model)})"
        if etype == "tool_action_started":
            target = payload.get("path") or payload.get("query") or ""
            return f"[{rlabel} {sec}] tool_started ({payload.get('action_type', 'tool')} {target})".strip()
        if etype == "tool_action_completed":
            return f"[{rlabel} {sec}] tool_completed ({payload.get('action_type', 'tool')} ok={payload.get('success')})"
        if etype == "action_validation_failed":
            return f"[{rlabel} {sec}] action_validation_failed (step={payload.get('step_id', '?')})"
        if etype == "replanning_completed":
            return f"[{rlabel} {sec}] replanning_completed (ok={payload.get('success')})"
        if etype == "verification_completed":
            return (
                f"[{rlabel} {sec}] verification_completed "
                f"(status={payload.get('status')}, host_test={payload.get('host_test_status')})"
            )
        if etype == "round_completed":
            return (
                f"[{rlabel} {sec}] round_completed "
                f"(status={payload.get('status')}, verify={payload.get('verification_result')})"
            )
        if etype == "budget_exhausted":
            return f"[{rlabel} {sec}] budget_exhausted ({payload.get('dimension', 'budget')})"
        if etype == "execution_completed":
            return f"[{rlabel} {sec}] execution_completed (status={payload.get('status')})"
        return f"[{rlabel} {sec}] {etype}"

    def handle_event(self, event: RunEvent) -> None:
        """Consume one RunEvent and update live/degraded rendering state."""
        self.task_id = event.task_id or self.task_id
        self.execution_id = event.execution_id or self.execution_id
        if event.round_number is not None:
            self.active_round = max(self.active_round, event.round_number)
        if event.elapsed_ms is not None:
            self.elapsed_seconds = event.elapsed_ms / 1000.0
        else:
            self.elapsed_seconds = perf_counter() - self._started

        payload = event.payload if isinstance(event.payload, dict) else {}
        etype = event.event_type
        self._update_adaptive(payload)

        if etype == "execution_started":
            self.current_stage = "initializing"
        elif etype == "round_started":
            self.current_stage = "planning"
            self.active_role = "planner"
            self.active_model = self.config.planner_llm_model or self.config.llm_model
        elif etype == "planning_completed":
            self.current_stage = "execution"
            self.active_role = "planner"
            self.active_model = str(payload.get("model") or self.config.planner_llm_model or self.config.llm_model)
            self.plan_calls += 1
            rnum = event.round_number
            self._planning_completed_unmatched[rnum] = self._planning_completed_unmatched.get(rnum, 0) + 1
        elif etype == "llm_invocation_completed":
            self.llm_calls += 1
            stage, role = _stage_and_role(payload)
            self.current_stage = stage
            self.active_role = role
            if isinstance(payload.get("model"), str) and payload["model"]:
                self.active_model = payload["model"]
            if stage == "planning":
                rnum = event.round_number
                if self._planning_completed_unmatched.get(rnum, 0) > 0:
                    self._planning_completed_unmatched[rnum] -= 1
                else:
                    self.plan_calls += 1
            elif stage == "replanning":
                self.replan_calls += 1
            elif stage == "execution":
                self.exec_calls += 1

            prov, inp, out, tot, est = _extract_llm_tokens(payload)
            if prov == "provider_reported" and inp is not None and out is not None and tot is not None:
                self.has_reported_tokens = True
                self.provider_input_tokens += inp
                self.provider_output_tokens += out
                self.provider_total_tokens += tot
            elif prov == "estimated":
                self.has_estimated_tokens = True
                if est is not None:
                    self.estimated_tokens += est
            else:
                self.has_unavailable_tokens = True
            self._record_stage_tokens(stage, inp, out, tot, est)
        elif etype in {"tool_action_started", "tool_action_completed"}:
            self.current_stage = "execution"
            self.active_role = "executor"
            self.active_model = self.config.executor_llm_model or self.config.llm_model
            if etype == "tool_action_completed":
                self.tool_count += 1
        elif etype == "action_validation_failed":
            self.current_stage = "execution"
            self.active_role = "executor"
            self.ave_count += 1
        elif etype == "replanning_completed":
            self.current_stage = "replanning"
            self.active_role = "planner"
            self.replan_count += 1
        elif etype == "verification_completed":
            self.current_stage = "verification"
            if isinstance(payload.get("status"), str):
                self.verification_status = payload["status"]
            if payload.get("host_test_status") is not None:
                self.host_test_status = str(payload["host_test_status"])
            else:
                self.host_test_status = None
            if isinstance(payload.get("static_check_passed"), bool):
                self.static_check_passed = payload["static_check_passed"]
        elif etype == "round_completed":
            self.rounds_completed += 1
            if isinstance(payload.get("verification_result"), str):
                self.verification_status = payload["verification_result"]
            if payload.get("host_test_status") is not None:
                self.host_test_status = str(payload["host_test_status"])
        elif etype == "recovery_started":
            self.current_stage = "recovery"
        elif etype == "budget_exhausted":
            self.stop_reason = f"budget_exhausted:{payload.get('dimension', 'unknown')}"
        elif etype == "execution_completed":
            self.current_stage = "completed"
            if isinstance(payload.get("status"), str):
                self.final_status = payload["status"]
            if isinstance(payload.get("error"), str) and payload["error"]:
                self.error = payload["error"]

        line = self._format_line(event)
        self.timeline.append(line)

        if self._live is not None:
            self._live.update(self.build_renderable(), refresh=True)
        elif not self.json_output and etype in self._LINE_EVENTS:
            self.console.print(line)

    def build_renderable(self) -> Panel:
        """Build the Rich Panel displayed by rich.live.Live."""
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column()
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column()

        exec_short = (self.execution_id or "-")[:12]
        task_short = (self.task_id or "-")[:12]
        round_str = f"{self.active_round}/{self.max_rounds}"
        tier_str = (
            f"tier {self.adaptive_tier} ({self.adaptive_reason or 'n/a'})"
            if self.adaptive_tier is not None
            else "-"
        )
        context_str = f"{self.context_mode}" + (f" | {tier_str}" if self.context_mode == "adaptive" else "")
        bar = _ascii_progress_bar(self.tracked_total_tokens, self.config.max_token_estimate)
        token_label = (
            f"{self.tracked_total_tokens}/{self.config.max_token_estimate} ({self.token_measurement_source}) {bar}"
        )

        grid.add_row("Execution ID", exec_short, "Task ID", task_short)
        grid.add_row("Round", round_str, "Stage", self.current_stage)
        grid.add_row("Role / Model", f"{self.active_role} / {self.active_model}", "Context", context_str)
        grid.add_row("Tokens", token_label, "Elapsed", f"{self.elapsed_seconds:.2f}s")
        grid.add_row(
            "Calls (P/R/E)",
            f"{self.plan_calls}/{self.replan_calls}/{self.exec_calls}",
            "AVE / Replans",
            f"{self.ave_count} / {self.replan_count}",
        )

        timeline_text = Text("\n".join(self.timeline) if self.timeline else "(waiting for events...)")
        body = Table.grid(padding=(1, 0))
        body.add_row(grid)
        body.add_row(Panel(timeline_text, title="Recent Events", border_style="dim", box=box.ASCII))

        return Panel(
            body,
            title=f"AdaLongHorizon Run ({self.config.provider})",
            border_style="blue",
            box=box.ASCII,
        )

    def to_summary_dict(self, *, final_status: str | None = None, rounds_completed: int | None = None) -> dict[str, Any]:
        """Return machine-readable run summary aligned with telemetry honesty rules."""
        status_val = final_status or self.final_status or "unknown"
        rounds_val = rounds_completed if rounds_completed is not None else max(self.rounds_completed, self.active_round)
        return {
            "task_id": self.task_id,
            "execution_id": self.execution_id,
            "provider": self.config.provider,
            "model": self.config.llm_model,
            "planner_model": self.config.planner_llm_model or self.config.llm_model,
            "executor_model": self.config.executor_llm_model or self.config.llm_model,
            "context_mode": self.context_mode,
            "adaptive_tier": self.adaptive_tier,
            "adaptive_max_tier": self.max_adaptive_tier,
            "status": status_val,
            "rounds_completed": rounds_val,
            "max_rounds": self.max_rounds,
            "llm_calls": self.llm_calls,
            "calls": {
                "planning": self.plan_calls,
                "replanning": self.replan_calls,
                "execution": self.exec_calls,
            },
            "ave_count": self.ave_count,
            "replan_count": self.replan_count,
            "tool_actions": self.tool_count,
            "token_measurement_source": self.token_measurement_source,
            "provider_input_tokens": self.provider_input_tokens if self.has_reported_tokens else None,
            "provider_output_tokens": self.provider_output_tokens if self.has_reported_tokens else None,
            "provider_total_tokens": self.provider_total_tokens if self.has_reported_tokens else None,
            "estimated_tokens": self.estimated_tokens if self.has_estimated_tokens else None,
            "stage_tokens": self.stage_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "internal_verified": self.internal_verified,
            "verification_status": self.verification_status,
            "host_test_status": self.host_test_status,
            "static_check_passed": self.static_check_passed,
            "verification_badge": format_verification_badge(self.internal_verified, self.host_test_status),
            "stop_reason": self.stop_reason,
            "error": self.error,
        }

    def render_final_summary(self, *, final_status: str | None = None, rounds_completed: int | None = None) -> None:
        """Render the final Rich Run Summary panel unless JSON output is requested."""
        if self.json_output:
            return
        summary = self.to_summary_dict(final_status=final_status, rounds_completed=rounds_completed)
        table = Table(show_header=False, box=box.ASCII, expand=False)
        table.add_column("Metric", style="bold cyan", no_wrap=True)
        table.add_column("Value")

        if summary["provider_total_tokens"] is not None:
            token_str = (
                f"{summary['provider_total_tokens']} "
                f"(in={summary['provider_input_tokens']}, out={summary['provider_output_tokens']}, "
                f"source={summary['token_measurement_source']})"
            )
        elif summary["estimated_tokens"] is not None:
            token_str = f"~{summary['estimated_tokens']} (source={summary['token_measurement_source']})"
        else:
            token_str = f"unavailable (source={summary['token_measurement_source']})"

        stage_bits = [
            f"{name}: {stats['total_tokens']} ({stats['calls']} calls)"
            for name, stats in summary["stage_tokens"].items()
            if stats["calls"]
        ]
        table.add_row("Execution ID", str(summary["execution_id"] or "-"))
        table.add_row("Task ID", str(summary["task_id"] or "-"))
        table.add_row("Status", str(summary["status"]))
        table.add_row("Rounds", f"{summary['rounds_completed']} / {summary['max_rounds']}")
        table.add_row("Total Tokens", token_str)
        table.add_row("Stage Tokens", "; ".join(stage_bits) if stage_bits else "none (no LLM calls)")
        table.add_row("Runtime", f"{summary['elapsed_seconds']:.3f}s")
        table.add_row("Verification", str(summary["verification_badge"]))
        if summary["error"]:
            table.add_row("Error", str(summary["error"]))

        border = "green" if summary["internal_verified"] else "yellow"
        self.console.print(Panel(table, title="Run Summary", border_style=border, box=box.ASCII))
