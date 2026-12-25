"""Task lifecycle orchestrator — coordinates inspection, planning,
execution, and verification into a single run.

Phase 3 scope: verification is limited to running the discovered test
command and checking that all plan steps completed.  Independent auditing,
adaptive verification, and sophisticated recovery belong to Phase 4+.
"""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

from .errors import ActionValidationError, BudgetExceeded
from .executor import Executor, record_inspection_observation
from .manager import BoundedExecutionContract, ControlDecisionKind, MEAManager
from .replanning import ReplanDecisionKind, ReplanningController
from .recovery import RecoveryJournal, checkpoint_runtime, reconcile_recovery, repository_identity
from .llm.provider import DeterministicProvider
from .models import (
    AgentConfig, BudgetLedger, ExecutionRecord, IssueSpec, Lifecycle,
    MUTATION_ACTION_TYPES, ObservationBundle, READ_ONLY_ACTION_TYPES,
    RunEvent, StepStatus, TaskState, ToolResult,
)
from .planner import Planner
from .state.store import StateStore
from .state.progress import (
    PersistentTaskState, ProgressStatus, RequirementStatus, RoundTrace, RunTrace,
    create_progress_state, summarize_provider_usage, update_from_verification,
)
from .verifier import HostTestStatus, Verifier
from .telemetry.logger import EventLogger
from .tools.repository import RepositoryAdapter
from .telemetry import TelemetryCollector

_LLM_PROVIDERS = {"ollama", "gemini"}


def _is_test_file_path(path: str) -> bool:
    """Return True if ``path`` matches standard Python test path conventions."""
    normalized = path.replace("\\", "/").strip().lstrip("./")
    if not normalized:
        return False
    parts = [part.lower() for part in normalized.split("/") if part]
    if any(part in {"test", "tests"} for part in parts):
        return True
    basename = parts[-1]
    return (
        basename.startswith("test_")
        or basename.endswith("_test.py")
        or basename == "conftest.py"
    )


def _provider_metadata(config: AgentConfig) -> dict[str, object]:
    metadata: dict[str, object] = {"provider": config.provider, "model": config.llm_model}
    if config.provider == "ollama":
        metadata["thinking_enabled"] = config.ollama_think
    elif config.provider == "gemini":
        metadata["thinking_level"] = config.gemini_thinking_level
    return metadata


def _effective_role_config(config: AgentConfig, role: str) -> tuple[str, str | bool, float | None]:
    model = getattr(config, f"{role}_llm_model") or config.llm_model
    if config.provider == "ollama":
        thinking = getattr(config, f"{role}_thinking")
        thinking = config.ollama_think if thinking is None else thinking
    elif config.provider == "gemini":
        thinking = getattr(config, f"{role}_thinking") or config.gemini_thinking_level
    else:
        thinking = ""
    temperature = getattr(config, f"{role}_temperature")
    if temperature is None:
        temperature = config.temperature
    return model, thinking, temperature


class Orchestrator:
    def __init__(
        self,
        config: AgentConfig,
        provider=None,
        on_event: Callable[[RunEvent], None] | None = None,
    ):
        self.config = config
        self._on_event = on_event
        self.repository = RepositoryAdapter(
            config.workspace,
            max_file_bytes=config.max_file_bytes,
            max_snapshot_files=config.max_snapshot_files,
            timeout=config.command_timeout_seconds,
        )
        state_dir = Path(config.workspace) / config.state_dir
        self.store = StateStore(state_dir)
        self.events = EventLogger(state_dir / "events.jsonl")
        planner_model, planner_thinking, planner_temperature = _effective_role_config(config, "planner")
        executor_model, executor_thinking, executor_temperature = _effective_role_config(config, "executor")
        split = (planner_model, planner_thinking, planner_temperature) != (executor_model, executor_thinking, executor_temperature)
        def make_client(model: str, thinking: str | bool, temperature: float | None):
            if config.provider == "ollama":
                from .llm.ollama import OllamaProvider
                kwargs = {"host": config.ollama_host, "model": model, "think": thinking,
                          "num_gpu": config.ollama_num_gpu}
                if temperature is not None:
                    kwargs["temperature"] = temperature
                if config.ollama_num_ctx is not None:
                    kwargs["num_ctx"] = config.ollama_num_ctx
                return OllamaProvider(**kwargs)
            if config.provider == "gemini":
                from .llm.gemini import GeminiProvider
                kwargs = {"model": model, "thinking_level": thinking or "medium",
                          "timeout": config.gemini_timeout_seconds}
                if temperature is not None:
                    kwargs["temperature"] = temperature
                return GeminiProvider(**kwargs)
            return DeterministicProvider()
        if provider is not None:
            self.provider = provider
            if split:
                from copy import copy
                planner_provider = copy(provider)
                for name, value in (("model", planner_model), ("think", planner_thinking),
                                    ("thinking_level", planner_thinking), ("temperature", planner_temperature),
                                    ("num_ctx", config.ollama_num_ctx)):
                    if hasattr(planner_provider, name) or name in {"model", "think", "thinking_level", "temperature", "num_ctx"}:
                        setattr(planner_provider, name, value)
            else:
                planner_provider = provider
        else:
            self.provider = make_client(executor_model, executor_thinking, executor_temperature)
            planner_provider = make_client(planner_model, planner_thinking, planner_temperature) if split else self.provider
        self.planner = Planner(
            planner_provider if config.provider in _LLM_PROVIDERS else None,
            context_mode=config.context_mode,
        )
        self.planner_model = planner_model
        self.executor_model = executor_model
        self.planner_thinking = planner_thinking
        self.executor_thinking = executor_thinking
        self.verifier = Verifier()
        self.manager = MEAManager()
        self.last_run_trace: RunTrace | None = None
        self._last_recovery_telemetry: TelemetryCollector | None = None

    def run(
        self, issue: IssueSpec, budget: BudgetLedger | None = None,
        persistent_state: PersistentTaskState | None = None,
        requirement_checks: dict[str, list[str]] | None = None,
        round_id: int = 1,
        contract: BoundedExecutionContract | None = None,
        telemetry: TelemetryCollector | None = None,
        has_prior_verified_mutation: bool = False,
        initial_observations: list[dict[str, Any]] | None = None,
        prior_round_feedback: str | None = None,
        modified_files_summary: list[str] | None = None,
        prior_round_diff_summary: str | None = None,
        on_event: Callable[[RunEvent], None] | None = None,
    ) -> tuple[TaskState, ObservationBundle]:
        task_id = uuid4().hex
        created_telemetry = telemetry is None
        callback = on_event if on_event is not None else self._on_event
        collector = telemetry or TelemetryCollector(
            self.store.root, persistent_state.task_id if persistent_state is not None else task_id,
            metadata=_provider_metadata(self.config),
            on_event=callback,
        )
        if created_telemetry:
            collector.emit("execution_started", {"provider": self.config.provider,
                "context_mode": self.config.context_mode}, round_number=round_id)
        with self.store.task_lock(task_id):
            if persistent_state is None:
                result = self._run_with_ownership(
                    issue, budget, persistent_state, requirement_checks, round_id, contract, task_id, collector,
                    has_prior_verified_mutation,
                    initial_observations=initial_observations,
                    prior_round_feedback=prior_round_feedback,
                    modified_files_summary=modified_files_summary,
                    prior_round_diff_summary=prior_round_diff_summary,
                )
            else:
                with self.store.task_lock(persistent_state.task_id):
                    result = self._run_with_ownership(
                        issue, budget, persistent_state, requirement_checks, round_id, contract, task_id, collector,
                        has_prior_verified_mutation,
                        initial_observations=initial_observations,
                        prior_round_feedback=prior_round_feedback,
                        modified_files_summary=modified_files_summary,
                        prior_round_diff_summary=prior_round_diff_summary,
                    )
            if created_telemetry:
                collector.write_summary()
            return result

    def _run_with_ownership(
        self, issue: IssueSpec, budget: BudgetLedger | None,
        persistent_state: PersistentTaskState | None,
        requirement_checks: dict[str, list[str]] | None, round_id: int,
        contract: BoundedExecutionContract | None, task_id: str, telemetry: TelemetryCollector,
        has_prior_verified_mutation: bool,
        initial_observations: list[dict[str, Any]] | None = None,
        prior_round_feedback: str | None = None,
        modified_files_summary: list[str] | None = None,
        prior_round_diff_summary: str | None = None,
    ) -> tuple[TaskState, ObservationBundle]:
        state = TaskState(
            issue,
            budget=budget or BudgetLedger(
                command_timeout_seconds=self.config.command_timeout_seconds,
                max_token_estimate=self.config.max_token_estimate,
            ),
            task_id=task_id,
        )
        state.transient["round_index"] = round_id
        if initial_observations:
            state.transient["inspection_observations"] = [dict(item) for item in initial_observations]
        if prior_round_feedback:
            state.transient["prior_round_feedback"] = prior_round_feedback
        if modified_files_summary:
            state.transient["modified_files_summary"] = list(modified_files_summary)
        if round_id > 1 and prior_round_diff_summary:
            state.transient["prior_round_diff_summary"] = prior_round_diff_summary
        if persistent_state is not None and persistent_state.rounds:
            prev_round = persistent_state.rounds[-1]
            state.transient["last_verification_failed"] = (
                prev_round.host_test_status == HostTestStatus.TEST_FAILED.value
                or prev_round.static_check_passed is False
            )
        obs = ObservationBundle(state.task_id)
        planning_telemetry_emitted = False
        planning_started: float | None = None
        self._save_event(state, "task_created")

        try:
            # --- INSPECTING ---
            state.transition(Lifecycle.INSPECTING)
            snapshot = self.repository.inspect()
            state.transient["checkpoint"] = self.repository.checkpoint()
            self._save_event(state, "repository_inspected", {"file_count": len(snapshot.files)})

            # --- PLANNING ---
            state.transition(Lifecycle.PLANNING)
            planning_started = perf_counter()
            state.plan = self.planner.create_plan(
                issue, snapshot, state, state.budget, persistent_state=persistent_state,
                contract=contract,
            )
            planning_payload = {"success": True,
                "role": "planner", "stage": "planning", "model": self.planner_model, "thinking": self.planner_thinking,
                "context_mode": self.config.context_mode,
                "adaptive_tier": state.transient.get("adaptive_tier"),
                "adaptive_reason": state.transient.get("adaptive_reason"),
                "local_duration_ms": round((perf_counter() - planning_started) * 1000, 3),
                "duration_source": "locally_measured"}
            telemetry.emit("planning_completed", planning_payload, round_number=round_id)
            if self.config.provider in _LLM_PROVIDERS:
                usage = state.transient.get("last_llm_usage")
                measurement = (
                    "provider_reported" if isinstance(usage, dict) and usage.get("usage_available") is True
                    else "estimated" if isinstance(usage, dict) and usage.get("estimated_tokens") is not None
                    else "unavailable"
                )
                telemetry.emit("llm_invocation_completed", {
                    **planning_payload,
                    "token_measurement_source": measurement,
                    "usage": usage,
                }, round_number=round_id)
                planning_telemetry_emitted = True
            if contract is not None:
                state.plan.requirement_ids = list(contract.requirement_ids)
            recovery_id = repository_identity(snapshot.root, snapshot.baseline_commit)
            journal = RecoveryJournal(self.store, state.task_id, recovery_id)
            checkpoint_runtime(
                self.store, state, recovery_id, state.transient["checkpoint"], journal.sequence,
                persistent_state.task_id if persistent_state is not None else None, telemetry.execution_id,
            )
            telemetry.emit("checkpoint_created", {"journal_position": journal.sequence}, round_number=round_id)
            self._save_event(state, "plan_created", {
                "steps": [s.step_id for s in state.plan.steps],
                "llm_usage": state.transient.get("last_llm_usage"),
            })

            return self._execute_and_verify(
                state, snapshot, obs, recovery_id, journal,
                persistent_state=persistent_state,
                requirement_checks=requirement_checks,
                round_id=round_id, contract=contract, telemetry=telemetry,
                has_prior_verified_mutation=has_prior_verified_mutation,
            )
        except BudgetExceeded as exc:
            if state.status not in {Lifecycle.COMPLETED, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED}:
                state.transition(Lifecycle.BUDGET_EXHAUSTED)
            payload = self._budget_exhaustion_payload(state, exc)
            if state.status == Lifecycle.BUDGET_EXHAUSTED and not planning_telemetry_emitted:
                self._emit_recorded_planning_failure(state, telemetry, round_id, planning_started=planning_started)
            obs.notes.append(str(exc))
            telemetry.emit("budget_exhausted", payload, round_number=round_id)
            telemetry.emit("execution_completed", {"status": state.status.value, "error": str(exc)}, round_number=round_id)
            self._save_event(state, "task_finished", {
                "status": state.status.value, "error": str(exc), "budget_exhaustion": payload,
            })
            return state, obs
        except Exception as exc:
            if state.status == Lifecycle.PLANNING and self.config.provider in _LLM_PROVIDERS and not planning_telemetry_emitted:
                self._emit_recorded_planning_failure(state, telemetry, round_id, error=exc, planning_started=planning_started)
            state.transient["error"] = str(exc)
            terminal = {Lifecycle.COMPLETED, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED}
            if state.status not in terminal:
                state.transition(Lifecycle.FAILED)
            obs.notes.append(f"{type(exc).__name__}: {exc}")
            telemetry.emit("execution_completed", {"status": state.status.value, "error": type(exc).__name__}, round_number=round_id)
            self._save_event(state, "task_finished", {
                "status": state.status.value,
                "error": state.transient.get("error"),
                "llm_usage": state.transient.get("last_llm_usage"),
                "verification_result": state.transient.get("verification_result"),
            })
            return state, obs

    def _execute_and_verify(
        self,
        state: TaskState,
        snapshot: RepositorySnapshot,
        obs: ObservationBundle,
        recovery_id: str,
        journal: RecoveryJournal,
        persistent_state: PersistentTaskState | None = None,
        requirement_checks: dict[str, list[str]] | None = None,
        round_id: int = 1,
        contract: BoundedExecutionContract | None = None, telemetry: TelemetryCollector | None = None,
        has_prior_verified_mutation: bool = False,
    ) -> tuple[TaskState, ObservationBundle]:
        try:
            # Seed obs.execution_records from recovered records if any
            if state.transient.get("recovered_execution_records") and not obs.execution_records:
                for rec_dict in state.transient["recovered_execution_records"]:
                    tool_res = ToolResult(**rec_dict["tool_result"]) if isinstance(rec_dict.get("tool_result"), dict) else rec_dict.get("tool_result")
                    obs.execution_records.append(ExecutionRecord(
                        step_id=rec_dict["step_id"],
                        expected_files=rec_dict["expected_files"],
                        action=rec_dict["action"],
                        before_content=rec_dict.get("before_content"),
                        tool_result=tool_res,
                        active=rec_dict.get("active", True),
                    ))

            # --- EXECUTING ---
            if state.status != Lifecycle.EXECUTING:
                state.transition(Lifecycle.EXECUTING)
            executor = Executor(
                self.repository, self.provider, journal=journal, telemetry=telemetry,
                round_number=round_id, context_mode=self.config.context_mode,
            )
            state.transient["round_index"] = round_id
            replanning = ReplanningController(
                self.config, self.verifier, state=state, contract=contract, snapshot=snapshot,
            )
            while executor.eligible_step(state):
                active_step = executor.eligible_step(state)
                before_records = len(obs.execution_records)
                state.transient.pop("finish_requested", None)
                try:
                    executed = executor.execute_next(state, snapshot, obs)
                    error = None
                except ActionValidationError as exc:
                    executed = False
                    error = exc
                    state.transient.pop("last_action_error", None)
                    state.transient["last_action_validation_error"] = {
                        "step_id": exc.step_id,
                        "message": str(exc),
                    }
                except Exception as exc:
                    executed = False
                    error = exc
                    state.transient["last_action_error"] = {
                        "step_id": active_step.step_id if active_step else None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                record = obs.execution_records[-1] if len(obs.execution_records) > before_records else None
                assessment = self.verifier.assess_execution_record(self.repository, record) if record else None
                finish_requested = bool(state.transient.get("finish_requested"))
                has_mutations = any(
                    r.active and r.tool_result.success and r.action.get("type") in MUTATION_ACTION_TYPES
                    for r in obs.execution_records
                )
                has_observations = any(
                    r.active and r.tool_result.success and r.action.get("type") in READ_ONLY_ACTION_TYPES
                    for r in obs.execution_records
                )
                outcome = replanning.classify(
                    record, assessment, error,
                    step_id=active_step.step_id if active_step else None,
                    finish_requested=finish_requested,
                    has_mutations=has_mutations,
                    has_observations=has_observations,
                )
                if isinstance(error, BudgetExceeded):
                    raise error
                decision = replanning.decide(outcome, assessment)
                state.transient.setdefault("execution_outcomes", []).append({
                    "kind": outcome.kind.value, "reason": outcome.reason.value if outcome.reason else None,
                    "signature": outcome.signature, "detail": outcome.detail,
                    "assessment": assessment.status.value if assessment else None,
                })
                checkpoint_runtime(
                    self.store, state, recovery_id, self.repository.checkpoint(), journal.sequence,
                    persistent_state.task_id if persistent_state is not None else None, telemetry.execution_id if telemetry else None,
                )
                if telemetry: telemetry.emit("checkpoint_created", {"journal_position": journal.sequence}, round_number=round_id)
                if decision == ReplanDecisionKind.CONTINUE:
                    if executed:
                        self._save_event(state, "step_executed", {
                            "step": state.transient.get("last_step"),
                            "llm_usage": state.transient.get("last_llm_usage"),
                        })
                        continue
                    break
                if decision == ReplanDecisionKind.RETRY:
                    if record is not None:
                        record.active = False
                    retry_step_id = outcome.step_id or (active_step.step_id if active_step else None)
                    step = next((item for item in state.plan.steps if item.step_id == retry_step_id), None)
                    if step is not None:
                        step.status = StepStatus.PENDING
                    continue
                can_afford_replan = (
                    self.config.provider not in _LLM_PROVIDERS
                    or (state.budget.max_llm_calls - state.budget.llm_calls) >= 2
                )
                if decision == ReplanDecisionKind.REPLAN and contract is not None and state.plan is not None and can_afford_replan:
                    state.transient["replan_count"] = int(state.transient.get("replan_count", 0)) + 1
                    old_plan = state.plan
                    replan_snapshot = self.repository.inspect()
                    replan_started = perf_counter()
                    usage_start = len(state.transient.get("llm_usage", []))
                    try:
                        candidate = self.planner.create_revised_plan(
                            state.issue, replan_snapshot, state, state.budget,
                            replanning.context(state, contract, replan_snapshot),
                        )
                        errors = replanning.validate_candidate(
                            candidate, state, contract, replan_snapshot, outcome=outcome,
                        )
                    except Exception as exc:
                        candidate, errors = None, [f"revision proposal failed: {type(exc).__name__}: {exc}"]
                    finally:
                        if telemetry is not None and self.config.provider in _LLM_PROVIDERS:
                            for usage in state.transient.get("llm_usage", [])[usage_start:]:
                                if usage.get("purpose") != "planning":
                                    continue
                                measurement = (
                                    "provider_reported" if usage.get("usage_available") is True
                                    else "estimated" if usage.get("estimated_tokens") is not None
                                    else "unavailable"
                                )
                                effective_success = bool(usage.get("success", False)) and usage.get("plan_valid") is not False
                                telemetry.emit("llm_invocation_completed", {
                                    "role": "planner", "stage": "replanning", "model": self.planner_model,
                                    "thinking": self.planner_thinking, "context_mode": self.config.context_mode,
                                    "adaptive_tier": state.transient.get("adaptive_tier"),
                                    "adaptive_reason": state.transient.get("adaptive_reason"),
                                    "success": effective_success, "usage": usage,
                                    "token_measurement_source": measurement,
                                    "local_duration_ms": round((perf_counter() - replan_started) * 1000, 3),
                                    "local_duration_source": "locally_measured",
                                }, round_number=round_id)
                    if candidate is not None and not errors:
                        replanning.activate(
                            old_plan, candidate, contract, replan_snapshot, outcome,
                            observation_keys=state.transient.get("round_observation_keys"),
                        )
                        if record is not None:
                            record.active = False
                        state.plan = candidate
                        state.transient.pop("last_action_error", None)
                        state.transient.pop("last_action_validation_error", None)
                        state.transient["replan_history"] = [asdict(item) for item in replanning.history]
                        checkpoint_runtime(
                            self.store, state, recovery_id, self.repository.checkpoint(), journal.sequence,
                            persistent_state.task_id if persistent_state is not None else None, telemetry.execution_id if telemetry else None,
                        )
                        if telemetry: telemetry.emit("checkpoint_created", {"journal_position": journal.sequence}, round_number=round_id)
                        self._save_event(state, "plan_revised", {"version": candidate.version, "reason": candidate.revision_reason})
                        if telemetry: telemetry.emit("replanning_completed", {"success": True, "version": candidate.version,
                            "local_duration_ms": round((perf_counter() - replan_started) * 1000, 3), "duration_source": "locally_measured"}, round_number=round_id)
                        continue
                    replanning.reject(old_plan, outcome, "; ".join(errors))
                    state.transient["replan_history"] = [asdict(item) for item in replanning.history]
                    if telemetry: telemetry.emit("replanning_completed", {"success": False,
                        "error": "; ".join(errors)[:500],
                        "local_duration_ms": round((perf_counter() - replan_started) * 1000, 3),
                        "duration_source": "locally_measured"}, round_number=round_id)
                if error is not None:
                    state.transient["error"] = f"{type(error).__name__}: {error}"
                obs.notes.append(f"Execution stopped: {outcome.kind.value}: {outcome.detail}")
                break
            state.transient["replan_history"] = [asdict(item) for item in replanning.history]

            # --- VERIFYING ---
            state.transition(Lifecycle.VERIFYING)
            verification_started = perf_counter()
            mutation_count = sum(
                1 for r in obs.execution_records
                if r.active and r.action.get("type") in MUTATION_ACTION_TYPES
            )
            read_only_count = sum(
                1 for r in obs.execution_records
                if r.active and r.action.get("type") in READ_ONLY_ACTION_TYPES
            )
            if mutation_count == 0 and not has_prior_verified_mutation and read_only_count > 0:
                test_result = None
            else:
                test_command = snapshot.test_command or [sys.executable, "-m", "pytest", "-q"]
                state.budget.record("tool")
                test_result = self.repository.run_command(test_command, timeout=state.budget.command_timeout_seconds)
                obs.results.append(test_result)
            verification = self.verifier.verify(
                self.repository, obs.execution_records, test_result,
                has_prior_verified_mutation=has_prior_verified_mutation,
            )
            if telemetry: telemetry.emit("verification_completed", {
                "status": verification.status.value,
                "host_test_status": verification.host_test_status.value if verification.host_test_status else None,
                "static_check_passed": verification.static_check_passed,
                "failure_count": len(verification.failures),
                "local_duration_ms": round((perf_counter() - verification_started) * 1000, 3),
                "duration_source": "locally_measured",
                "context_mode": self.config.context_mode,
                "adaptive_tier": state.transient.get("adaptive_tier"),
                "adaptive_reason": state.transient.get("adaptive_reason"),
            }, round_number=round_id)
            state.transient["last_verification_failed"] = not verification.verified
            state.transient["last_verification_failure"] = verification.failures[:3]
            obs.audit_result = verification
            state.transient["verification_result"] = verification.to_dict()
            checkpoint_runtime(
                self.store, state, recovery_id, self.repository.checkpoint(), journal.sequence,
                persistent_state.task_id if persistent_state is not None else None, telemetry.execution_id if telemetry else None,
            )
            if telemetry: telemetry.emit("checkpoint_created", {"journal_position": journal.sequence}, round_number=round_id)
            obs.notes.append(f"Independent verification: {verification.status.value}.")
            if verification.failures:
                obs.notes.extend(verification.failures)

            if persistent_state is not None and requirement_checks is not None and test_result is not None:
                update_from_verification(
                    persistent_state, verification, requirement_checks, test_result, round_id=round_id,
                )
                self.store.save_progress(persistent_state)

            finish_requested = bool(state.transient.get("finish_requested"))
            all_steps_done = state.plan is not None and all(
                (step.status in {StepStatus.COMPLETED, StepStatus.SKIPPED} if finish_requested else step.status == StepStatus.COMPLETED)
                for step in state.plan.steps
            )

            if verification.verified and all_steps_done:
                state.budget.clear_failures()
                state.transition(Lifecycle.COMPLETED)
            elif (
                mutation_count == 0
                and read_only_count > 0
                and all_steps_done
                and verification.static_check_passed is not False
                and test_result is None
            ):
                # Read-only inspection rounds intentionally defer mutation and test
                # verification to a subsequent round; do not penalize consecutive failures.
                state.transition(Lifecycle.BLOCKED)
            elif (
                all_steps_done
                and verification.static_check_passed is not False
                and verification.host_test_status == HostTestStatus.ENV_UNAVAILABLE
            ):
                # Host tests are unavailable; do not penalize consecutive identical failures
                # so multi-round recovery (e.g., test-only edit guard) is governed by
                # stagnation_rounds / max_rounds. Verification remains unverified (BLOCKED).
                state.transition(Lifecycle.BLOCKED)
            elif not all_steps_done or not verification.verified:
                if not all_steps_done:
                    obs.notes.append("Plan execution stopped before all steps were completed.")
                state.budget.record_failure("verification:" + "|".join(verification.failures)[:200])
                state.transition(Lifecycle.BLOCKED)
            else:
                detail = f"{test_result.exit_code}:{test_result.stderr[-200:]}" if test_result is not None else "no_test_result"
                state.budget.record_failure(detail)
                state.transition(Lifecycle.BLOCKED)

        except BudgetExceeded as exc:
            if state.status not in {Lifecycle.COMPLETED, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED}:
                state.transition(Lifecycle.BUDGET_EXHAUSTED)
            payload = self._budget_exhaustion_payload(state, exc)
            if telemetry:
                telemetry.emit("budget_exhausted", payload, round_number=round_id)
            obs.notes.append(str(exc))
        except Exception as exc:
            state.transient["error"] = str(exc)
            terminal = {Lifecycle.COMPLETED, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED}
            if state.status not in terminal:
                state.transition(Lifecycle.FAILED)
            obs.notes.append(f"{type(exc).__name__}: {exc}")

        self._save_event(state, "task_finished", {
            "status": state.status.value,
            "error": state.transient.get("error"),
            "budget_exhaustion": state.transient.get("budget_exhaustion"),
            "llm_usage": state.transient.get("last_llm_usage"),
            "verification_result": state.transient.get("verification_result"),
        })
        if telemetry:
            telemetry.emit("execution_completed", {
                "status": state.status.value,
                "error": state.transient.get("error"),
                "budget_exhaustion": state.transient.get("budget_exhaustion"),
            }, round_number=round_id)
        return state, obs

    def recover(self, task_id: str) -> TaskState:
        """Load/reconcile a runtime checkpoint; callers must resume normal verification afterward."""
        with self.store.task_lock(task_id):
            return self._recover_with_ownership(task_id)

    def _recover_with_ownership(self, task_id: str) -> TaskState:
        snapshot = self.repository.inspect()
        recovery_id = repository_identity(snapshot.root, snapshot.baseline_commit)
        checkpoint, _ = self.store.load_recovery_checkpoint(task_id, recovery_id)
        telemetry = TelemetryCollector(
            self.store.root,
            checkpoint.persistent_task_id or task_id,
            execution_id=checkpoint.telemetry_execution_id,
            metadata=_provider_metadata(self.config),
            on_event=self._on_event,
        )
        telemetry.emit("recovery_started", {"runtime_task_id": task_id})
        started = perf_counter()
        try:
            state = reconcile_recovery(
                self.store, self.verifier, self.repository, task_id, recovery_id,
            )
        except Exception as exc:
            telemetry.emit("recovery_completed", {"success": False, "error": type(exc).__name__,
                "local_duration_ms": round((perf_counter() - started) * 1000, 3),
                "duration_source": "locally_measured"})
            telemetry.write_summary()
            raise
        telemetry.emit("recovery_completed", {"success": True,
            "local_duration_ms": round((perf_counter() - started) * 1000, 3), "duration_source": "locally_measured"})
        telemetry.write_summary()
        self._last_recovery_telemetry = telemetry
        self._save_event(state, "recovery_reconciled", state.transient.get("recovery", {}))
        return state

    def resume(
        self,
        task_id: str,
        persistent_state: PersistentTaskState | None = None,
        requirement_checks: dict[str, list[str]] | None = None,
        round_id: int = 1,
        contract: BoundedExecutionContract | None = None,
    ) -> tuple[TaskState, ObservationBundle]:
        """Resume execution of an interrupted task after recovering its checkpoint and journal."""
        with self.store.task_lock(task_id):
            state = self.recover(task_id)
            snapshot = self.repository.inspect()
            recovery_id = repository_identity(snapshot.root, snapshot.baseline_commit)
            journal = RecoveryJournal(self.store, state.task_id, recovery_id)
            obs = ObservationBundle(state.task_id)
            result = self._execute_and_verify(
                state, snapshot, obs, recovery_id, journal,
                persistent_state=persistent_state,
                requirement_checks=requirement_checks,
                round_id=round_id, contract=contract, telemetry=self._last_recovery_telemetry,
            )
            if self._last_recovery_telemetry is not None:
                self._last_recovery_telemetry.write_summary()
            return result

    def run_persistent_round(
        self,
        persistent_state: PersistentTaskState,
        requirement_checks: dict[str, list[str]],
        budget: BudgetLedger | None = None,
    ) -> tuple[TaskState, ObservationBundle]:
        """Execute exactly one fresh runtime round against durable verified state."""
        issue = IssueSpec(
            title=persistent_state.issue["title"],
            description=persistent_state.issue["description"],
            acceptance_criteria=list(persistent_state.issue["acceptance_criteria"]),
            issue_id=persistent_state.issue["issue_id"],
        )
        return self.run(
            issue, budget, persistent_state=persistent_state,
            requirement_checks=requirement_checks,
        )

    def run_persistent(
        self,
        issue: IssueSpec,
        budget: BudgetLedger | None = None,
        on_event: Callable[[RunEvent], None] | None = None,
    ) -> tuple[PersistentTaskState, list[tuple[TaskState, ObservationBundle]]]:
        """Create durable progress, then run the explicit bounded M3 MEA loop."""
        task_id = uuid4().hex
        with self.store.task_lock(task_id):
            return self._run_persistent_with_ownership(issue, budget, task_id, on_event=on_event)

    def _run_persistent_with_ownership(
        self,
        issue: IssueSpec,
        budget: BudgetLedger | None,
        task_id: str,
        on_event: Callable[[RunEvent], None] | None = None,
    ) -> tuple[PersistentTaskState, list[tuple[TaskState, ObservationBundle]]]:
        run_started = perf_counter()
        self.last_run_trace = None
        shared_budget = budget or BudgetLedger(
            command_timeout_seconds=self.config.command_timeout_seconds,
            max_token_estimate=self.config.max_token_estimate,
        )
        run_id = uuid4().hex
        callback = on_event if on_event is not None else self._on_event
        telemetry = TelemetryCollector(
            self.store.root,
            task_id,
            metadata=_provider_metadata(self.config),
            on_event=callback,
        )
        telemetry.emit("execution_started", {"provider": self.config.provider})
        progress = create_progress_state(task_id, issue)
        self.store.save_progress(progress)
        # Hold the durable task ownership across every M3 runtime round.
        with self.store.task_lock(task_id):
            return self._run_persistent_rounds(issue, shared_budget, progress, task_id, run_started, run_id, telemetry)

    def _workspace_changed_files(self) -> list[str]:
        """Return changed workspace paths excluding ignored runtime/artifact directories."""
        return [
            path for path in self.repository.changed_files()
            if not any(part in self.repository.IGNORED for part in Path(path).parts)
            and not path.endswith((".pyc", ".pyo"))
        ]

    def _workspace_diff_signature(self) -> str:
        """Compute a compact signature of current non-ignored workspace modifications."""
        changed = sorted(self._workspace_changed_files())
        hasher = sha256()
        for rel in changed:
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            try:
                resolved = self.repository._path(rel)
                if resolved.is_file():
                    hasher.update(resolved.read_bytes())
                else:
                    hasher.update(b"<missing>")
            except Exception:
                hasher.update(b"<unreadable>")
            hasher.update(b"\x00")
        return hasher.hexdigest()

    @staticmethod
    def _format_test_failure_feedback(test_result: ToolResult | None) -> str:
        if test_result is None:
            return "Host tests failed."
        combined = "\n".join(part for part in (test_result.stdout, test_result.stderr) if part).strip()
        if len(combined) > 1500:
            combined = combined[-1500:]
        return f"Host tests failed (exit_code={test_result.exit_code}):\n{combined}" if combined else f"Host tests failed (exit_code={test_result.exit_code})."

    def _run_persistent_rounds(self, issue, shared_budget, progress, task_id, run_started, run_id, telemetry):
        rounds: list[tuple[TaskState, ObservationBundle]] = []
        accumulated_observations: list[dict[str, Any]] = []
        seen_observation_keys: set[str] = set()
        prior_round_feedback: str | None = None
        stagnant_rounds = 0
        while True:
            if self.config.provider in _LLM_PROVIDERS:
                decision = self.manager.decide(
                    progress, shared_budget, max_rounds=self.config.max_rounds, min_llm_calls=2,
                )
            else:
                decision = self.manager.decide(
                    progress, shared_budget, max_rounds=self.config.max_rounds,
                )
            if decision.kind == ControlDecisionKind.DONE:
                break
            if decision.kind == ControlDecisionKind.BLOCKED:
                progress.status = ProgressStatus.BLOCKED
                self.store.save_progress(progress)
                break

            contract = decision.contract
            if contract is None:  # Defensive: EXECUTE decisions must always carry a contract.
                progress.status = ProgressStatus.BLOCKED
                self.store.save_progress(progress)
                break
            started = perf_counter()
            telemetry.emit("round_started", {"pending_requirements": sum(item.status.value == "pending" for item in progress.requirements)}, round_number=contract.round_id)
            previously_completed = {
                item.requirement_id for item in progress.requirements
                if item.status.value == "completed"
            }
            pending_before = sum(item.status.value == "pending" for item in progress.requirements)
            pending_ids_before = [
                item.requirement_id for item in progress.requirements
                if item.status.value == "pending"
            ]
            tools_before = shared_budget.tool_actions
            diff_before = self._workspace_diff_signature()
            changed_before = self._workspace_changed_files()
            modified_summary = sorted(dict.fromkeys([*progress.artifacts, *changed_before]))
            prior_round_diff = (
                self.repository.compact_diff(changed_before, max_chars=1_500)
                if contract.round_id > 1 and changed_before
                else None
            )
            state, observations = self.run(
                contract.to_issue(progress.issue), shared_budget, persistent_state=progress,
                round_id=contract.round_id, contract=contract, telemetry=telemetry,
                has_prior_verified_mutation=bool(progress.artifacts),
                initial_observations=accumulated_observations,
                prior_round_feedback=prior_round_feedback,
                modified_files_summary=modified_summary,
                prior_round_diff_summary=prior_round_diff,
            )
            rounds.append((state, observations))
            diff_after = self._workspace_diff_signature()
            has_new_diff = diff_after != diff_before
            verification = observations.audit_result
            if verification is None:
                # A failed runtime cannot manufacture audit success.
                progress.status = ProgressStatus.BLOCKED
                self.store.save_progress(progress)
                progress = self.store.load_progress(task_id)
                break
            mapped_checks = sorted({
                check.name
                for index, record in enumerate(observations.execution_records)
                if record.tool_result.success
                for check in verification.checks
                if check.name.startswith(f"execution_record_{index}_")
            })
            test_result = next(
                (r for r in reversed(observations.results) if r.operation == "run_command"), None,
            )
            if mapped_checks and test_result is not None:
                update_from_verification(
                    progress, verification, {contract.requirement_ids[0]: mapped_checks},
                    test_result, contract.round_id,
                )
            newly_verified = sum(
                item.status.value == "completed" and item.requirement_id not in previously_completed
                for item in progress.requirements
            )
            trace = progress.rounds[-1] if progress.rounds and progress.rounds[-1].round_id == contract.round_id else None
            if trace is None:
                trace = RoundTrace(task_id, contract.round_id)
                progress.rounds.append(trace)
            usage = state.transient.get("llm_usage", [])
            provider_usage = summarize_provider_usage(
                usage, llm_provider_enabled=self.config.provider in _LLM_PROVIDERS,
            )
            trace.llm_calls = provider_usage.llm_calls
            trace.input_tokens = provider_usage.input_tokens
            trace.output_tokens = provider_usage.output_tokens
            trace.total_tokens = provider_usage.total_tokens
            trace.provider_latency_ms = provider_usage.provider_latency_ms
            trace.tool_calls = shared_budget.tool_actions - tools_before
            trace.planning_calls = sum(
                item.get("purpose") == "planning" for item in usage
            ) if self.config.provider in _LLM_PROVIDERS else 0
            trace.verification_calls = 1 + int("verification_result" in state.transient)
            trace.execution_time_seconds = perf_counter() - started
            trace.planning_result = "accepted" if state.plan is not None else "failed"
            trace.verification_result = verification.status.value
            trace.host_test_status = verification.host_test_status.value if verification.host_test_status else None
            trace.static_check_passed = verification.static_check_passed
            trace.pending_requirements = pending_before
            trace.pending_requirement_ids = pending_ids_before
            trace.newly_verified_requirements = newly_verified
            trace.final_outcome = state.status.value.lower()
            telemetry.emit("round_completed", {
                "status": state.status.value,
                "verification_result": verification.status.value,
                "host_test_status": trace.host_test_status,
                "static_check_passed": trace.static_check_passed,
                "local_duration_ms": round((perf_counter() - started) * 1000, 3),
                "duration_source": "locally_measured",
            }, round_number=contract.round_id)
            trace.revision_history = list(state.transient.get("replan_history", []))

            round_obs_keys = set(state.transient.get("round_observation_keys", []))
            new_unique_obs = bool(round_obs_keys - seen_observation_keys)
            seen_observation_keys.update(round_obs_keys)
            for item in state.transient.get("inspection_observations", []):
                if isinstance(item, dict):
                    accumulated_observations, _ = record_inspection_observation(accumulated_observations, item)

            round_mutations = 0
            read_only_count = 0
            for record in observations.execution_records:
                if not record.active or not record.tool_result.success:
                    continue
                action_type = record.action.get("type")
                if action_type in MUTATION_ACTION_TYPES:
                    round_mutations += 1
                    if record.action.get("path") and record.action["path"] not in progress.artifacts:
                        progress.artifacts.append(record.action["path"])
                elif action_type in READ_ONLY_ACTION_TYPES:
                    read_only_count += 1

            made_progress = has_new_diff or new_unique_obs or newly_verified > 0
            stagnant_rounds = 0 if made_progress else (stagnant_rounds + 1)

            changed_files = self._workspace_changed_files()
            has_any_workspace_edits = bool(changed_files)
            has_non_test_edits = any(not _is_test_file_path(p) for p in changed_files)
            plan_expected_files = [
                path
                for step in (state.plan.steps if state.plan is not None else [])
                for path in step.expected_files
                if isinstance(path, str) and path.strip()
            ]
            plan_targets_only_tests = bool(plan_expected_files) and all(
                _is_test_file_path(p) for p in plan_expected_files
            )
            static_ok = verification.static_check_passed is not False
            finish_requested = bool(state.transient.get("finish_requested"))
            plan_done_or_finished = (
                state.plan is not None and all(
                    step.status in {StepStatus.COMPLETED, StepStatus.SKIPPED}
                    for step in state.plan.steps
                )
            ) or finish_requested
            host_status = verification.host_test_status

            requirement = next(
                item for item in progress.requirements
                if item.requirement_id == contract.requirement_ids[0]
            )
            if state.status == Lifecycle.BUDGET_EXHAUSTED:
                progress.status = ProgressStatus.BLOCKED
                trace.stop_reason = "budget_exhausted"
            elif requirement.status == RequirementStatus.COMPLETED and newly_verified > 0:
                prior_round_feedback = None
                trace.stop_reason = "requirement_verified"
            elif verification.static_check_passed is False:
                if stagnant_rounds >= 2:
                    progress.status = ProgressStatus.BLOCKED
                    trace.stop_reason = "stagnation"
                else:
                    prior_round_feedback = (
                        "Local Python syntax check failed:\n" + "\n".join(verification.syntax_errors[:10])
                    )
                    trace.stop_reason = "continue_syntax_repair"
            elif host_status == HostTestStatus.TEST_FAILED:
                if stagnant_rounds >= 2:
                    progress.status = ProgressStatus.BLOCKED
                    trace.stop_reason = "stagnation"
                else:
                    prior_round_feedback = self._format_test_failure_feedback(test_result)
                    trace.stop_reason = "continue_test_failure"
            elif new_unique_obs and round_mutations == 0:
                prior_round_feedback = (
                    "Inspection completed. Apply targeted edit_file/write_file changes using the gathered observations."
                )
                trace.stop_reason = "continue_after_inspection"
            elif (
                has_any_workspace_edits
                and static_ok
                and plan_done_or_finished
                and host_status in {HostTestStatus.ENV_UNAVAILABLE, None}
            ):
                if has_non_test_edits or plan_targets_only_tests:
                    progress.status = ProgressStatus.BLOCKED
                    trace.stop_reason = "env_unavailable_after_valid_edits"
                elif stagnant_rounds >= 2:
                    progress.status = ProgressStatus.BLOCKED
                    trace.stop_reason = "stagnation"
                elif contract.round_id < self.config.max_rounds:
                    prior_round_feedback = (
                        f"Only test files were modified ({', '.join(changed_files[:10])}); "
                        "production source files still need to be patched to fix the issue."
                    )
                    trace.stop_reason = "continue_test_only_edits"
                else:
                    progress.status = ProgressStatus.BLOCKED
                    trace.stop_reason = "env_unavailable_after_valid_edits"
            elif has_new_diff and not plan_done_or_finished:
                prior_round_feedback = "Partial workspace edits were applied; continue with remaining changes."
                trace.stop_reason = "continue_partial_progress"
            elif read_only_count > 0 and round_mutations == 0:
                if stagnant_rounds >= 2:
                    progress.status = ProgressStatus.BLOCKED
                    trace.stop_reason = "stagnation"
                else:
                    prior_round_feedback = (
                        "No new inspection findings or file edits were produced; apply an edit or finish."
                    )
                    trace.stop_reason = "continue_stagnation_warning"
            else:
                progress.status = ProgressStatus.BLOCKED
                trace.stop_reason = "no_progress_or_blocked"

            self.store.save_progress(progress)
            # The next round deliberately reconstructs its durable input from disk.
            progress = self.store.load_progress(task_id)
            if progress.status == ProgressStatus.BLOCKED:
                break
        self.last_run_trace = RunTrace.from_rounds(
            task_id=task_id,
            rounds=progress.rounds,
            final_outcome=progress.status.value,
            elapsed_seconds=perf_counter() - run_started,
            verification_result=(progress.rounds[-1].verification_result if progress.rounds else None),
            run_id=run_id,
        )
        final_status = progress.status.value
        final_state = rounds[-1][0] if rounds else None
        if final_state is not None and final_state.status == Lifecycle.BUDGET_EXHAUSTED:
            final_status = Lifecycle.BUDGET_EXHAUSTED.value
        telemetry.emit("execution_completed", {
            "status": final_status,
            "error": final_state.transient.get("error") if final_state else None,
            "budget_exhaustion": final_state.transient.get("budget_exhaustion") if final_state else None,
        })
        telemetry.write_summary()
        return progress, rounds

    @staticmethod
    def _budget_exhaustion_payload(state: TaskState, error: BudgetExceeded) -> dict:
        payload = error.to_dict()
        payload["budget_snapshot"] = state.budget.budget_snapshot()
        state.transient["budget_exhaustion"] = payload
        state.transient["error"] = str(error)
        return payload

    def _emit_recorded_planning_failure(
        self,
        state: TaskState,
        telemetry: TelemetryCollector,
        round_id: int,
        *,
        error: Exception | None = None,
        planning_started: float | None = None,
    ) -> None:
        usages = state.transient.get("llm_usage", [])
        usage = usages[-1] if usages and usages[-1].get("purpose") == "planning" else None
        if usage is None:
            return
        measurement = (
            "provider_reported" if usage.get("usage_available") is True
            else "estimated" if usage.get("estimated_tokens") is not None
            else "unavailable"
        )
        failed = error is not None or bool(usage.get("error")) or usage.get("plan_valid") is False
        payload: dict[str, Any] = {
            "role": "planner",
            "stage": "planning",
            "model": self.planner_model,
            "thinking": self.planner_thinking,
            "context_mode": self.config.context_mode,
            "adaptive_tier": state.transient.get("adaptive_tier"),
            "adaptive_reason": state.transient.get("adaptive_reason"),
            "success": False if failed else bool(usage.get("success", False)),
            "usage": usage,
            "token_measurement_source": measurement,
            "error": type(error).__name__ if error else usage.get("error"),
        }
        if planning_started is not None:
            payload["local_duration_ms"] = round((perf_counter() - planning_started) * 1000, 3)
            payload["duration_source"] = "locally_measured"
        telemetry.emit("llm_invocation_completed", payload, round_number=round_id)

    def _save_event(self, state: TaskState, event_type: str, payload=None):
        self.store.save(state)
        self.events.append(RunEvent(state.task_id, event_type, payload or {}))
