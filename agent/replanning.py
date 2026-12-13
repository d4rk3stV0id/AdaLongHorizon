"""Deterministic M4 retry and replanning policy for one runtime round."""

from __future__ import annotations

from dataclasses import asdict
from enum import StrEnum
from hashlib import sha256
import json
import re

from .errors import ActionValidationError, BudgetExceeded, LLMConnectionError
from .manager import BoundedExecutionContract
from .models import (
    AgentConfig, ExecutionOutcome, ExecutionOutcomeKind, ExecutionRecord,
    InvalidationReason, Plan, ReplanHistoryEntry, RepositorySnapshot, StepStatus, TaskState,
)
from .verifier import AssessmentStatus, IntermediateAssessment, Verifier


class ReplanDecisionKind(StrEnum):
    CONTINUE = "continue"
    RETRY = "retry"
    REPLAN = "replan"
    BLOCK = "block"


class ReplanningController:
    """Owns policy only; it cannot update persistent requirement state."""

    def __init__(
        self,
        config: AgentConfig,
        verifier: Verifier,
        state: TaskState | None = None,
        contract: BoundedExecutionContract | None = None,
        snapshot: RepositorySnapshot | None = None,
    ):
        self.config = config
        self.verifier = verifier
        self.outcomes: list[ExecutionOutcome] = []
        self.history: list[ReplanHistoryEntry] = []
        self._replans = 0
        self._retries: dict[str, int] = {}
        self._step_retries: dict[str, int] = {}
        self._seen: set[str] = set()
        if state is not None:
            self._restore_from_state(state)
            if state.plan is not None and contract is not None and snapshot is not None:
                self.register_plan(
                    state.plan, contract, snapshot,
                    observation_keys=state.transient.get("round_observation_keys"),
                )

    def register_plan(
        self,
        plan: Plan,
        contract: BoundedExecutionContract,
        snapshot: RepositorySnapshot,
        *,
        observation_keys: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Record an active plan's fingerprint so replan #1 cannot repeat it."""
        self._seen.add(self.plan_fingerprint(plan, contract, snapshot, observation_keys=observation_keys))

    def _restore_from_state(self, state: TaskState) -> None:
        """Restore M4 replanning history and prior outcomes from durable task state."""
        raw_history = state.transient.get("replan_history", [])
        for item in raw_history:
            if isinstance(item, dict):
                entry = ReplanHistoryEntry(
                    from_plan_id=item["from_plan_id"],
                    from_version=item["from_version"],
                    outcome_signature=item.get("outcome_signature", ""),
                    result=item.get("result", ""),
                    reason=item.get("reason", ""),
                    to_plan_id=item.get("to_plan_id"),
                    to_version=item.get("to_version"),
                )
            elif isinstance(item, ReplanHistoryEntry):
                entry = item
            else:
                continue
            self.history.append(entry)
            if entry.result == "activated":
                self._replans += 1
            if entry.result == "retried":
                self._retries[entry.outcome_signature] = self._retries.get(entry.outcome_signature, 0) + 1

        raw_outcomes = state.transient.get("execution_outcomes", [])
        for item in raw_outcomes:
            if isinstance(item, dict):
                outcome = ExecutionOutcome(
                    step_id=item.get("step_id"),
                    kind=ExecutionOutcomeKind(item["kind"]) if "kind" in item else ExecutionOutcomeKind.PROGRESS,
                    reason=InvalidationReason(item["reason"]) if item.get("reason") else None,
                    signature=item.get("signature", ""),
                    retryable=item.get("retryable", False),
                    detail=item.get("detail", ""),
                )
            elif isinstance(item, ExecutionOutcome):
                outcome = item
            else:
                continue
            self.outcomes.append(outcome)

    def classify(
        self,
        record: ExecutionRecord | None,
        assessment: IntermediateAssessment | None = None,
        error: Exception | None = None,
        *,
        step_id: str | None = None,
        finish_requested: bool = False,
        has_mutations: bool = False,
        has_observations: bool = False,
    ) -> ExecutionOutcome:
        if error is not None:
            detail = f"{type(error).__name__}: {error}"
            lower = detail.lower()
            if isinstance(error, BudgetExceeded):
                reason = InvalidationReason.BUDGET_EXHAUSTED
                kind = ExecutionOutcomeKind.TERMINAL_BLOCKER
                return self._outcome(step_id, kind, reason, False, detail)
            if isinstance(error, ActionValidationError):
                return self._outcome(error.step_id or step_id, ExecutionOutcomeKind.NO_PROGRESS,
                                     InvalidationReason.REPEATED_NO_PROGRESS, True, detail)
            if "permission" in lower:
                return self._outcome(step_id, ExecutionOutcomeKind.TERMINAL_BLOCKER,
                                     InvalidationReason.PERMISSION_DENIED, False, detail)
            if isinstance(error, LLMConnectionError) or "timeout" in lower or "connection" in lower:
                reason = (
                    InvalidationReason.TRANSIENT_PROVIDER
                    if isinstance(error, LLMConnectionError) and "timed out" not in lower
                    else InvalidationReason.TRANSIENT_TIMEOUT
                )
                return self._outcome(step_id, ExecutionOutcomeKind.RECOVERABLE_FAILURE, reason, True, detail)
            return self._outcome(step_id, ExecutionOutcomeKind.OPERATION_BLOCKED,
                                 InvalidationReason.UNAVAILABLE_OPERATION, False, detail)
        if record is None:
            if finish_requested:
                if has_mutations:
                    detail = "finish requested after workspace mutations"
                elif has_observations:
                    detail = "finish requested after read-only inspection"
                else:
                    detail = "finish requested with no repository mutations"
                return self._outcome(step_id, ExecutionOutcomeKind.PROGRESS, None, False, detail)
            return self._outcome(step_id, ExecutionOutcomeKind.TERMINAL_BLOCKER, InvalidationReason.UNAVAILABLE_OPERATION, False, "no execution record")
        result = record.tool_result
        detail = result.stderr or result.stdout or "tool attempt completed"
        if result.success and assessment and assessment.status == AssessmentStatus.ACHIEVED:
            return self._outcome(record.step_id, ExecutionOutcomeKind.PROGRESS, None, False, detail)
        if result.timed_out:
            return self._outcome(record.step_id, ExecutionOutcomeKind.RECOVERABLE_FAILURE,
                                 InvalidationReason.TRANSIENT_TIMEOUT, True, detail)
        lower = detail.lower()
        if "old_text was not found" in lower:
            return self._outcome(record.step_id, ExecutionOutcomeKind.PLAN_INVALIDATED,
                                 InvalidationReason.CONTRADICTED_ASSUMPTION, True, detail)
        if "old_text was found multiple times" in lower or "old_text matched" in lower:
            return self._outcome(record.step_id, ExecutionOutcomeKind.OPERATION_BLOCKED,
                                 InvalidationReason.CONTRADICTED_ASSUMPTION, True, detail)
        if "permission" in lower:
            return self._outcome(record.step_id, ExecutionOutcomeKind.TERMINAL_BLOCKER,
                                 InvalidationReason.PERMISSION_DENIED, False, detail)
        if "no-op edit" in lower:
            return self._outcome(record.step_id, ExecutionOutcomeKind.NO_PROGRESS,
                                 InvalidationReason.REPEATED_NO_PROGRESS, True, detail)
        if "does not exist" in lower or "not found" in lower or "missing" in lower:
            return self._outcome(record.step_id, ExecutionOutcomeKind.OPERATION_BLOCKED,
                                 InvalidationReason.MISSING_RESOURCE, False, detail)
        if assessment and assessment.status == AssessmentStatus.NOT_ACHIEVED:
            return self._outcome(record.step_id, ExecutionOutcomeKind.NO_PROGRESS,
                                 InvalidationReason.REPEATED_NO_PROGRESS, False, detail)
        return self._outcome(record.step_id, ExecutionOutcomeKind.OPERATION_BLOCKED,
                             InvalidationReason.UNAVAILABLE_OPERATION, False, detail)

    def decide(self, outcome: ExecutionOutcome, assessment: IntermediateAssessment | None) -> ReplanDecisionKind:
        self.outcomes.append(outcome)
        if outcome.kind == ExecutionOutcomeKind.PROGRESS:
            return ReplanDecisionKind.CONTINUE
        if outcome.kind == ExecutionOutcomeKind.TERMINAL_BLOCKER:
            return ReplanDecisionKind.BLOCK
        step_key = outcome.step_id or "-"
        # Bounded in-stage retry for fixable/transient failures when postcondition is not achieved.
        if outcome.retryable and (assessment is None or assessment.status != AssessmentStatus.ACHIEVED):
            used = self._retries.get(outcome.signature, 0)
            step_used = self._step_retries.get(step_key, 0)
            if used < self.config.max_safe_retries and step_used < max(self.config.max_safe_retries * 2, 0):
                self._retries[outcome.signature] = used + 1
                self._step_retries[step_key] = step_used + 1
                return ReplanDecisionKind.RETRY
        equivalents = sum(item.signature == outcome.signature for item in self.outcomes)
        if outcome.kind == ExecutionOutcomeKind.NO_PROGRESS and equivalents < self.config.no_progress_threshold:
            used = self._retries.get(outcome.signature, 0)
            if used < self.config.max_safe_retries:
                self._retries[outcome.signature] = used + 1
                self._step_retries[step_key] = self._step_retries.get(step_key, 0) + 1
                return ReplanDecisionKind.RETRY
            return ReplanDecisionKind.REPLAN if self._replans < self.config.max_replans else ReplanDecisionKind.BLOCK
        return ReplanDecisionKind.REPLAN if self._replans < self.config.max_replans else ReplanDecisionKind.BLOCK

    def context(self, state: TaskState, contract: BoundedExecutionContract, snapshot: RepositorySnapshot) -> dict:
        remaining = [asdict(step) for step in (state.plan.steps if state.plan else [])
                     if step.status not in {StepStatus.COMPLETED, StepStatus.SKIPPED}]
        return {
            "contract": contract.planner_context(),
            "selected_requirement_ids": list(contract.requirement_ids),
            "objective": contract.immediate_objective,
            "remaining_subgoals": remaining[:20],
            "recent_outcomes": [asdict(item) for item in self.outcomes[-8:]],
            "environment": self.environment_fingerprint(
                snapshot, state.plan, observation_keys=state.transient.get("round_observation_keys"),
            ),
            "remaining_budget": {"llm": state.budget.max_llm_calls - state.budget.llm_calls,
                                 "tool": state.budget.max_tool_actions - state.budget.tool_actions},
        }

    def validate_candidate(
        self,
        candidate: Plan,
        state: TaskState,
        contract: BoundedExecutionContract,
        snapshot: RepositorySnapshot,
        *,
        outcome: ExecutionOutcome | None = None,
    ) -> list[str]:
        errors = candidate.validate(existing_files=set(snapshot.files))
        if candidate.issue_id != contract.issue_id:
            errors.append("candidate plan has a different issue")
        if candidate.requirement_ids and candidate.requirement_ids != contract.requirement_ids:
            errors.append("candidate plan targets requirements outside the current contract")
        if not candidate.steps:
            errors.append("candidate has no remaining subgoals")
        completed = {step.step_id for step in (state.plan.steps if state.plan else []) if step.status == StepStatus.COMPLETED}
        if completed & {step.step_id for step in candidate.steps}:
            errors.append("candidate unnecessarily reintroduces completed subgoals")
        if state.budget.llm_calls + len(candidate.steps) > state.budget.max_llm_calls:
            errors.append("candidate exceeds remaining LLM budget")
        effective_outcome = outcome if outcome is not None else (self.outcomes[-1] if self.outcomes else None)
        transient_provider_failure = (
            effective_outcome is not None
            and effective_outcome.kind == ExecutionOutcomeKind.RECOVERABLE_FAILURE
            and effective_outcome.reason in {InvalidationReason.TRANSIENT_TIMEOUT, InvalidationReason.TRANSIENT_PROVIDER}
        )
        fingerprint = self.plan_fingerprint(
            candidate, contract, snapshot,
            observation_keys=state.transient.get("round_observation_keys"),
        )
        if fingerprint in self._seen and not transient_provider_failure:
            errors.append("candidate repeats an equivalent strategy in an unchanged environment")
        return errors

    def activate(self, old: Plan, candidate: Plan, contract: BoundedExecutionContract,
                 snapshot: RepositorySnapshot, outcome: ExecutionOutcome, *,
                 observation_keys: list[str] | tuple[str, ...] | None = None) -> None:
        candidate.parent_plan_id = old.plan_id
        candidate.version = old.version + 1
        candidate.requirement_ids = list(contract.requirement_ids)
        candidate.revision_reason = outcome.reason.value if outcome.reason else outcome.kind.value
        self._seen.add(self.plan_fingerprint(candidate, contract, snapshot, observation_keys=observation_keys))
        self._replans += 1
        self.history.append(ReplanHistoryEntry(old.plan_id, old.version, outcome.signature, "activated",
                                               candidate.revision_reason, candidate.plan_id, candidate.version))

    def reject(self, old: Plan, outcome: ExecutionOutcome, reason: str) -> None:
        self.history.append(ReplanHistoryEntry(old.plan_id, old.version, outcome.signature, "rejected", reason))

    @staticmethod
    def environment_fingerprint(
        snapshot: RepositorySnapshot,
        plan: Plan | None,
        *,
        observation_keys: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        paths = sorted({path for step in (plan.steps if plan else []) for path in step.expected_files})[:20]
        relevant = {path: snapshot.target_file_contents.get(path, "<not-captured>") for path in paths}
        payload: dict[str, Any] = {
            "files": paths,
            "contents": relevant,
            "test": snapshot.test_command,
            "git_status": snapshot.git_status,
        }
        if observation_keys:
            payload["observations"] = sorted(str(key) for key in set(observation_keys))
        value = json.dumps(payload, sort_keys=True)
        return sha256(value.encode()).hexdigest()

    @classmethod
    def plan_fingerprint(
        cls,
        plan: Plan,
        contract: BoundedExecutionContract,
        snapshot: RepositorySnapshot,
        *,
        observation_keys: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        steps = sorted((step.objective.strip().lower(), tuple(sorted(step.dependencies)),
                        step.action_type, tuple(sorted(step.expected_files)), tuple(sorted(step.completion_conditions)))
                       for step in plan.steps)
        value = json.dumps({
            "requirements": contract.requirement_ids,
            "criteria": contract.acceptance_criteria,
            "steps": steps,
            "environment": cls.environment_fingerprint(snapshot, plan, observation_keys=observation_keys),
        }, sort_keys=True)
        return sha256(value.encode()).hexdigest()

    @staticmethod
    def _normalize_signature_detail(detail: str) -> str:
        """Strip variable line/candidate hints and normalize redundant AVE retries."""
        lower = detail.lower()
        if (
            "no-op edit: new_text is identical to old_text" in lower
            or ("edit_file edit" in lower and "requires a non-empty 'old_text'" in lower)
        ):
            return "edit_file invalid empty/no-op edit"
        if "old_text was not found" in lower or "old_text was found multiple times" in lower:
            normalized = re.sub(
                r"\s*\((?:nearest candidate|first mismatch) at line \d+:.*\)$",
                "",
                detail,
                flags=re.IGNORECASE,
            )
            normalized = re.sub(r"\s*\(\d+\s+(?:trailing-whitespace\s+)?matches\)", "", normalized, flags=re.IGNORECASE)
            normalized = re.sub(r"\s*at lines\s+[0-9,\s]+", "", normalized, flags=re.IGNORECASE)
            normalized = re.sub(r"\s+", " ", normalized).strip()
            return normalized
        return detail

    @classmethod
    def _outcome(cls, step_id: str | None, kind: ExecutionOutcomeKind, reason: InvalidationReason | None,
                 retryable: bool, detail: str) -> ExecutionOutcome:
        sig_detail = cls._normalize_signature_detail(detail)
        signature = f"{step_id or '-'}:{kind.value}:{reason.value if reason else '-'}:{sig_detail[:160].lower()}"
        return ExecutionOutcome(step_id, kind, reason, signature, retryable, detail)
