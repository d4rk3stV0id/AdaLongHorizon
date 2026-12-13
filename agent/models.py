"""Typed records shared by the agent's replaceable components."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Literal
from uuid import uuid4

from .artifacts import default_state_dir


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

class Lifecycle(StrEnum):
    CREATED = "CREATED"
    INSPECTING = "INSPECTING"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    RECOVERING = "RECOVERING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


ALLOWED_TRANSITIONS: dict[Lifecycle, set[Lifecycle]] = {
    Lifecycle.CREATED: {Lifecycle.INSPECTING, Lifecycle.FAILED},
    Lifecycle.INSPECTING: {Lifecycle.PLANNING, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED},
    Lifecycle.PLANNING: {Lifecycle.EXECUTING, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED},
    Lifecycle.EXECUTING: {Lifecycle.VERIFYING, Lifecycle.RECOVERING, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED},
    Lifecycle.VERIFYING: {Lifecycle.COMPLETED, Lifecycle.RECOVERING, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED},
    Lifecycle.RECOVERING: {Lifecycle.PLANNING, Lifecycle.EXECUTING, Lifecycle.BLOCKED, Lifecycle.FAILED, Lifecycle.BUDGET_EXHAUSTED},
    Lifecycle.COMPLETED: set(),
    Lifecycle.BLOCKED: set(),
    Lifecycle.FAILED: set(),
    Lifecycle.BUDGET_EXHAUSTED: set(),
}

# ---------------------------------------------------------------------------
# Step status
# ---------------------------------------------------------------------------

class StepStatus(StrEnum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class ExecutionOutcomeKind(StrEnum):
    """Classification of one bounded execution attempt, never completion evidence."""

    PROGRESS = "progress"
    RECOVERABLE_FAILURE = "recoverable_failure"
    PLAN_INVALIDATED = "plan_invalidated"
    NO_PROGRESS = "no_progress"
    OPERATION_BLOCKED = "operation_blocked"
    TERMINAL_BLOCKER = "terminal_blocker"


class InvalidationReason(StrEnum):
    TRANSIENT_TIMEOUT = "transient_timeout"
    TRANSIENT_PROVIDER = "transient_provider"
    MISSING_RESOURCE = "missing_resource"
    UNAVAILABLE_OPERATION = "unavailable_operation"
    CONTRADICTED_ASSUMPTION = "contradicted_assumption"
    REPEATED_NO_PROGRESS = "repeated_no_progress"
    PERMISSION_DENIED = "permission_denied"
    BUDGET_EXHAUSTED = "budget_exhausted"
    UNSAFE_RETRY = "unsafe_retry"


# PlanStep describes file mutations and read-only inspections; "finish" remains an executor control action.
MUTATION_ACTION_TYPES = frozenset({"write_file", "edit_file"})
READ_ONLY_ACTION_TYPES = frozenset({"read_file", "search_code"})
PLAN_ACTION_TYPES = MUTATION_ACTION_TYPES | READ_ONLY_ACTION_TYPES


# ---------------------------------------------------------------------------
# Issue
# ---------------------------------------------------------------------------

@dataclass
class IssueSpec:
    title: str
    description: str
    acceptance_criteria: list[str] = field(default_factory=list)
    issue_id: str = field(default_factory=lambda: str(uuid4()))


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

@dataclass
class PlanStep:
    """A single step in an execution plan.

    Field names match the SDD §5.3 suggested PlanStep schema:
    step_id, objective, dependencies, expected_files, action_type,
    acceptance_checks, risk_level, estimated_cost, status, attempts,
    evidence_refs.

    The legacy field ``description`` is kept as an alias write-path
    but ``objective`` is the canonical field.
    """
    step_id: str
    objective: str
    dependencies: list[str] = field(default_factory=list)
    expected_files: list[str] = field(default_factory=list)
    action_type: str = "write_file"
    acceptance_checks: list[str] = field(default_factory=list)
    risk_level: str = "low"
    estimated_cost: int = 1
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    evidence_refs: list[str] = field(default_factory=list)
    requirement_ids: list[str] = field(default_factory=list)
    completion_conditions: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)

    # Convenience backward-compat alias
    @property
    def description(self) -> str:
        return self.objective


@dataclass
class Plan:
    issue_id: str
    steps: list[PlanStep]
    created_at: str = field(default_factory=utc_now)
    plan_id: str = field(default_factory=lambda: str(uuid4()))
    version: int = 1
    objective: str = ""
    requirement_ids: list[str] = field(default_factory=list)
    revision_reason: str | None = None
    parent_plan_id: str | None = None

    def validate(self, *, existing_files: set[str] | frozenset[str] | None = None) -> list[str]:
        """Return a list of validation errors (empty = valid)."""
        errors: list[str] = []
        existing_norm = (
            {
                item.replace("\\", "/").strip().lstrip("./")
                for item in existing_files
                if isinstance(item, str) and item.strip()
            }
            if existing_files is not None
            else None
        )
        if not isinstance(self.issue_id, str) or not self.issue_id:
            errors.append("plan has an invalid issue_id")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            errors.append("plan has an invalid version")
        if not isinstance(self.steps, list):
            return errors + ["plan steps must be a list"]
        if not self.steps:
            errors.append("plan has no steps")
        if any(not isinstance(step, PlanStep) for step in self.steps):
            return errors + ["plan contains an invalid step"]
        if any(not isinstance(step.step_id, str) for step in self.steps):
            return errors + ["plan contains a step with an invalid step_id"]
        ids = {s.step_id for s in self.steps}
        if len(ids) != len(self.steps):
            errors.append("duplicate step_id values")
        for step in self.steps:
            if (not isinstance(step.step_id, str) or not step.step_id.strip()
                    or not isinstance(step.objective, str) or not step.objective.strip()):
                errors.append(f"step missing step_id or objective")
            valid_dependencies = isinstance(step.dependencies, list) and all(
                isinstance(dep, str) for dep in step.dependencies
            )
            if not valid_dependencies:
                errors.append(f"step '{step.step_id}' has invalid dependencies")
            elif len(step.dependencies) != len(set(step.dependencies)):
                errors.append(f"step '{step.step_id}' has duplicate dependencies")
            if valid_dependencies:
                for dep in step.dependencies:
                    if dep not in ids:
                        errors.append(f"step '{step.step_id}' depends on unknown step '{dep}'")
            if not isinstance(step.action_type, str) or step.action_type not in PLAN_ACTION_TYPES:
                errors.append(f"step '{step.step_id}' has unsupported action_type '{step.action_type}'")
            if not isinstance(step.risk_level, str) or step.risk_level not in {"low", "medium", "high"}:
                errors.append(f"step '{step.step_id}' has invalid risk_level '{step.risk_level}'")
            if isinstance(step.estimated_cost, bool) or not isinstance(step.estimated_cost, int) or step.estimated_cost < 0:
                errors.append(f"step '{step.step_id}' has invalid estimated_cost")
            if (not isinstance(step.acceptance_checks, list)
                    or not all(isinstance(check, str) for check in step.acceptance_checks)):
                errors.append(f"step '{step.step_id}' has invalid acceptance_checks")
            paths = step.expected_files if isinstance(step.expected_files, list) else []
            if not isinstance(step.expected_files, list):
                errors.append(f"step '{step.step_id}' has invalid expected_files")
            elif step.action_type in MUTATION_ACTION_TYPES and not step.expected_files:
                errors.append(
                    f"step '{step.step_id}' uses action_type '{step.action_type}' with empty expected_files; "
                    "list exact target file paths or omit verification-only steps because tests run automatically after execution"
                )
            for path in paths:
                if not isinstance(path, str) or not path.strip():
                    errors.append(f"step '{step.step_id}' has an invalid expected file path")
                    continue
                posix_path = PurePosixPath(path.replace("\\", "/"))
                windows_path = PureWindowsPath(path)
                if (posix_path.is_absolute() or windows_path.is_absolute()
                        or ".." in posix_path.parts or ".." in windows_path.parts):
                    errors.append(f"step '{step.step_id}' has an unsafe expected file path '{path}'")
                    continue
                if existing_norm is not None and step.action_type == "write_file":
                    norm_target = path.replace("\\", "/").strip().lstrip("./")
                    if norm_target in existing_norm:
                        errors.append(
                            f"step '{step.step_id}' uses action_type 'write_file' on existing file '{path}'; "
                            "use 'edit_file' for existing repository files and reserve 'write_file' strictly for brand-new files"
                        )

        graph = {step.step_id: step.dependencies for step in self.steps}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(step_id: str) -> None:
            if step_id in visiting:
                errors.append(f"dependency cycle includes step '{step_id}'")
                return
            if step_id in visited:
                return
            visiting.add(step_id)
            for dependency in graph.get(step_id, []):
                if dependency in graph:
                    visit(dependency)
            visiting.remove(step_id)
            visited.add(step_id)

        for step_id in graph:
            visit(step_id)
        return errors


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------

@dataclass
class BudgetLedger:
    max_llm_calls: int = 12
    max_tool_actions: int = 24
    max_retries: int = 3
    max_consecutive_identical_failures: int = 2
    command_timeout_seconds: float = 30.0
    max_task_duration_seconds: float = 900.0
    max_token_estimate: int = 20000
    max_cost_estimate: float | None = None
    llm_calls: int = 0
    tool_actions: int = 0
    retries: int = 0
    estimated_tokens: int = 0
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    actual_tokens: int = 0
    estimated_cost: float = 0.0
    consecutive_failures: int = 0
    last_failure_signature: str | None = None
    started_at: str = field(default_factory=utc_now)

    def check(self, kind: str, amount: int = 1) -> None:
        from .errors import BudgetExceeded

        limits = {
            "llm": (self.llm_calls, self.max_llm_calls),
            "tool": (self.tool_actions, self.max_tool_actions),
            "retry": (self.retries, self.max_retries),
            "tokens": (self.estimated_tokens + self.actual_tokens, self.max_token_estimate),
        }
        if kind not in limits:
            raise ValueError(f"unknown budget kind: {kind}")
        used, limit = limits[kind]
        if used + amount > limit:
            remaining = max(0, limit - used)
            raise BudgetExceeded(
                f"{kind} budget exhausted (used={used}, requested={amount}, "
                f"limit={limit}, remaining={remaining})",
                dimension=kind, used=used, requested=amount, limit=limit, remaining=remaining,
            )
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(self.started_at)).total_seconds()
        if elapsed > self.max_task_duration_seconds:
            remaining = max(0.0, self.max_task_duration_seconds - elapsed)
            raise BudgetExceeded(
                f"task duration budget exhausted (used={elapsed:.3f}, requested=0, "
                f"limit={self.max_task_duration_seconds}, remaining={remaining:.3f})",
                dimension="task_duration_seconds", used=elapsed, requested=0,
                limit=self.max_task_duration_seconds, remaining=remaining,
            )

    def record(self, kind: str, amount: int = 1) -> None:
        self.check(kind, amount)
        attr = {"llm": "llm_calls", "tool": "tool_actions", "retry": "retries", "tokens": "estimated_tokens"}[kind]
        setattr(self, attr, getattr(self, attr) + amount)

    def record_actual_usage(self, input_tokens: int, output_tokens: int,
                            replace_estimated: int = 0) -> None:
        """Replace a pre-call token estimate with actual provider usage.

        The counts are retained even if the completed call takes the run over
        its token budget; the budget error is raised after recording reality.
        """
        values = (input_tokens, output_tokens, replace_estimated)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            raise ValueError("token usage values must be non-negative integers")
        if replace_estimated > self.estimated_tokens:
            raise ValueError("cannot replace more estimated tokens than have been recorded")
        self.estimated_tokens -= replace_estimated
        self.actual_input_tokens += input_tokens
        self.actual_output_tokens += output_tokens
        self.actual_tokens += input_tokens + output_tokens
        self.check("tokens", 0)

    def record_estimated_tokens(self, amount: int) -> None:
        """Record a post-call estimate even when it reveals a budget overrun."""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ValueError("estimated token amount must be a non-negative integer")
        self.estimated_tokens += amount
        self.check("tokens", 0)

    def record_cost(self, amount: float) -> None:
        if amount < 0:
            raise ValueError("cost cannot be negative")
        if self.max_cost_estimate is not None and self.estimated_cost + amount > self.max_cost_estimate:
            from .errors import BudgetExceeded
            remaining = max(0.0, self.max_cost_estimate - self.estimated_cost)
            raise BudgetExceeded(
                f"estimated cost budget exhausted (used={self.estimated_cost}, requested={amount}, "
                f"limit={self.max_cost_estimate}, remaining={remaining})",
                dimension="estimated_cost", used=self.estimated_cost, requested=amount,
                limit=self.max_cost_estimate, remaining=remaining,
            )
        self.estimated_cost += amount

    def record_failure(self, signature: str) -> None:
        self.consecutive_failures = self.consecutive_failures + 1 if signature == self.last_failure_signature else 1
        self.last_failure_signature = signature
        if self.consecutive_failures > self.max_consecutive_identical_failures:
            from .errors import BudgetExceeded
            used = self.consecutive_failures - 1
            remaining = max(0, self.max_consecutive_identical_failures - used)
            raise BudgetExceeded(
                "consecutive identical failure budget exhausted "
                f"(used={used}, requested=1, limit={self.max_consecutive_identical_failures}, "
                f"remaining={remaining})",
                dimension="consecutive_failures", used=used, requested=1,
                limit=self.max_consecutive_identical_failures, remaining=remaining,
            )

    def budget_snapshot(self) -> dict[str, dict[str, int | float | None]]:
        """Return current consumption and remaining allowance for diagnostics."""
        elapsed = max(
            0.0,
            (datetime.now(timezone.utc) - datetime.fromisoformat(self.started_at)).total_seconds(),
        )
        return {
            "llm_calls": {"used": self.llm_calls, "limit": self.max_llm_calls,
                          "remaining": max(0, self.max_llm_calls - self.llm_calls)},
            "tool_actions": {"used": self.tool_actions, "limit": self.max_tool_actions,
                             "remaining": max(0, self.max_tool_actions - self.tool_actions)},
            "retries": {"used": self.retries, "limit": self.max_retries,
                        "remaining": max(0, self.max_retries - self.retries)},
            "tokens": {"used": self.actual_tokens + self.estimated_tokens,
                       "limit": self.max_token_estimate,
                       "remaining": max(0, self.max_token_estimate - self.actual_tokens - self.estimated_tokens)},
            "task_duration_seconds": {"used": round(elapsed, 3),
                                       "limit": self.max_task_duration_seconds,
                                       "remaining": round(max(0.0, self.max_task_duration_seconds - elapsed), 3)},
            "estimated_cost": {"used": self.estimated_cost, "limit": self.max_cost_estimate,
                               "remaining": (max(0.0, self.max_cost_estimate - self.estimated_cost)
                                             if self.max_cost_estimate is not None else None)},
            "consecutive_failures": {"used": self.consecutive_failures,
                                     "limit": self.max_consecutive_identical_failures,
                                     "remaining": max(0, self.max_consecutive_identical_failures - self.consecutive_failures)},
        }

    def clear_failures(self) -> None:
        self.consecutive_failures = 0
        self.last_failure_signature = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BudgetLedger":
        return cls(**value)


# ---------------------------------------------------------------------------
# Task state
# ---------------------------------------------------------------------------

@dataclass
class TaskState:
    issue: IssueSpec
    status: Lifecycle = Lifecycle.CREATED
    plan: Plan | None = None
    completed_steps: list[str] = field(default_factory=list)
    transient: dict[str, Any] = field(default_factory=dict)
    budget: BudgetLedger = field(default_factory=BudgetLedger)
    task_id: str = field(default_factory=lambda: str(uuid4()))
    updated_at: str = field(default_factory=utc_now)

    def transition(self, target: Lifecycle) -> None:
        if target not in ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"invalid lifecycle transition: {self.status} -> {target}")
        self.status = target
        self.updated_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["status"] = self.status.value
        value["issue"]["issue_id"] = self.issue.issue_id
        if self.plan:
            plan_dict = asdict(self.plan)
            for i, step in enumerate(self.plan.steps):
                plan_dict["steps"][i]["status"] = step.status.value
            value["plan"] = plan_dict
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TaskState":
        data = dict(value)
        data["issue"] = IssueSpec(**data["issue"])
        data["status"] = Lifecycle(data["status"])
        data["budget"] = BudgetLedger.from_dict(data["budget"])
        if data.get("plan"):
            plan = dict(data["plan"])
            steps = []
            for step_data in plan["steps"]:
                step_data = dict(step_data)
                step_data["status"] = StepStatus(step_data.get("status", "PENDING"))
                steps.append(PlanStep(**step_data))
            plan["steps"] = steps
            data["plan"] = Plan(**plan)
        return cls(**data)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@dataclass
class RunEvent:
    """Versioned, normalized observational event.

    The defaulted identity fields retain compatibility with pre-M6 JSONL
    records, while new records are always produced by TelemetryCollector.
    """
    task_id: str
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now)
    schema_version: int = 1
    event_id: str | None = None
    execution_id: str | None = None
    segment_id: str | None = None
    sequence_number: int | None = None
    elapsed_ms: float | None = None
    round_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["timestamp_utc"] = value["timestamp"]
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunEvent":
        data = dict(value)
        if "timestamp_utc" in data:
            data["timestamp"] = data.pop("timestamp_utc")
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: item for key, item in data.items() if key in allowed})


# ---------------------------------------------------------------------------
# Tool results and observations
# ---------------------------------------------------------------------------

@dataclass
class ToolResult:
    operation: str
    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    changed_files: list[str] = field(default_factory=list)
    timed_out: bool = False


@dataclass
class ExecutionRecord:
    """Validated mutation input and the executor's immediate tool observation."""
    step_id: str
    expected_files: list[str]
    action: dict[str, Any]
    before_content: str | None
    tool_result: ToolResult
    active: bool = True


@dataclass(frozen=True)
class JournalIntent:
    """Durable declaration written before a repository mutation."""
    sequence: int
    action_id: str
    task_id: str
    repository_id: str
    plan_id: str
    plan_version: int
    step_id: str
    action: dict[str, Any]
    expected_files: list[str]
    before_content: str | None
    timestamp: str = field(default_factory=utc_now)
    kind: str = "intent"


@dataclass(frozen=True)
class JournalOutcome:
    sequence: int
    action_id: str
    task_id: str
    repository_id: str
    status: str
    tool_result: dict[str, Any] | None
    timestamp: str = field(default_factory=utc_now)
    kind: str = "outcome"
    plan_id: str | None = None
    plan_version: int | None = None
    step_id: str | None = None


@dataclass
class RecoveryCheckpoint:
    """Versioned runtime knowledge snapshot; never independent completion evidence."""
    schema_version: int
    task_id: str
    repository_id: str
    journal_position: int
    runtime_state: dict[str, Any]
    repository_observation: dict[str, Any]
    replanning_state: dict[str, Any] = field(default_factory=dict)
    persistent_task_id: str | None = None
    telemetry_execution_id: str | None = None
    created_at: str = field(default_factory=utc_now)


@dataclass(frozen=True)
class ExecutionOutcome:
    step_id: str | None
    kind: ExecutionOutcomeKind
    reason: InvalidationReason | None
    signature: str
    retryable: bool
    detail: str


@dataclass(frozen=True)
class ReplanHistoryEntry:
    from_plan_id: str
    from_version: int
    outcome_signature: str
    result: str
    reason: str
    to_plan_id: str | None = None
    to_version: int | None = None


@dataclass
class ObservationBundle:
    task_id: str
    results: list[ToolResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    execution_records: list[ExecutionRecord] = field(default_factory=list)
    audit_result: Any | None = None


# ---------------------------------------------------------------------------
# Repository snapshot
# ---------------------------------------------------------------------------

@dataclass
class RepositorySnapshot:
    root: str
    files: list[str]
    instructions: dict[str, str]
    git_status: str
    baseline_commit: str | None
    baseline_status: str
    test_command: list[str] | None
    target_file_contents: dict[str, str] = field(default_factory=dict)
    target_file_notes: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    workspace: str
    state_dir: str = field(default_factory=default_state_dir)
    max_file_bytes: int = 500_000
    max_snapshot_files: int = 2500
    command_timeout_seconds: float = 30.0
    provider: str = "deterministic"
    ollama_host: str = "http://localhost:11434"
    ollama_num_gpu: int = 999
    llm_model: str = "qwen3:8b"
    ollama_think: bool = False
    gemini_thinking_level: str = "medium"
    gemini_timeout_seconds: float = 120.0
    max_rounds: int = 12
    max_replans: int = 2
    max_safe_retries: int = 1
    no_progress_threshold: int = 2
    max_token_estimate: int = 20_000
    context_mode: Literal["baseline", "compact", "adaptive"] = "baseline"
    planner_llm_model: str | None = None
    executor_llm_model: str | None = None
    planner_thinking: str | None = None
    executor_thinking: str | None = None
    temperature: float | None = None
    planner_temperature: float | None = None
    executor_temperature: float | None = None
    ollama_num_ctx: int | None = None

    def __post_init__(self) -> None:
        if self.context_mode not in {"baseline", "compact", "adaptive"}:
            raise ValueError("context_mode must be 'baseline', 'compact', or 'adaptive'")
