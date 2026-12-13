"""Deterministic, read-only checks of executor results against repository state."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from enum import StrEnum
import re
from typing import Any

from .executor import Action
from .errors import RepositoryError
from .models import (
    ExecutionRecord, MUTATION_ACTION_TYPES, PLAN_ACTION_TYPES,
    READ_ONLY_ACTION_TYPES, ToolResult,
)
from .tools.repository import RepositoryAdapter, apply_text_edits


class VerificationStatus(StrEnum):
    VERIFIED = "verified"
    REJECTED = "rejected"


class HostTestStatus(StrEnum):
    PASSED = "passed"
    TEST_FAILED = "test_failed"
    ENV_UNAVAILABLE = "env_unavailable"


class AssessmentStatus(StrEnum):
    ACHIEVED = "achieved"
    NOT_ACHIEVED = "not_achieved"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True)
class StaticSyntaxCheckResult:
    passed: bool
    checked_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class VerificationCheck:
    name: str
    passed: bool
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    status: VerificationStatus
    checks: list[VerificationCheck] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    host_test_status: HostTestStatus | None = None
    static_check_passed: bool | None = None
    syntax_errors: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.status == VerificationStatus.VERIFIED

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "verified": self.verified,
            "host_test_status": self.host_test_status.value if self.host_test_status is not None else None,
            "static_check_passed": self.static_check_passed,
            "syntax_errors": list(self.syntax_errors),
            "checks": [asdict(check) for check in self.checks],
            "failures": list(self.failures),
            "evidence": list(self.evidence),
        }


@dataclass
class IntermediateAssessment:
    """Read-only per-action observation; deliberately not durable verification."""

    status: AssessmentStatus
    checks: list[VerificationCheck] = field(default_factory=list)
    detail: str = ""


class Verifier:
    """Compare the observed repository with validated actions and test results."""

    _ENV_UNAVAILABLE_MARKERS = (
        "modulenotfounderror",
        "no module named",
        "dll load failed",
        "cannot open shared object file",
        "filenotfounderror",
        "winerror 2",
        "is not recognized as an internal or external command",
        "command not found",
        "collected 0 items",
        "no tests ran",
    )

    @staticmethod
    def check_python_syntax(
        repository: RepositoryAdapter,
        paths: list[str] | None = None,
    ) -> StaticSyntaxCheckResult:
        """Parse modified Python files with ``ast.parse`` and report exact SyntaxErrors."""
        candidates = list(paths) if paths is not None else repository.changed_files()
        checked: list[str] = []
        errors: list[str] = []
        for raw_path in sorted(dict.fromkeys(candidates)):
            rel = str(raw_path).replace("\\", "/")
            if not rel.endswith(".py"):
                continue
            try:
                resolved = repository._path(rel)
            except RepositoryError:
                continue
            if not resolved.is_file():
                continue
            checked.append(rel)
            try:
                source = repository.read_file(rel)
                ast.parse(source, filename=rel)
            except SyntaxError as exc:
                errors.append(f"{rel}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
            except (RepositoryError, UnicodeError, OSError) as exc:
                errors.append(f"{rel}:1: ReadError: {exc}")
        return StaticSyntaxCheckResult(passed=not errors, checked_files=checked, errors=errors)

    @classmethod
    def classify_host_test_result(cls, test_result: ToolResult | None) -> HostTestStatus:
        """Distinguish passing tests, real test failures, and unavailable host environments."""
        if not isinstance(test_result, ToolResult) or test_result.operation != "run_command":
            return HostTestStatus.ENV_UNAVAILABLE
        if test_result.success and test_result.exit_code == 0:
            return HostTestStatus.PASSED
        combined = f"{test_result.stdout}\n{test_result.stderr}".lower()
        has_real_test_failure = bool(
            re.search(r"\b\d+\s+failed\b", combined) or "=== failures ===" in combined
        )
        if test_result.exit_code in {3, 4, 5} and not has_real_test_failure:
            return HostTestStatus.ENV_UNAVAILABLE
        if test_result.timed_out and not has_real_test_failure:
            return HostTestStatus.ENV_UNAVAILABLE
        if not has_real_test_failure and (
            any(marker in combined for marker in cls._ENV_UNAVAILABLE_MARKERS)
            or "importerror" in combined
            or "error collecting" in combined
        ):
            return HostTestStatus.ENV_UNAVAILABLE
        has_test_session_evidence = bool(
            has_real_test_failure
            or "test session starts" in combined
            or re.search(r"\bcollected\s+[1-9]\d*\s+item", combined)
            or re.search(r"\b\d+\s+passed\b", combined)
            or re.search(r"\b\d+\s+error(?:s)?\b", combined)
            or "=== errors ===" in combined
            or "failed (" in combined
            or re.search(r"\bran\s+\d+\s+test", combined)
        )
        if not has_test_session_evidence:
            return HostTestStatus.ENV_UNAVAILABLE
        return HostTestStatus.TEST_FAILED

    def verify(
        self,
        repository: RepositoryAdapter,
        execution_records: list[ExecutionRecord],
        test_result: ToolResult | None,
        has_prior_verified_mutation: bool = False,
    ) -> VerificationResult:
        checks: list[VerificationCheck] = []
        failures: list[str] = []
        evidence: list[dict[str, Any]] = []

        def record_check(name: str, passed: bool, detail: str, **facts: Any) -> None:
            check = VerificationCheck(name, passed, detail, facts)
            checks.append(check)
            evidence.append({"check": name, **facts})
            if not passed:
                failures.append(f"{name}: {detail}")

        current_round_count = sum(
            isinstance(record, ExecutionRecord)
            and record.active
            and isinstance(record.action, dict)
            and record.action.get("type") in MUTATION_ACTION_TYPES
            for record in execution_records
        ) if isinstance(execution_records, list) else 0
        tests_passed = (
            isinstance(test_result, ToolResult)
            and test_result.operation == "run_command"
            and test_result.success
            and test_result.exit_code == 0
        )
        prior_provenance_applies = (
            isinstance(execution_records, list)
            and current_round_count == 0
            and has_prior_verified_mutation is True
            and tests_passed
        )
        valid_records = isinstance(execution_records, list) and current_round_count > 0
        record_check(
            "execution_records_present", valid_records or prior_provenance_applies,
            "at least one executed file mutation or eligible prior verified mutation is required"
            if not (valid_records or prior_provenance_applies) else (
                "execution records were provided" if valid_records
                else "prior verified mutation provenance and current passing tests were provided"
            ),
            count=current_round_count,
            current_round_count=current_round_count,
            prior_verified_mutation=bool(has_prior_verified_mutation),
            prior_provenance_applies=prior_provenance_applies,
        )

        mutated_py_paths: set[str] = set()
        if isinstance(execution_records, list):
            for index, record in enumerate(execution_records):
                if not isinstance(record, ExecutionRecord):
                    record_check(
                        f"execution_record_{index}_valid", False,
                        "execution record is malformed", record_type=type(record).__name__,
                    )
                    continue
                if not record.active:
                    continue

                try:
                    action = Action.validate(record.action)
                except (AttributeError, TypeError, ValueError) as exc:
                    record_check(
                        f"execution_record_{index}_action_valid", False,
                        f"action is malformed or unsupported: {exc}", step_id=record.step_id,
                    )
                    continue

                supported = action.type in PLAN_ACTION_TYPES
                record_check(
                    f"execution_record_{index}_action_supported", supported,
                    "action is not a supported plan operation" if not supported else "action is supported",
                    action_type=action.type,
                    step_id=record.step_id,
                )
                if not supported:
                    continue

                result = record.tool_result
                result_valid = isinstance(result, ToolResult)
                result_matches = result_valid and result.operation == action.type
                record_check(
                    f"execution_record_{index}_tool_result_matches", result_matches,
                    "tool result is missing or reports a different operation" if not result_matches else "tool result matches the action",
                    operation=result.operation if result_valid else None,
                    action_type=action.type,
                )
                execution_succeeded = result_valid and result.success
                record_check(
                    f"execution_record_{index}_execution_succeeded", execution_succeeded,
                    "executor reported that the repository operation failed" if not execution_succeeded else "executor reported operation success",
                    success=result.success if result_valid else None,
                    stderr=result.stderr[-500:] if result_valid else None,
                )

                if action.type in READ_ONLY_ACTION_TYPES:
                    record_check(
                        f"execution_record_{index}_read_only_inspection",
                        result_matches and execution_succeeded,
                        "read-only inspection completed" if (result_matches and execution_succeeded)
                        else "read-only inspection failed",
                        action_type=action.type,
                        target=action.path or action.query,
                    )
                    continue

                if action.path and action.path.replace("\\", "/").endswith(".py"):
                    mutated_py_paths.add(action.path.replace("\\", "/"))

                expected_files_valid = (
                    isinstance(record.expected_files, list)
                    and all(isinstance(path, str) and path.strip() for path in record.expected_files)
                )
                expected_files = {
                    path.replace("\\", "/") for path in record.expected_files
                } if expected_files_valid else set()
                path = action.path or ""
                path_matches = expected_files_valid and (
                    not expected_files or path.replace("\\", "/") in expected_files
                )
                record_check(
                    f"execution_record_{index}_expected_path", path_matches,
                    "action target is not listed among the step's expected files" if not path_matches else "action target is expected",
                    path=path,
                    expected_files=sorted(expected_files),
                )

                expected_content: str | None = None
                expected_content_valid = True
                if action.type == "write_file":
                    expected_content = action.content
                elif not isinstance(record.before_content, str):
                    expected_content_valid = False
                    detail = "the pre-edit file contents were not captured"
                    record_check(
                        f"execution_record_{index}_edit_precondition", False, detail, path=path,
                    )
                else:
                    try:
                        expected_content = self._apply_edits(record.before_content, action.edits or [])
                    except ValueError as exc:
                        expected_content_valid = False
                        record_check(
                            f"execution_record_{index}_edit_precondition", False,
                            f"edit cannot be independently evaluated: {exc}", path=path,
                        )
                    else:
                        record_check(
                            f"execution_record_{index}_edit_precondition", True,
                            "all exact edits apply to the captured pre-edit contents", path=path,
                            edit_count=len(action.edits or []),
                        )

                try:
                    observed_content = repository.read_file(path)
                except (RepositoryError, OSError, UnicodeError) as exc:
                    record_check(
                        f"execution_record_{index}_repository_state", False,
                        f"target file is missing or unreadable: {exc}", path=path,
                    )
                else:
                    matches = expected_content_valid and observed_content == expected_content
                    record_check(
                        f"execution_record_{index}_repository_state", matches,
                        "repository content differs from the expected action result" if not matches else "repository content matches the expected action result",
                        path=path,
                        observed_bytes=len(observed_content.encode("utf-8")),
                        expected_bytes=(len(expected_content.encode("utf-8")) if expected_content is not None else None),
                    )

        for changed_path in repository.changed_files():
            if changed_path.endswith(".py"):
                mutated_py_paths.add(changed_path)
        static_check = self.check_python_syntax(repository, sorted(mutated_py_paths))
        static_check_passed: bool | None = (
            static_check.passed if static_check.checked_files else None
        )
        if static_check.checked_files:
            record_check(
                "python_syntax_valid",
                static_check.passed,
                "modified Python files parsed cleanly"
                if static_check.passed
                else "; ".join(static_check.errors),
                checked_files=static_check.checked_files,
                errors=static_check.errors,
            )

        host_test_status = self.classify_host_test_result(test_result) if test_result is not None else None
        tests_valid = isinstance(test_result, ToolResult) and test_result.operation == "run_command"
        record_check(
            "relevant_tests_passed", tests_passed,
            "test command result is missing, malformed, or unsuccessful" if not tests_passed else "test command succeeded",
            operation=test_result.operation if isinstance(test_result, ToolResult) else None,
            exit_code=test_result.exit_code if isinstance(test_result, ToolResult) else None,
            host_test_status=host_test_status.value if host_test_status is not None else None,
            stdout=(test_result.stdout[-1000:] if isinstance(test_result, ToolResult) else None),
            stderr=(test_result.stderr[-1000:] if isinstance(test_result, ToolResult) else None),
        )

        status = (
            VerificationStatus.VERIFIED
            if not failures and tests_passed and static_check.passed
            else VerificationStatus.REJECTED
        )
        return VerificationResult(
            status,
            checks,
            failures,
            evidence,
            host_test_status=host_test_status,
            static_check_passed=static_check_passed,
            syntax_errors=list(static_check.errors),
        )

    def assess_execution_record(
        self, repository: RepositoryAdapter, record: ExecutionRecord | None,
    ) -> IntermediateAssessment:
        """Inspect one action's direct postcondition without running tests or updating state."""
        if not isinstance(record, ExecutionRecord):
            return IntermediateAssessment(AssessmentStatus.INDETERMINATE, detail="execution record is missing or malformed")
        try:
            action = Action.validate(record.action)
        except (AttributeError, TypeError, ValueError) as exc:
            return IntermediateAssessment(AssessmentStatus.INDETERMINATE, detail=f"action is malformed: {exc}")
        if action.type in READ_ONLY_ACTION_TYPES:
            passed = isinstance(record.tool_result, ToolResult) and record.tool_result.operation == action.type and record.tool_result.success
            return IntermediateAssessment(
                AssessmentStatus.ACHIEVED if passed else AssessmentStatus.NOT_ACHIEVED,
                [VerificationCheck("intermediate_read_only_inspection", passed,
                                   "read-only inspection succeeded" if passed else "read-only inspection failed",
                                   {"action_type": action.type, "target": action.path or action.query})],
                "read-only inspection assessed",
            )
        if action.type not in MUTATION_ACTION_TYPES or not action.path:
            return IntermediateAssessment(AssessmentStatus.INDETERMINATE, detail="action has no assessable file postcondition")
        try:
            observed = repository.read_file(action.path)
        except (RepositoryError, OSError, UnicodeError):
            return IntermediateAssessment(AssessmentStatus.NOT_ACHIEVED, detail="target file is missing or unreadable")
        try:
            expected = action.content if action.type == "write_file" else self._apply_edits(record.before_content or "", action.edits or [])
        except ValueError as exc:
            return IntermediateAssessment(AssessmentStatus.INDETERMINATE, detail=f"postcondition cannot be derived: {exc}")
        passed = observed == expected
        return IntermediateAssessment(
            AssessmentStatus.ACHIEVED if passed else AssessmentStatus.NOT_ACHIEVED,
            [VerificationCheck("intermediate_repository_state", passed,
                               "repository content matches action postcondition" if passed else "repository content differs from action postcondition",
                               {"path": action.path})],
            "direct action postcondition assessed",
        )

    @staticmethod
    def _apply_edits(before_content: str, edits: list[dict[str, str]]) -> str:
        """Independently derive the file contents required by exact or normalized edits."""
        return apply_text_edits(before_content, edits)
