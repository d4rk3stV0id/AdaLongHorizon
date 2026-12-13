"""Single-instance SWE-bench Verified integration.

This module only prepares a task, runs the existing AdaLongHorizon persistent
orchestrator, exports its patch, and delegates grading to the official
``swebench`` CLI. Dataset rows are reduced to agent-safe fields immediately;
reference patches and grading data are never stored in the task object or run
manifest.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Any, Callable, Iterable
from uuid import uuid4

from ..artifacts import artifact_path, ensure_artifact_dir
from ..config import load_config
from ..models import AgentConfig, IssueSpec
from ..orchestrator import Orchestrator
from ..tools.repository import RepositoryAdapter


DATASET_ID = "SWE-bench/SWE-bench_Verified"
DEFAULT_SWEBENCH_VERIFIED_REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_INSTANCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_COMMIT_PATTERN = re.compile(r"^[0-9a-fA-F]{40}$")
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_OFFICIAL_STATUSES = {"pending", "resolved", "unresolved", "error", "ambiguous", "infrastructure_error"}


class SWEbenchIntegrationError(RuntimeError):
    """Raised when a task cannot be loaded or an official interface is invalid."""


@dataclass(frozen=True)
class SWEbenchTask:
    """Only the fields that may safely be exposed to the agent."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    dataset_revision: str | None = None

    @classmethod
    def from_dataset_row(
        cls, row: dict[str, Any], *, dataset_revision: str | None = None,
    ) -> "SWEbenchTask":
        if not isinstance(row, dict):
            raise SWEbenchIntegrationError("SWE-bench dataset row must be an object")
        instance_id = row.get("instance_id")
        repo = row.get("repo")
        base_commit = row.get("base_commit")
        problem_statement = row.get("problem_statement")
        if not isinstance(instance_id, str) or not _INSTANCE_ID_PATTERN.fullmatch(instance_id):
            raise SWEbenchIntegrationError("task instance_id must be a safe single path component")
        if not isinstance(repo, str) or not _REPO_PATTERN.fullmatch(repo) or ".." in repo:
            raise SWEbenchIntegrationError("task repo must be an owner/repository name")
        if not isinstance(base_commit, str) or not _COMMIT_PATTERN.fullmatch(base_commit):
            raise SWEbenchIntegrationError("task base_commit must be a full 40-character Git SHA")
        if not isinstance(problem_statement, str) or not problem_statement.strip():
            raise SWEbenchIntegrationError("task is missing problem_statement")
        # Intentionally construct a new object from an allowlist. In particular,
        # patch, test_patch, FAIL_TO_PASS, PASS_TO_PASS, and hints are not retained.
        return cls(instance_id.strip(), repo, base_commit.lower(), problem_statement, dataset_revision)

    def to_issue(self) -> IssueSpec:
        return IssueSpec(
            title=self.instance_id,
            description=self.problem_statement,
            issue_id=self.instance_id,
        )


def load_swebench_task(
    instance_id: str,
    *,
    revision: str | None = DEFAULT_SWEBENCH_VERIFIED_REVISION,
    dataset: str = DATASET_ID,
    dataset_loader: Callable[..., Iterable[dict[str, Any]]] | None = None,
) -> SWEbenchTask:
    """Load one Verified task through Hugging Face ``datasets`` (lazy optional dependency)."""
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty dataset revision")
    if not isinstance(instance_id, str) or not instance_id.strip():
        raise SWEbenchIntegrationError("instance_id must be a non-empty string")
    use_default_loader = dataset_loader is None
    if use_default_loader:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise SWEbenchIntegrationError(
                "Loading SWE-bench tasks requires the optional 'datasets' package"
            ) from exc
        dataset_loader = load_dataset

    kwargs: dict[str, Any] = {"split": "test", "revision": revision.strip()}
    if use_default_loader and not any(os.getenv(name) for name in (
        "HF_HOME", "HF_DATASETS_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
    )):
        kwargs["cache_dir"] = str(artifact_path("benchmarks", "swebench", "datasets"))
    try:
        rows = dataset_loader(dataset, **kwargs)
        for row in rows:
            if isinstance(row, dict) and row.get("instance_id") == instance_id:
                return SWEbenchTask.from_dataset_row(row, dataset_revision=revision)
    except SWEbenchIntegrationError:
        raise
    except Exception as exc:
        raise SWEbenchIntegrationError(f"could not load SWE-bench Verified dataset: {exc}") from exc
    raise SWEbenchIntegrationError(f"SWE-bench Verified instance not found: {instance_id}")


def _run_git(args: list[str], *, cwd: Path | None = None, timeout: float = 300.0) -> str:
    result = subprocess.run(
        ["git", "-c", "core.longpaths=true", *args], cwd=cwd, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=timeout, check=False, shell=False,
    )
    if result.returncode:
        raise SWEbenchIntegrationError(
            f"Git command failed ({result.returncode}): git {' '.join(args)}\n{result.stderr.strip()}"
        )
    return result.stdout.strip()


def git_provenance(cwd: str | Path | None = None) -> tuple[str, bool]:
    """Return this checkout's HEAD and tracked-file dirty state when available."""
    try:
        commit = _run_git(["rev-parse", "HEAD"], cwd=Path(cwd) if cwd is not None else None)
        status = _run_git(["status", "--porcelain", "--untracked-files=no"], cwd=Path(cwd) if cwd is not None else None)
    except (SWEbenchIntegrationError, OSError, subprocess.SubprocessError):
        return "unknown", False
    return commit or "unknown", bool(status)


class IsolatedSWEbenchWorkspace:
    """Temporary clone at the task's exact base commit, removed on context exit."""

    def __init__(
        self, task: SWEbenchTask, *, parent: str | Path | None = None,
        keep: bool = False, timeout: float = 300.0,
    ):
        self.task = task
        self.parent = Path(parent).resolve() if parent is not None else None
        self.keep = keep
        self.timeout = timeout
        self.path: Path | None = None
        self.repository: Path | None = None

    @staticmethod
    def repository_url(repo: str) -> str:
        if not _REPO_PATTERN.fullmatch(repo) or ".." in repo:
            raise SWEbenchIntegrationError("invalid GitHub repository name")
        return f"https://github.com/{repo}.git"

    def __enter__(self) -> Path:
        parent = Path(self.parent) if self.parent is not None else artifact_path(
            "benchmarks", "swebench", "workspaces",
        )
        parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix="ada-swebench-", dir=parent)).resolve()
        self.repository = self.path / "repository"
        try:
            _run_git(["clone", "--quiet", "--no-checkout", "-c", "core.longpaths=true", self.repository_url(self.task.repo), str(self.repository)], timeout=self.timeout)
            _run_git(["fetch", "--quiet", "--depth", "1", "origin", self.task.base_commit], cwd=self.repository, timeout=self.timeout)
            _run_git(["checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=self.repository, timeout=self.timeout)
            actual = _run_git(["rev-parse", "HEAD"], cwd=self.repository, timeout=self.timeout).lower()
            if actual != self.task.base_commit:
                raise SWEbenchIntegrationError(
                    f"repository checkout mismatch: requested {self.task.base_commit}, got {actual}"
                )
            return self.repository
        except Exception:
            self._cleanup()
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        if not self.keep:
            self._cleanup()

    def _cleanup(self) -> None:
        if self.path is not None and self.path.exists() and not self.keep:
            def clear_readonly(function, path, _error_info):
                os.chmod(path, stat.S_IWRITE)
                function(path)

            shutil.rmtree(self.path, onexc=clear_readonly)
        if not self.keep:
            self.path = None
            self.repository = None


@dataclass(frozen=True)
class SWEbenchRunResult:
    task: SWEbenchTask
    prediction_path: Path
    patch_path: Path
    manifest_path: Path
    run_status: str


def _safe_config_record(config: AgentConfig) -> dict[str, Any]:
    value = asdict(config)
    value["workspace"] = "<isolated-task-workspace>"
    value["state_dir"] = "<isolated-state-directory>"
    if config.provider != "ollama":
        value.pop("ollama_think", None)
    if config.provider != "gemini":
        value.pop("gemini_thinking_level", None)
        value.pop("gemini_timeout_seconds", None)
    return value


def _filesystem_safe_model_name(value: str) -> str:
    """Keep harness model labels safe as Windows and WSL2 directory names."""
    return value.translate(str.maketrans({char: "__" for char in ':/\\*?<>|'}))


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_swebench_task(
    task: SWEbenchTask | str,
    output_dir: str | Path | None = None,
    *,
    revision: str | None = DEFAULT_SWEBENCH_VERIFIED_REVISION,
    config: AgentConfig | None = None,
    llm_model: str | None = None,
    max_token_estimate: int | None = None,
    max_rounds: int | None = None,
    max_replans: int | None = None,
    context_mode: str | None = None,
    thinking: bool | str | None = None,
    planner_llm_model: str | None = None,
    executor_llm_model: str | None = None,
    planner_thinking: str | None = None,
    executor_thinking: str | None = None,
    temperature: float | None = None,
    planner_temperature: float | None = None,
    executor_temperature: float | None = None,
    ollama_num_ctx: int | None = None,
    dataset: str = DATASET_ID,
    provider: Any | None = None,
    model_name_or_path: str | None = None,
    workspace_parent: str | Path | None = None,
    keep_workspace: bool = False,
    orchestrator_factory: Callable[..., Orchestrator] = Orchestrator,
) -> SWEbenchRunResult:
    """Run one instance through ``Orchestrator.run_persistent`` and emit artifacts.

    ``output_dir`` remains outside the disposable repository. Agent state is
    also placed outside that repository so it cannot leak into the prediction.
    Execution errors are recorded and still produce an empty-patch prediction;
    workspace/setup failures are recorded and returned as failed run artifacts.
    """
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty dataset revision")
    if isinstance(task, str):
        task = load_swebench_task(task, revision=revision, dataset=dataset)
    if not isinstance(task, SWEbenchTask):
        raise SWEbenchIntegrationError("task must be a SWEbenchTask or instance_id")
    task = SWEbenchTask.from_dataset_row(
        asdict(task), dataset_revision=task.dataset_revision or revision.strip(),
    )

    if output_dir is None:
        runs_root = ensure_artifact_dir("benchmarks", "swebench", "runs")
        artifacts = runs_root / f"{task.instance_id}-{uuid4().hex}"
        artifacts.mkdir(parents=False, exist_ok=False)
    else:
        artifacts = Path(output_dir).expanduser().resolve()
        if artifacts.exists():
            if not artifacts.is_dir() or any(artifacts.iterdir()):
                raise SWEbenchIntegrationError(
                    f"output directory already exists and is not empty: {artifacts}"
                )
        else:
            artifacts.mkdir(parents=True, exist_ok=False)
        # A durable marker claims even an initially empty directory before writes.
        # Keeping it after completion makes reuse explicit and preserves the claim
        # if the process crashes; generated contents remain directly inspectable.
        claim = artifacts / ".swebench-run.lock"
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise SWEbenchIntegrationError(
                f"output directory is already claimed by another run: {artifacts}"
            ) from exc
        else:
            os.close(fd)
    prediction_path = artifacts / "predictions.jsonl"
    patch_path = artifacts / "model.patch"
    manifest_path = artifacts / "run.json"
    base_config = config or load_config(".")
    config_updates: dict[str, Any] = {}
    provider_adapter = provider
    if isinstance(provider, str):
        config_updates["provider"] = provider
        provider_adapter = None
    if max_token_estimate is not None:
        config_updates["max_token_estimate"] = max_token_estimate
    if llm_model is not None:
        config_updates["llm_model"] = llm_model
    if max_rounds is not None:
        config_updates["max_rounds"] = max_rounds
    if max_replans is not None:
        config_updates["max_replans"] = max_replans
    if context_mode is not None:
        if context_mode not in {"baseline", "compact", "adaptive"}:
            raise ValueError("context_mode must be 'baseline', 'compact', or 'adaptive'")
        config_updates["context_mode"] = context_mode
    for key, value in (("planner_llm_model", planner_llm_model), ("executor_llm_model", executor_llm_model),
                       ("planner_thinking", planner_thinking), ("executor_thinking", executor_thinking),
                       ("temperature", temperature), ("planner_temperature", planner_temperature),
                       ("executor_temperature", executor_temperature), ("ollama_num_ctx", ollama_num_ctx)):
        if value is not None:
            config_updates[key] = value
    effective_provider = config_updates.get("provider", base_config.provider)
    if thinking is not None:
        if effective_provider == "ollama":
            if isinstance(thinking, bool):
                config_updates["ollama_think"] = thinking
            elif isinstance(thinking, str) and thinking.strip().lower() in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                config_updates["ollama_think"] = thinking.strip().lower() in {"true", "1", "yes", "on"}
            else:
                raise ValueError("Ollama thinking must be a boolean value")
        elif effective_provider == "gemini":
            if not isinstance(thinking, str) or thinking.strip().lower() not in {"low", "medium", "high"}:
                raise ValueError("Gemini thinking must be one of: low, medium, high")
            config_updates["gemini_thinking_level"] = thinking.strip().lower()
    if config_updates:
        base_config = replace(base_config, **config_updates)
    task_state_root = artifacts / "agent-state" / task.instance_id
    task_config = replace(
        base_config,
        workspace="<isolated-task-workspace>",
        state_dir=str(task_state_root),
    )
    planner_model = task_config.planner_llm_model or task_config.llm_model
    executor_model = task_config.executor_llm_model or task_config.llm_model
    default_model_name = (f"{task_config.provider}:{task_config.llm_model}"
        if task_config.provider != "deterministic" else "deterministic"
    )
    if planner_model != executor_model:
        default_model_name = f"plan__{planner_model}__exec__{executor_model}"
    chosen_model = model_name_or_path or default_model_name
    chosen_model = _filesystem_safe_model_name(chosen_model)
    git_commit, git_dirty = git_provenance()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": dataset,
        "dataset_revision": task.dataset_revision,
        "instance_id": task.instance_id,
        "repo": task.repo,
        "base_commit": task.base_commit,
        "model_name_or_path": chosen_model,
        "agent_configuration": _safe_config_record(task_config),
        "run_status": "initializing",
        "internal_verification": {"status": "unavailable", "verified": False},
        "official_verdict": {"status": "pending", "source": None},
        "error": None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "budget_enforcement": "post_call_soft_cap",
    }
    patch = ""
    run_status = "failed"
    try:
        with IsolatedSWEbenchWorkspace(
            task, parent=workspace_parent, keep=keep_workspace,
        ) as repository_path:
            # StateStore writes under workspace/state_dir; an absolute path keeps
            # all durable state out of the Git checkout and exported patch.
            task_config = replace(task_config, workspace=str(repository_path))
            manifest["agent_configuration"] = _safe_config_record(task_config)
            try:
                orchestrator = orchestrator_factory(task_config, provider=provider_adapter)
                progress, rounds = orchestrator.run_persistent(task.to_issue())
                manifest["agent_task_id"] = progress.task_id
                run_trace = getattr(orchestrator, "last_run_trace", None)
                manifest["agent_run_id"] = getattr(run_trace, "run_id", None)
                internal_rounds = []
                for state, observations in rounds:
                    audit = observations.audit_result
                    internal_rounds.append({
                        "status": audit.status.value if audit is not None else "unavailable",
                        "verified": bool(audit.verified) if audit is not None else False,
                    })
                internal_verified = bool(
                    progress.status.value == "completed"
                    and internal_rounds
                    and all(item["verified"] for item in internal_rounds)
                )
                manifest["internal_verification"] = {
                    "status": "verified" if internal_verified else (
                        internal_rounds[-1]["status"] if internal_rounds else "unavailable"
                    ),
                    "verified": internal_verified,
                    "agent_progress": progress.status.value,
                    "rounds": internal_rounds,
                }
                run_status = "completed" if internal_verified else "incomplete"
            except Exception as exc:
                manifest["error"] = f"{type(exc).__name__}: {exc}"
                run_status = "failed"

            try:
                patch = RepositoryAdapter(str(repository_path)).diff()
            except Exception as exc:
                manifest["patch_export_error"] = f"{type(exc).__name__}: {exc}"
                run_status = "failed"
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        run_status = "failed"

    manifest["run_status"] = run_status
    manifest["patch_sha256"] = __import__("hashlib").sha256(patch.encode("utf-8")).hexdigest()
    manifest["patch_path"] = patch_path.name
    manifest["prediction_path"] = prediction_path.name
    patch_path.write_text(patch, encoding="utf-8")
    prediction = {
        "instance_id": task.instance_id,
        "model_name_or_path": chosen_model,
        "model_patch": patch,
    }
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False) + "\n", encoding="utf-8")
    _atomic_json(manifest_path, manifest)
    return SWEbenchRunResult(task, prediction_path, patch_path, manifest_path, run_status)


def build_official_evaluation_command(
    prediction_path: str | Path,
    run_id: str,
    *,
    workers: int = 1,
) -> list[str]:
    """Build the official SWE-bench CLI invocation without executing it."""
    if not isinstance(run_id, str) or not _RUN_ID_PATTERN.fullmatch(run_id):
        raise SWEbenchIntegrationError("run_id may contain only letters, digits, dot, underscore, and hyphen")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise SWEbenchIntegrationError("workers must be a positive integer")
    path = Path(prediction_path).resolve()
    if not path.is_file():
        raise SWEbenchIntegrationError(f"prediction file does not exist: {path}")
    return [
        "swebench", "eval", "verified", "-p", str(path),
        "--run-id", run_id, "-j", str(workers),
    ]


def run_official_evaluation(
    prediction_path: str | Path,
    run_id: str,
    *,
    workers: int = 1,
    runner: Callable[..., Any] = subprocess.run,
) -> Any:
    """Invoke the installed official SWE-bench CLI; this may start Docker grading."""
    command = build_official_evaluation_command(prediction_path, run_id, workers=workers)
    return runner(command, cwd=str(Path(prediction_path).resolve().parent), check=True, shell=False)


def read_official_verdict(report_path: str | Path, instance_id: str) -> dict[str, Any]:
    """Read the official per-instance ``report.json`` without conflating internal verification."""
    path = Path(report_path)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SWEbenchIntegrationError(f"could not read SWE-bench report: {exc}") from exc
    value = report.get(instance_id) if isinstance(report, dict) and instance_id in report else report
    if not isinstance(value, dict) or not isinstance(value.get("resolved"), bool):
        raise SWEbenchIntegrationError("official report must contain a boolean resolved verdict for the instance")
    return {
        "status": "resolved" if value["resolved"] else "unresolved",
        "source": str(path.resolve()),
        "resolved": value["resolved"],
        "patch_successfully_applied": value.get("patch_successfully_applied"),
    }


def record_official_verdict(manifest_path: str | Path, report_path: str | Path) -> dict[str, Any]:
    """Attach a harness report's official verdict to a run manifest."""
    path = Path(manifest_path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SWEbenchIntegrationError(f"could not read run manifest: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("instance_id"), str):
        raise SWEbenchIntegrationError("run manifest has no valid instance_id")
    verdict = read_official_verdict(report_path, manifest["instance_id"])
    if verdict["status"] not in _OFFICIAL_STATUSES:
        raise SWEbenchIntegrationError("unsupported official verdict")
    manifest["official_verdict"] = verdict
    _atomic_json(path, manifest)
    return verdict


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run one SWE-bench Verified instance with AdaLongHorizon.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="load, initialize, and run one task")
    run_parser.add_argument("--instance", required=True)
    run_parser.add_argument(
        "--output", default=None,
        help="run output directory (defaults under .ada_artifacts)",
    )
    run_parser.add_argument("--revision", default=DEFAULT_SWEBENCH_VERIFIED_REVISION)
    run_parser.add_argument("--workspace-parent")
    run_parser.add_argument("--keep-workspace", action="store_true")
    run_parser.add_argument("--planner-llm-model")
    run_parser.add_argument("--executor-llm-model")
    run_parser.add_argument("--planner-thinking")
    run_parser.add_argument("--executor-thinking")
    run_parser.add_argument("--temperature", type=float)
    run_parser.add_argument("--planner-temperature", type=float)
    run_parser.add_argument("--executor-temperature", type=float)
    run_parser.add_argument("--ollama-num-ctx", type=int)
    eval_parser = subparsers.add_parser("evaluate", help="invoke the official SWE-bench harness")
    eval_parser.add_argument("--predictions", required=True)
    eval_parser.add_argument("--run-id", required=True)
    eval_parser.add_argument("--workers", type=int, default=1)
    verdict_parser = subparsers.add_parser("record-report", help="attach one official report to run.json")
    verdict_parser.add_argument("--manifest", required=True)
    verdict_parser.add_argument("--report", required=True)
    args = parser.parse_args()

    if args.command == "run":
        config = load_config(".")
        if config.provider == "deterministic":
            parser.error("set ADA_AGENT_PROVIDER=ollama and ADA_LLM_MODEL before running benchmark inference")
        result = run_swebench_task(
            args.instance, args.output, revision=args.revision,
            config=config, workspace_parent=args.workspace_parent,
            keep_workspace=args.keep_workspace,
            planner_llm_model=args.planner_llm_model,
            executor_llm_model=args.executor_llm_model,
            planner_thinking=args.planner_thinking,
            executor_thinking=args.executor_thinking,
            temperature=args.temperature,
            planner_temperature=args.planner_temperature,
            executor_temperature=args.executor_temperature,
            ollama_num_ctx=args.ollama_num_ctx,
        )
        print(json.dumps(asdict(result), default=str, indent=2))
    elif args.command == "evaluate":
        run_official_evaluation(args.predictions, args.run_id, workers=args.workers)
    else:
        print(json.dumps(record_official_verdict(args.manifest, args.report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
