"""Pinned, reproducible batch trials for SWE-bench Verified cohorts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Literal

from ..artifacts import artifact_path
from ..config import load_config
from ..models import AgentConfig
from . import swebench


_INSTANCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class TrialSpec:
    """One execution in an experiment cohort."""

    instance_id: str
    trial_index: int


@dataclass(frozen=True)
class ExperimentSpec:
    """JSON-loadable, fully pinned configuration for a batch experiment."""

    experiment_id: str
    treatment: str
    instance_ids: list[str]
    provider: str
    llm_model: str
    max_token_estimate: int
    max_rounds: int
    max_replans: int
    dataset: str = swebench.DATASET_ID
    dataset_revision: str = swebench.DEFAULT_SWEBENCH_VERIFIED_REVISION
    repeats: int = 1
    thinking: bool | str | None = None
    allow_dirty_repo: bool = False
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
        for key in ("experiment_id", "treatment", "dataset", "dataset_revision", "llm_model"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string")
        if not _EXPERIMENT_ID_PATTERN.fullmatch(self.experiment_id) or not _EXPERIMENT_ID_PATTERN.fullmatch(self.treatment):
            raise ValueError("experiment_id and treatment may contain only letters, digits, dot, underscore, and hyphen")
        if self.provider not in {"ollama", "gemini"}:
            raise ValueError("provider must be 'ollama' or 'gemini'")
        if not isinstance(self.instance_ids, list) or not self.instance_ids:
            raise ValueError("instance_ids must be a non-empty list")
        if any(not isinstance(item, str) or not _INSTANCE_ID_PATTERN.fullmatch(item) for item in self.instance_ids):
            raise ValueError("instance_ids must contain safe, non-empty instance identifiers")
        if len(set(self.instance_ids)) != len(self.instance_ids):
            raise ValueError("instance_ids must be unique")
        for field in ("repeats", "max_token_estimate", "max_rounds", "max_replans"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field} must be an integer")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        if self.max_token_estimate < 1 or self.max_rounds < 1 or self.max_replans < 0:
            raise ValueError("budgets must be positive (max_replans may be zero)")
        if not isinstance(self.allow_dirty_repo, bool):
            raise ValueError("allow_dirty_repo must be a boolean")
        if self.context_mode not in {"baseline", "compact", "adaptive"}:
            raise ValueError("context_mode must be 'baseline', 'compact', or 'adaptive'")
        if self.thinking is not None and not isinstance(self.thinking, (bool, str)):
            raise ValueError("thinking must be a boolean, string, or null")
        if isinstance(self.thinking, str) and not self.thinking.strip():
            raise ValueError("thinking must not be blank")
        if self.provider == "ollama" and isinstance(self.thinking, str):
            if self.thinking.strip().lower() not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                raise ValueError("Ollama thinking must be a boolean value")
        if self.provider == "gemini" and self.thinking is not None:
            if not isinstance(self.thinking, str) or self.thinking.strip().lower() not in {"low", "medium", "high"}:
                raise ValueError("Gemini thinking must be one of: low, medium, high")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ExperimentSpec":
        if not isinstance(value, dict):
            raise ValueError("experiment spec must be a JSON object")
        allowed = set(cls.__dataclass_fields__)
        extra = set(value) - allowed
        if extra:
            raise ValueError(f"unknown experiment spec field(s): {', '.join(sorted(extra))}")
        return cls(**value)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentSpec":
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not load experiment spec: {exc}") from exc
        return cls.from_dict(value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _experiment_output_dir(spec: ExperimentSpec, output_dir: str | Path | None) -> Path:
    if output_dir is not None:
        return Path(output_dir).expanduser().resolve()
    return artifact_path("benchmarks", "swebench", "experiments", spec.experiment_id, spec.treatment).resolve()


def _claim_output_dir(path: Path) -> None:
    if path.exists():
        if not path.is_dir():
            raise swebench.SWEbenchIntegrationError(f"experiment output path is not a directory: {path}")
        if (path / ".experiment-run.lock").exists():
            raise swebench.SWEbenchIntegrationError(f"experiment output directory is already claimed: {path}")
        if any(path.iterdir()):
            raise swebench.SWEbenchIntegrationError(f"experiment output directory already exists and is not empty: {path}")
    else:
        path.mkdir(parents=True, exist_ok=False)
    try:
        fd = os.open(path / ".experiment-run.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise swebench.SWEbenchIntegrationError(f"experiment output directory is already claimed: {path}") from exc
    else:
        os.close(fd)


def run_experiment_batch(
    spec: ExperimentSpec,
    output_dir: str | Path | None = None,
    *,
    task_loader: Callable[..., swebench.SWEbenchTask] | None = None,
    trial_runner: Callable[..., Any] | None = None,
    config: AgentConfig | None = None,
) -> Path:
    """Run every cohort item sequentially and return the immutable manifest path."""
    if not isinstance(spec, ExperimentSpec):
        raise TypeError("spec must be an ExperimentSpec")
    git_commit, git_dirty = swebench.git_provenance()
    if git_dirty and not spec.allow_dirty_repo:
        raise swebench.SWEbenchIntegrationError(
            "refusing formal experiment from a dirty tracked worktree; set allow_dirty_repo=true or pass --allow-dirty"
        )

    root = _experiment_output_dir(spec, output_dir)
    _claim_output_dir(root)
    started_at = _utc_now()
    trial_loader = task_loader or swebench.load_swebench_task
    runner = trial_runner or swebench.run_swebench_task
    base_config = config or load_config(".")
    trial_config = replace(
        base_config,
        provider=spec.provider,
        llm_model=spec.llm_model,
        max_token_estimate=spec.max_token_estimate,
        max_rounds=spec.max_rounds,
        max_replans=spec.max_replans,
        context_mode=spec.context_mode,
        planner_llm_model=spec.planner_llm_model if spec.planner_llm_model is not None else base_config.planner_llm_model,
        executor_llm_model=spec.executor_llm_model if spec.executor_llm_model is not None else base_config.executor_llm_model,
        planner_thinking=spec.planner_thinking if spec.planner_thinking is not None else base_config.planner_thinking,
        executor_thinking=spec.executor_thinking if spec.executor_thinking is not None else base_config.executor_thinking,
        temperature=spec.temperature if spec.temperature is not None else base_config.temperature,
        planner_temperature=spec.planner_temperature if spec.planner_temperature is not None else base_config.planner_temperature,
        executor_temperature=spec.executor_temperature if spec.executor_temperature is not None else base_config.executor_temperature,
        ollama_num_ctx=spec.ollama_num_ctx if spec.ollama_num_ctx is not None else base_config.ollama_num_ctx,
    )
    if spec.thinking is not None:
        if spec.provider == "ollama":
            if isinstance(spec.thinking, bool):
                trial_config = replace(trial_config, ollama_think=spec.thinking)
            elif spec.thinking.strip().lower() in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                trial_config = replace(trial_config, ollama_think=spec.thinking.strip().lower() in {"true", "1", "yes", "on"})
            else:
                raise ValueError("Ollama thinking must be a boolean value")
        else:
            trial_config = replace(trial_config, gemini_thinking_level=str(spec.thinking).lower())

    trial_entries: list[dict[str, Any]] = []
    repeat_predictions: dict[int, list[dict[str, Any]]] = {index: [] for index in range(1, spec.repeats + 1)}
    for instance_id in spec.instance_ids:
        for trial_index in range(1, spec.repeats + 1):
            trial = TrialSpec(instance_id, trial_index)
            relative_dir = Path("trials") / instance_id / f"trial_{trial_index}"
            trial_dir = root / relative_dir
            run_json = trial_dir / "run.json"
            patch_path = trial_dir / "model.patch"
            prediction_path = trial_dir / "predictions.jsonl"
            entry: dict[str, Any] = {
                **asdict(trial),
                "output_dir": relative_dir.as_posix(),
                "run_json": run_json.relative_to(root).as_posix(),
                "model_patch": patch_path.relative_to(root).as_posix(),
                "predictions_jsonl": prediction_path.relative_to(root).as_posix(),
                "run_status": "error",
                "error": None,
            }
            try:
                trial_dir.mkdir(parents=True, exist_ok=False)
                task = trial_loader(instance_id, revision=spec.dataset_revision, dataset=spec.dataset)
                result = runner(
                    task,
                    trial_dir,
                    revision=spec.dataset_revision,
                    dataset=spec.dataset,
                    config=trial_config,
                    llm_model=spec.llm_model,
                    max_token_estimate=spec.max_token_estimate,
                    max_rounds=spec.max_rounds,
                    max_replans=spec.max_replans,
                    context_mode=spec.context_mode,
                    thinking=spec.thinking,
                    **{key: value for key, value in {
                        "planner_llm_model": spec.planner_llm_model,
                        "executor_llm_model": spec.executor_llm_model,
                        "planner_thinking": spec.planner_thinking,
                        "executor_thinking": spec.executor_thinking,
                        "temperature": spec.temperature,
                        "planner_temperature": spec.planner_temperature,
                        "executor_temperature": spec.executor_temperature,
                        "ollama_num_ctx": spec.ollama_num_ctx,
                    }.items() if value is not None},
                )
                entry["run_status"] = getattr(result, "run_status", "completed")
                if prediction_path.is_file():
                    for line in prediction_path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        prediction = json.loads(line)
                        required = {"instance_id", "model_name_or_path", "model_patch"}
                        if not isinstance(prediction, dict) or not required.issubset(prediction):
                            raise ValueError("trial prediction does not match SWE-bench harness schema")
                        repeat_predictions[trial_index].append({key: prediction[key] for key in (
                            "instance_id", "model_name_or_path", "model_patch",
                        )})
            except Exception as exc:
                entry["run_status"] = "error"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            trial_entries.append(entry)

    combined_paths: dict[int, str] = {}
    for trial_index, predictions in repeat_predictions.items():
        name = "predictions.jsonl" if spec.repeats == 1 else f"predictions_trial_{trial_index}.jsonl"
        combined_path = root / name
        combined_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8")
        combined_paths[trial_index] = name

    manifest = {
        "schema_version": 1,
        "experiment_spec": asdict(spec),
        "context_mode": spec.context_mode,
        "dataset_revision": spec.dataset_revision,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "budget_enforcement": "post_call_soft_cap",
        "started_at_utc": started_at,
        "ended_at_utc": _utc_now(),
        "combined_predictions": combined_paths,
        "trials": trial_entries,
    }
    manifest_path = root / "experiment_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run a pinned SWE-bench trial cohort.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run an experiment spec")
    run_parser.add_argument("--spec", required=True)
    run_parser.add_argument("--output")
    run_parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    spec = ExperimentSpec.from_json(args.spec)
    if args.allow_dirty and not spec.allow_dirty_repo:
        spec = replace(spec, allow_dirty_repo=True)
    print(run_experiment_batch(spec, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
