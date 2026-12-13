"""Offline tests for immutable SWE-bench batch trials."""

from dataclasses import dataclass
import json

import pytest

from agent.benchmarks import swebench, trials


def _spec(**overrides):
    values = {
        "experiment_id": "m7b-test",
        "treatment": "baseline",
        "instance_ids": ["sample__repo-1", "sample__repo-2"],
        "provider": "ollama",
        "llm_model": "mock-model",
        "max_token_estimate": 40_000,
        "max_rounds": 8,
        "max_replans": 2,
    }
    values.update(overrides)
    return trials.ExperimentSpec(**values)


@dataclass
class _Result:
    run_status: str = "completed"


def _mocks(monkeypatch, *, dirty=False, fail_instance=None):
    monkeypatch.setattr(swebench, "git_provenance", lambda: ("a" * 40, dirty))

    def loader(instance_id, **kwargs):
        return swebench.SWEbenchTask(
            instance_id, "sample/repo", "b" * 40, f"Issue for {instance_id}", kwargs.get("revision"),
        )

    def runner(task, output_dir, **kwargs):
        if task.instance_id == fail_instance:
            raise RuntimeError("mock trial failure")
        prediction = {
            "instance_id": task.instance_id,
            "model_name_or_path": f"{kwargs['config'].provider}:{kwargs['config'].llm_model}",
            "model_patch": "diff --git a/x b/x\n",
        }
        (output_dir / "predictions.jsonl").write_text(json.dumps(prediction) + "\n", encoding="utf-8")
        (output_dir / "model.patch").write_text(prediction["model_patch"], encoding="utf-8")
        (output_dir / "run.json").write_text(json.dumps({"run_status": "completed"}), encoding="utf-8")
        return _Result()

    return loader, runner


def test_dirty_repo_is_refused_unless_explicitly_allowed(tmp_path, monkeypatch):
    loader, runner = _mocks(monkeypatch, dirty=True)
    with pytest.raises(swebench.SWEbenchIntegrationError, match="dirty tracked worktree"):
        trials.run_experiment_batch(_spec(), tmp_path / "refused", task_loader=loader, trial_runner=runner)

    manifest_path = trials.run_experiment_batch(
        _spec(allow_dirty_repo=True), tmp_path / "allowed", task_loader=loader, trial_runner=runner,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["git_dirty"] is True


def test_nonempty_output_directory_is_not_reused(tmp_path, monkeypatch):
    loader, runner = _mocks(monkeypatch)
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "sentinel"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(swebench.SWEbenchIntegrationError, match="already exists and is not empty"):
        trials.run_experiment_batch(_spec(), output, task_loader=loader, trial_runner=runner)
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("overrides, message", [
    ({"instance_ids": []}, "instance_ids"),
    ({"repeats": 0}, "repeats"),
    ({"dataset_revision": "   "}, "dataset_revision"),
])
def test_spec_rejects_invalid_cohort_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        _spec(**overrides)


def test_spec_rejects_invalid_context_mode():
    with pytest.raises(ValueError, match="context_mode"):
        _spec(context_mode="aggressive")


def test_failed_trial_is_recorded_and_remaining_trials_continue(tmp_path, monkeypatch):
    loader, runner = _mocks(monkeypatch, fail_instance="sample__repo-1")
    manifest_path = trials.run_experiment_batch(
        _spec(), tmp_path / "batch", task_loader=loader, trial_runner=runner,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["trials"][0]["run_status"] == "error"
    assert "mock trial failure" in manifest["trials"][0]["error"]
    assert manifest["trials"][1]["run_status"] == "completed"
    combined = (manifest_path.parent / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["instance_id"] for line in combined] == ["sample__repo-2"]


def test_manifest_and_combined_predictions_include_provenance_and_paths(tmp_path, monkeypatch):
    loader, runner = _mocks(monkeypatch)
    spec = _spec(dataset_revision="pinned-revision", repeats=2)
    manifest_path = trials.run_experiment_batch(
        spec, tmp_path / "batch", task_loader=loader, trial_runner=runner,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["git_commit"] == "a" * 40
    assert manifest["git_dirty"] is False
    assert manifest["dataset_revision"] == "pinned-revision"
    assert manifest["experiment_spec"]["dataset_revision"] == "pinned-revision"
    assert manifest["budget_enforcement"] == "post_call_soft_cap"
    assert manifest["context_mode"] == "baseline"
    assert len(manifest["trials"]) == 4
    for entry in manifest["trials"]:
        for key in ("run_json", "model_patch", "predictions_jsonl"):
            assert (manifest_path.parent / entry[key]).is_file()
    for repeat in (1, 2):
        combined_path = manifest_path.parent / f"predictions_trial_{repeat}.jsonl"
        predictions = [json.loads(line) for line in combined_path.read_text(encoding="utf-8").splitlines()]
        assert len(predictions) == 2
        assert all(set(row) == {"instance_id", "model_name_or_path", "model_patch"} for row in predictions)


def test_compact_context_mode_is_passed_to_trials_and_manifest(tmp_path, monkeypatch):
    calls = []
    loader, runner = _mocks(monkeypatch)
    def recording_runner(*args, **kwargs):
        calls.append((kwargs["context_mode"], kwargs["config"].context_mode))
        return runner(*args, **kwargs)
    manifest_path = trials.run_experiment_batch(
        _spec(instance_ids=["sample__repo-1"], context_mode="compact"), tmp_path / "compact",
        task_loader=loader, trial_runner=recording_runner,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert calls == [("compact", "compact")]
    assert manifest["context_mode"] == "compact"
    assert manifest["experiment_spec"]["context_mode"] == "compact"


def test_single_repeat_exports_predictions_jsonl(tmp_path, monkeypatch):
    loader, runner = _mocks(monkeypatch)
    manifest_path = trials.run_experiment_batch(
        _spec(instance_ids=["sample__repo-1"]), tmp_path / "batch", task_loader=loader, trial_runner=runner,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["combined_predictions"] == {"1": "predictions.jsonl"}
    assert (manifest_path.parent / "predictions.jsonl").is_file()
