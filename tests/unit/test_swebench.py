"""Focused tests for the optional one-task SWE-bench integration."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType

import pytest

from agent.benchmarks import swebench
from agent.llm.provider import DeterministicProvider
from agent.models import AgentConfig


def _row(**overrides):
    row = {
        "instance_id": "sample__repo-123",
        "repo": "sample/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Fix the reported issue.",
        "patch": "GOLD MUST NOT LEAK",
        "test_patch": "GRADING TESTS MUST NOT LEAK",
        "FAIL_TO_PASS": ["test_secret"],
        "PASS_TO_PASS": ["test_existing"],
    }
    row.update(overrides)
    return row


def test_task_loader_uses_verified_split_and_exposes_only_agent_safe_fields():
    calls = []

    def loader(dataset, **kwargs):
        calls.append((dataset, kwargs))
        return [_row()]

    task = swebench.load_swebench_task("sample__repo-123", revision="revision-sha", dataset_loader=loader)

    assert calls == [(swebench.DATASET_ID, {"split": "test", "revision": "revision-sha"})]
    assert task.problem_statement == "Fix the reported issue."
    assert not hasattr(task, "patch")
    assert not hasattr(task, "test_patch")
    assert "GOLD" not in repr(task)
    assert task.to_issue().issue_id == task.instance_id


def test_task_loader_pins_default_revision_and_records_it():
    calls = []

    def loader(dataset, **kwargs):
        calls.append((dataset, kwargs))
        return [_row()]

    task = swebench.load_swebench_task("sample__repo-123", dataset_loader=loader)

    assert calls == [(swebench.DATASET_ID, {
        "split": "test", "revision": swebench.DEFAULT_SWEBENCH_VERIFIED_REVISION,
    })]
    assert task.dataset_revision == swebench.DEFAULT_SWEBENCH_VERIFIED_REVISION


@pytest.mark.parametrize("revision", [None, "", "   "])
def test_task_loader_rejects_missing_or_empty_revision(revision):
    with pytest.raises(ValueError, match="revision must be a non-empty"):
        swebench.load_swebench_task("sample__repo-123", revision=revision, dataset_loader=lambda *a, **k: [_row()])


@pytest.mark.parametrize("overrides", [
    {"repo": "../outside"},
    {"instance_id": "../escape"},
    {"base_commit": "bad"},
    {"problem_statement": ""},
])
def test_task_loader_rejects_unsafe_or_incomplete_rows(overrides):
    with pytest.raises(swebench.SWEbenchIntegrationError):
        swebench.SWEbenchTask.from_dataset_row(_row(**overrides))


def test_loader_reports_missing_instance_and_optional_dependency_error():
    with pytest.raises(swebench.SWEbenchIntegrationError, match="not found"):
        swebench.load_swebench_task("missing__repo-1", dataset_loader=lambda *args, **kwargs: [_row()])


def test_default_dataset_cache_uses_artifact_root(tmp_path, monkeypatch):
    calls = []
    datasets = ModuleType("datasets")
    datasets.load_dataset = lambda dataset, **kwargs: (calls.append((dataset, kwargs)) or [_row()])
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setenv("ADA_ARTIFACTS_DIR", str(tmp_path / "artifact-root"))
    for name in ("HF_HOME", "HF_DATASETS_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)

    swebench.load_swebench_task("sample__repo-123")

    assert calls[0][1]["cache_dir"] == str(
        (tmp_path / "artifact-root" / "benchmarks" / "swebench" / "datasets").resolve()
    )


def test_complete_patch_export_uses_git_binary_format_and_isolation(git_repo: Path):
    (git_repo / "before.txt").write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "add", "before.txt"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "base"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    (git_repo / "before.txt").write_text("changed\n", encoding="utf-8")
    (git_repo / "new.txt").write_text("added\n", encoding="utf-8")
    (git_repo / "deleted.txt").write_text("deleted\n", encoding="utf-8")
    subprocess.run(["git", "add", "deleted.txt"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "second"], cwd=git_repo, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    (git_repo / "deleted.txt").unlink()
    index_before = (git_repo / ".git" / "index").read_bytes()

    patch = swebench.RepositoryAdapter(str(git_repo)).diff()

    assert "before.txt" in patch and "+changed" in patch
    assert "new.txt" in patch and "+added" in patch
    assert "deleted.txt" in patch and "deleted file mode" in patch
    assert (git_repo / ".git" / "index").read_bytes() == index_before


def _prepare_local_source_repo(source: Path) -> str:
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=source, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=source, check=True)
    (source / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths=['tests']\npythonpath=['.']\n", encoding="utf-8",
    )
    (source / "src").mkdir()
    (source / "tests").mkdir()
    subprocess.run(["git", "add", "."], cwd=source, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "benchmark base"], cwd=source, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source, check=True,
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
    ).stdout.strip()
    return commit


def test_run_task_uses_artifact_defaults_and_keeps_verdicts_separate(tmp_path, git_repo, monkeypatch):
    source = git_repo
    base_commit = _prepare_local_source_repo(source)
    original_git = swebench._run_git
    git_calls = []

    def local_clone_git(args, *, cwd=None, timeout=300.0):
        git_calls.append(list(args))
        if args[0] == "clone":
            shutil.copytree(source, Path(args[-1]))
            return ""
        if args[0] in {"fetch", "checkout"}:
            return ""
        return original_git(args, cwd=cwd, timeout=timeout)

    monkeypatch.setattr(swebench, "_run_git", local_clone_git)
    task = swebench.SWEbenchTask(
        "sample__repo-123", "sample/repo", base_commit,
        "Add a function to normalize whitespace in strings and tests.",
        swebench.DEFAULT_SWEBENCH_VERIFIED_REVISION,
    )
    artifact_root = tmp_path.parent / "artifact-root"
    monkeypatch.setenv("ADA_ARTIFACTS_DIR", str(artifact_root))
    config = AgentConfig(workspace=".", provider="ollama", llm_model="mock-model")

    result = swebench.run_swebench_task(
        task, config=config, provider=DeterministicProvider(), context_mode="compact",
    )

    assert result.run_status == "completed"
    output = result.manifest_path.parent
    assert output.parent == artifact_root / "benchmarks" / "swebench" / "runs"
    prediction = json.loads(result.prediction_path.read_text(encoding="utf-8"))
    assert set(prediction) == {"instance_id", "model_name_or_path", "model_patch"}
    assert prediction["instance_id"] == task.instance_id
    assert prediction["model_name_or_path"] == "ollama__mock-model"
    assert "new file mode" in prediction["model_patch"]
    assert "src/text_tools.py" in prediction["model_patch"]
    assert "tests/test_text_tools.py" in prediction["model_patch"]
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["base_commit"] == base_commit
    assert manifest["model_name_or_path"] == "ollama__mock-model"
    assert manifest["agent_configuration"]["context_mode"] == "compact"
    assert ["fetch", "--quiet", "--depth", "1", "origin", base_commit] in git_calls
    assert ["checkout", "--quiet", "--detach", "FETCH_HEAD"] in git_calls
    assert manifest["dataset_revision"] == swebench.DEFAULT_SWEBENCH_VERIFIED_REVISION
    assert manifest["internal_verification"]["verified"] is True
    assert manifest["official_verdict"] == {"status": "pending", "source": None}
    workspace_parent = artifact_root / "benchmarks" / "swebench" / "workspaces"
    assert workspace_parent.is_dir()
    assert not list(workspace_parent.iterdir())

    report = output / "report.json"
    report.write_text(json.dumps({task.instance_id: {"resolved": True, "patch_successfully_applied": True}}))
    verdict = swebench.record_official_verdict(result.manifest_path, report)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert verdict["status"] == "resolved"
    assert manifest["official_verdict"]["resolved"] is True
    assert manifest["internal_verification"]["verified"] is True
    with pytest.raises(swebench.SWEbenchIntegrationError, match="already exists and is not empty"):
        swebench.run_swebench_task(
            task, output, config=config, provider=DeterministicProvider(),
        )


def test_claimed_or_nonempty_output_is_rejected_without_overwriting(tmp_path):
    task = swebench.SWEbenchTask("sample__repo-123", "sample/repo", "a" * 40, "Issue")
    output = tmp_path / "claimed"
    output.mkdir()
    protected = {
        "predictions.jsonl": "prediction sentinel",
        "model.patch": "patch sentinel",
        "run.json": "manifest sentinel",
    }
    for name, content in protected.items():
        (output / name).write_text(content, encoding="utf-8")
    with pytest.raises(swebench.SWEbenchIntegrationError, match="already exists and is not empty"):
        swebench.run_swebench_task(task, output)
    assert {name: (output / name).read_text(encoding="utf-8") for name in protected} == protected

    claimed = tmp_path / "already-claimed"
    claimed.mkdir()
    (claimed / ".swebench-run.lock").touch()
    with pytest.raises(swebench.SWEbenchIntegrationError, match="already exists and is not empty|already claimed"):
        swebench.run_swebench_task(task, claimed)
    assert list(claimed.iterdir()) == [claimed / ".swebench-run.lock"]


def test_run_task_records_setup_failure_and_cleans_workspace(tmp_path, monkeypatch):
    task = swebench.SWEbenchTask("sample__repo-123", "sample/repo", "a" * 40, "Issue")
    workspace_parent = tmp_path / "workspaces"

    def fail_git(*args, **kwargs):
        raise swebench.SWEbenchIntegrationError("clone failed")

    monkeypatch.setattr(swebench, "_run_git", fail_git)
    result = swebench.run_swebench_task(task, tmp_path / "artifacts", workspace_parent=workspace_parent)

    assert result.run_status == "failed"
    assert json.loads(result.prediction_path.read_text())["model_patch"] == ""
    manifest = json.loads(result.manifest_path.read_text())
    assert "clone failed" in manifest["error"]
    assert manifest["official_verdict"]["status"] == "pending"
    assert not list(workspace_parent.iterdir())


def test_official_command_and_report_parsing(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("{}\n", encoding="utf-8")
    command = swebench.build_official_evaluation_command(predictions, "m7a-smoke", workers=2)
    assert command[:4] == ["swebench", "eval", "verified", "-p"]
    assert command[-4:] == ["--run-id", "m7a-smoke", "-j", "2"]
    with pytest.raises(swebench.SWEbenchIntegrationError, match="run_id"):
        swebench.build_official_evaluation_command(predictions, "../bad")

    report = tmp_path / "report.json"
    report.write_text(json.dumps({"sample__repo-123": {"resolved": False}}), encoding="utf-8")
    assert swebench.read_official_verdict(report, "sample__repo-123")["status"] == "unresolved"


def test_official_harness_invocation_is_mockable(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("{}\n", encoding="utf-8")
    observed = {}

    def fake_runner(command, **kwargs):
        observed["command"] = command
        observed["kwargs"] = kwargs
        return "mocked"

    assert swebench.run_official_evaluation(predictions, "run-1", runner=fake_runner) == "mocked"
    assert observed["command"][2] == "verified"
    assert observed["kwargs"]["check"] is True
    assert observed["kwargs"]["shell"] is False
