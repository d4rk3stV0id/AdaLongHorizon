from pathlib import Path

from agent.artifacts import artifact_path, artifact_root, project_root
from agent.models import AgentConfig


def test_default_artifact_root_is_project_relative_and_cwd_independent(tmp_path, monkeypatch):
    monkeypatch.delenv("ADA_ARTIFACTS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    assert project_root() == Path(__file__).resolve().parents[2]
    assert artifact_root() == project_root() / ".ada_artifacts"
    assert artifact_path("runtime", "state") == project_root() / ".ada_artifacts" / "runtime" / "state"

    isolated_root = tmp_path / "not-created"
    monkeypatch.setenv("ADA_ARTIFACTS_DIR", str(isolated_root))
    assert artifact_root() == isolated_root.resolve()
    assert not isolated_root.exists()


def test_artifact_root_supports_absolute_and_project_relative_overrides(tmp_path, monkeypatch):
    absolute = tmp_path / "absolute-artifacts"
    monkeypatch.setenv("ADA_ARTIFACTS_DIR", str(absolute))
    assert artifact_root() == absolute.resolve()

    monkeypatch.setenv("ADA_ARTIFACTS_DIR", "local-artifacts")
    assert artifact_root() == (project_root() / "local-artifacts").resolve()


def test_agent_config_defaults_state_into_artifact_root_and_keeps_override(tmp_path, monkeypatch):
    monkeypatch.delenv("ADA_AGENT_STATE_DIR", raising=False)
    config = AgentConfig(workspace=str(tmp_path))
    assert Path(config.state_dir) == artifact_path("runtime", "state")

    monkeypatch.setenv("ADA_AGENT_STATE_DIR", "custom-state")
    assert AgentConfig(workspace=str(tmp_path)).state_dir == "custom-state"
