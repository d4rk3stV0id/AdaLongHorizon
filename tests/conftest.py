"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import subprocess
import os
import tempfile
from pathlib import Path

import pytest

from agent.artifacts import artifact_path, ensure_artifact_dir

def _sanitize_malformed_git_config() -> None:
    """Drop only malformed indexed Git overrides inherited by pytest.

    Managed shells can provide GIT_CONFIG_COUNT without every corresponding
    GIT_CONFIG_KEY_n/GIT_CONFIG_VALUE_n pair. Git then refuses even read-only
    fixture setup. A complete indexed config is preserved; an incomplete group
    is ignored for this pytest process only.
    """
    raw_count = os.environ.get("GIT_CONFIG_COUNT")
    if raw_count is None:
        return
    try:
        count = int(raw_count)
        complete = 0 <= count <= 1000 and all(
            bool(os.environ.get(f"GIT_CONFIG_KEY_{index}"))
            and bool(os.environ.get(f"GIT_CONFIG_VALUE_{index}"))
            for index in range(count)
        )
    except ValueError:
        complete = False
    if complete:
        return
    for name in list(os.environ):
        if name == "GIT_CONFIG_COUNT" or name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")):
            os.environ.pop(name, None)


def pytest_sessionstart(session) -> None:
    """Keep all Git-based tests independent of malformed parent overrides."""
    _sanitize_malformed_git_config()


def pytest_configure(config) -> None:
    """Keep pytest's default temporary workspaces under the project artifact root."""
    _sanitize_malformed_git_config()
    if config.getoption("basetemp") is None:
        parent = ensure_artifact_dir("testing", "pytest", "runs")
        config.option.basetemp = tempfile.mkdtemp(prefix="pytest-", dir=parent)


@pytest.fixture(autouse=True)
def isolate_agent_state_in_test_repositories(monkeypatch) -> None:
    """Keep test orchestrators' default state inside each disposable workspace."""
    monkeypatch.setenv("ADA_AGENT_STATE_DIR", ".agent-state")


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    """Create a minimal git-initialized temporary directory."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=tmp_path, check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=tmp_path, check=True,
    )
    return tmp_path
