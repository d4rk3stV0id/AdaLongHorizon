"""Consistent locations for local, generated AdaLongHorizon artifacts."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the installed/source project root, independent of the CWD."""
    return Path(__file__).resolve().parents[1]


def artifact_root() -> Path:
    """Return the configured artifact root, defaulting to ``<project>/.ada_artifacts``.

    A relative ``ADA_ARTIFACTS_DIR`` is resolved from the project root so that
    launching the CLI from another working directory cannot scatter outputs.
    """
    override = os.getenv("ADA_ARTIFACTS_DIR")
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            path = project_root() / path
        return path.resolve()
    return project_root() / ".ada_artifacts"


def artifact_path(*parts: str) -> Path:
    """Return an artifact path without creating it."""
    return artifact_root().joinpath(*parts)


def ensure_artifact_dir(*parts: str) -> Path:
    """Create and return one artifact directory when a caller needs it."""
    path = artifact_path(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_state_dir() -> str:
    """Default state location, with ADA_AGENT_STATE_DIR kept as an override."""
    override = os.getenv("ADA_AGENT_STATE_DIR")
    if override:
        return override
    return str(artifact_path("runtime", "state"))
