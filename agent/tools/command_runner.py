from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..artifacts import ensure_artifact_dir
from ..errors import RepositoryError


class CommandRunner:
    """Run only explicitly permitted argument-array commands in the workspace."""

    ALLOWED = {"pytest", "python", "py", "git"}

    def __init__(self, workspace: Path, timeout: float = 30.0):
        self.workspace = workspace.resolve(strict=True)
        self.timeout = timeout

    def run(self, args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        is_python = bool(args) and (args[0] in {"python", "py"} or args[0] == sys.executable)
        if not args or (args[0] not in self.ALLOWED and not is_python):
            raise RepositoryError("command is not allowlisted")
        if any("\x00" in item for item in args):
            raise RepositoryError("invalid command argument")
        if args[0] == "git" and args[1:] not in (
            ["status", "--short", "--branch"],
            ["status", "--porcelain", "--untracked-files=all"],
            ["diff", "--"],
            ["diff", "--unified=1", "--"],
            ["rev-parse", "HEAD"],
        ):
            raise RepositoryError("only fixed read-only Git inspection commands are permitted")
        if is_python and args[1:] not in (["-m", "pytest"], ["-m", "pytest", "-q"]):
            raise RepositoryError("Python may only be used to invoke pytest")
        if args[0] == "pytest" and any(arg not in {"-q", "-v"} for arg in args[1:]):
            raise RepositoryError("only basic pytest verbosity flags are permitted")
        exec_args = ["git", "-c", "core.longpaths=true", *args[1:]] if args[0] == "git" else args
        try:
            return subprocess.run(exec_args, cwd=self.workspace, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True,
                                  timeout=timeout or self.timeout, check=False, shell=False)
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(args, 124, exc.stdout or "", exc.stderr or "command timed out")

    def diff_workspace(self) -> str:
        """Return the complete working-tree patch without changing the real Git index.

        Git's ordinary ``diff`` omits untracked files. Build a temporary index
        and object store from HEAD, add the current workspace to those temporary
        stores, and ask Git for the binary-capable cached diff. Repository index
        and object database are untouched.
        """
        temporary_parent = ensure_artifact_dir("runtime", "temporary_workspaces")
        with tempfile.TemporaryDirectory(prefix="ada-git-diff-", dir=temporary_parent) as temporary:
            object_path_result = subprocess.run(
                ["git", "-c", "core.longpaths=true", "rev-parse", "--git-path", "objects"], cwd=self.workspace,
                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                check=False, shell=False,
            )
            if object_path_result.returncode:
                raise RepositoryError(f"could not locate Git object store: {object_path_result.stderr.strip()}")
            original_objects = Path(object_path_result.stdout.strip())
            if not original_objects.is_absolute():
                original_objects = self.workspace / original_objects
            temporary_objects = Path(temporary) / "objects"
            temporary_objects.mkdir()
            env = os.environ.copy()
            env["GIT_INDEX_FILE"] = str(Path(temporary) / "index")
            env["GIT_OBJECT_DIRECTORY"] = str(temporary_objects)
            env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = str(original_objects.resolve())

            def run_git(args: list[str]) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    ["git", "-c", "core.longpaths=true", *args], cwd=self.workspace, env=env,
                    stdin=subprocess.DEVNULL, capture_output=True, text=True,
                    check=False, shell=False,
                )

            seeded = run_git(["read-tree", "HEAD"])
            if seeded.returncode:
                # An unborn repository has no HEAD; represent all files as new.
                seeded = run_git(["read-tree", "--empty"])
            if seeded.returncode:
                raise RepositoryError(f"could not initialize temporary Git index: {seeded.stderr.strip()}")

            added = run_git(["add", "-A", "--", "."])
            if added.returncode:
                raise RepositoryError(f"could not stage workspace in temporary Git index: {added.stderr.strip()}")

            diff = run_git(["diff", "--cached", "--binary", "--full-index", "--no-ext-diff", "--"])
            if diff.returncode:
                raise RepositoryError(f"could not create workspace diff: {diff.stderr.strip()}")
            return diff.stdout
