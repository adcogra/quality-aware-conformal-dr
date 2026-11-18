"""Link every run to its commit and make runs reproducible."""

from __future__ import annotations

import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# Set by the launch scripts, which compute them on the host: the container has no git.
ENV_COMMIT = "RETDX_GIT_COMMIT"
ENV_DIRTY = "RETDX_GIT_DIRTY"
ENV_IMAGE = "RETDX_IMAGE_TAG"


class DirtyRepositoryError(RuntimeError):
    """Raised when a non-debug run starts from a tree with uncommitted changes."""


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool


def get_git_state(repo_dir: str | Path | None = None) -> GitState:
    """Return the current commit and dirty flag, from the environment if set, else from git."""
    if commit := os.environ.get(ENV_COMMIT):
        return GitState(commit=commit, dirty=os.environ.get(ENV_DIRTY, "true").lower() != "false")
    cwd = str(repo_dir) if repo_dir is not None else None
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()
    return GitState(commit=commit, dirty=bool(status))


def get_image_tag() -> str:
    """Return the container image tag, or a marker when running without a container."""
    return os.environ.get(ENV_IMAGE, "none")


def require_traceable(state: GitState, debug: bool) -> None:
    """Refuse non-debug runs that could not be traced back to a commit."""
    if state.dirty and not debug:
        raise DirtyRepositoryError(
            f"Uncommitted changes on top of {state.commit}. Commit them, or use debug mode."
        )


def seed_everything(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
