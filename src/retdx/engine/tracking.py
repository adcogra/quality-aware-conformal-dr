"""Experiment tracking. MLflow is imported lazily so that DataLoader workers skip it."""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import DictConfig

from retdx.engine.traceability import GitState, get_image_tag


def tracking_uri(machine: DictConfig, repo_root: Path) -> str:
    """Use the machine's URI if set, otherwise a local SQLite store under its outputs."""
    if machine.get("mlflow_uri"):
        return str(machine.mlflow_uri)
    output_root = repo_root / machine.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(output_root / 'mlflow.db').as_posix()}"


def allow_file_store(uri: str) -> None:
    """Opt in to MLflow's file store, which recent versions refuse by default.

    Parallel jobs on a shared output folder need it: they would lock a shared SQLite database.
    """
    if uri.startswith("file:"):
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"


def start_tracking(machine: DictConfig, repo_root: Path, experiment: str, state: GitState):
    """Start an MLflow run tagged with its commit, image and machine, and return it."""
    import mlflow

    uri = tracking_uri(machine, repo_root)
    allow_file_store(uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    run = mlflow.start_run()
    mlflow.set_tags(
        {
            "git_commit": state.commit,
            "git_dirty": str(state.dirty),
            "image_tag": get_image_tag(),
            "run_id": os.environ.get("RETDX_RUN_ID", "local"),
            "machine": machine.name,
        }
    )
    return run
