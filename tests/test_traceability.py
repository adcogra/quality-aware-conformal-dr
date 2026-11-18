"""Tests for run traceability and seeding."""

import pytest
import torch

from retdx.engine.traceability import (
    DirtyRepositoryError,
    GitState,
    get_git_state,
    require_traceable,
    seed_everything,
)


def test_dirty_tree_is_refused_outside_debug():
    with pytest.raises(DirtyRepositoryError):
        require_traceable(GitState(commit="abc", dirty=True), debug=False)


def test_dirty_tree_is_allowed_in_debug():
    require_traceable(GitState(commit="abc", dirty=True), debug=True)


def test_clean_tree_is_allowed_outside_debug():
    require_traceable(GitState(commit="abc", dirty=False), debug=False)


def test_environment_overrides_git(monkeypatch):
    """Containers have no git: the launch script passes the state in."""
    monkeypatch.setenv("RETDX_GIT_COMMIT", "abc123")
    monkeypatch.setenv("RETDX_GIT_DIRTY", "false")
    assert get_git_state("/does/not/exist") == GitState(commit="abc123", dirty=False)


def test_missing_dirty_flag_is_treated_as_dirty(monkeypatch):
    monkeypatch.setenv("RETDX_GIT_COMMIT", "abc123")
    monkeypatch.delenv("RETDX_GIT_DIRTY", raising=False)
    assert get_git_state().dirty


def test_file_store_accepts_runs(tmp_path, monkeypatch):
    """Shared output folders use a file store: fail here if this MLflow version refuses it."""
    import mlflow

    from retdx.engine.tracking import allow_file_store

    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    uri = f"file:{tmp_path.as_posix()}/mlruns"
    allow_file_store(uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # restored after the test
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("store_check")
    with mlflow.start_run() as run:
        mlflow.log_metric("value", 1.0)
    assert mlflow.get_run(run.info.run_id).data.metrics["value"] == 1.0


def test_seeding_is_reproducible():
    seed_everything(123)
    first = torch.rand(4)
    seed_everything(123)
    assert torch.equal(first, torch.rand(4))
