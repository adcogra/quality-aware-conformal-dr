"""The `_SUCCESS` marker: a run exists for the paper only if it wrote one.

A scheduler may report a job as completed even when the step inside its container failed, so
its state is not trusted. Every run writes `_SUCCESS` as its very last action, with its run id,
commit, image and the hashes of its configuration and manifest; analyses keep only runs whose
marker exists and matches.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

MARKER = "_SUCCESS"


def config_sha256(config: dict) -> str:
    """Hash of a resolved configuration, independent of key order."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def write_success(run_dir: str | Path, *, commit: str, image: str, config: dict, manifest_sha256: str,
                  extra: dict | None = None) -> Path:
    """Write the marker atomically (temporary file, then rename) and return its path.

    `extra` adds fields (e.g. the hash of the degraded evaluation set); it cannot replace the
    required ones.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    content = {
        "run_id": os.environ.get("RETDX_RUN_ID", "local"),
        "commit": commit,
        "image": image,
        "config_sha256": config_sha256(config),
        "manifest_sha256": manifest_sha256,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for key, value in (extra or {}).items():
        if key in content:
            raise ValueError(f"extra field {key} would replace a required field")
        content[key] = value
    partial = run_dir / f"{MARKER}.partial"
    partial.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    partial.replace(run_dir / MARKER)
    return run_dir / MARKER


def read_success(run_dir: str | Path) -> dict | None:
    path = Path(run_dir) / MARKER
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def is_successful(run_dir: str | Path, manifest_sha256: str | None = None) -> bool:
    """True if the marker exists, is complete and, if given, names the expected manifest."""
    content = read_success(run_dir)
    required = {"run_id", "commit", "image", "config_sha256", "manifest_sha256", "finished_at"}
    if content is None or not required <= set(content):
        return False
    return manifest_sha256 is None or content["manifest_sha256"] == manifest_sha256


def successful_runs(run_dirs, manifest_sha256: str | None = None) -> list[Path]:
    """The runs that count for the paper; the rest do not exist for any analysis."""
    return [Path(run) for run in run_dirs if is_successful(run, manifest_sha256)]
