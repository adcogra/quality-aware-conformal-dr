"""Every shell script in the repository fails loudly.

A pipeline without pipefail can hide a failing step behind `tail`: every tracked .sh must start
with `set -euo pipefail`.
"""

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def tracked_shell_scripts() -> list[Path]:
    try:
        listed = subprocess.run(["git", "ls-files", "*.sh"], cwd=REPO, capture_output=True, text=True, check=True).stdout
        return [REPO / line for line in listed.splitlines() if line]
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Inside the container there is no git: every script lives under these folders.
        return sorted(path for folder in ("jobs", "scripts", "docker") for path in (REPO / folder).rglob("*.sh"))


def test_every_shell_script_sets_pipefail():
    scripts = tracked_shell_scripts()
    assert scripts, "no shell scripts found"
    missing = []
    for script in scripts:
        lines = [line.strip() for line in script.read_text(encoding="utf-8").splitlines()]
        code = [line for line in lines if line and not line.startswith("#")]
        if not code or code[0] != "set -euo pipefail":
            missing.append(str(script.relative_to(REPO)))
    assert not missing, f"scripts without 'set -euo pipefail' as their first command: {missing}"
