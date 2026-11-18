"""Package-level checks for retdeg."""

import ast
import sys
from pathlib import Path

import retdeg

ALLOWED_IMPORTS = {"torch", "numpy", "PIL", "yaml", "retdeg"}


def test_version_is_exposed():
    assert retdeg.__version__


def test_only_declared_dependencies_are_imported():
    """retdeg must stay reusable: no project code, no simulator."""
    source_dir = Path(retdeg.__file__).parent
    imported = set()
    for path in source_dir.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
    third_party = imported - set(sys.stdlib_module_names)
    assert third_party <= ALLOWED_IMPORTS, third_party - ALLOWED_IMPORTS
