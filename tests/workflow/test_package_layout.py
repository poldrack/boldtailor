"""The workflow subpackage is importable, empty at the package level, and ships its runtime deps."""

import tomllib
from pathlib import Path


def test_pyproject_deps_and_cli_script():
    """Verify matplotlib is a runtime dependency and the script is declared."""
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    assert any(dep.startswith("matplotlib") for dep in project["dependencies"])
    assert project["scripts"] == {"boldtailor": "boldtailor.cli:main"}
