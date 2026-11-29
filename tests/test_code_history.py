"""Historical repository metrics use committed snapshots, not the working tree."""

import importlib.util
import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/code_history.py"


def git(root, *args, date=None):
    env = dict(os.environ)
    if date:
        env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    return subprocess.run(
        ["git", *args], cwd=root, env=env, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def history_repo(tmp_path):
    git(tmp_path, "init")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "History test")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src/app.py").write_text("# comment\n\nx = 1\n")
    (tmp_path / "tests/test_app.py").write_text(
        "def test_one():\n    pass\n\nclass TestExample:\n    def test_two(self):\n        pass\n"
    )
    (tmp_path / "README.md").write_text("Not Python\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "initial", date="2026-01-01T09:00:00Z")
    (tmp_path / "src/app.py").write_text("x = 1\ny = 2")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "same day", date="2026-01-01T10:00:00Z")
    (tmp_path / "tests/test_app.py").unlink()
    (tmp_path / "example.py").write_text("print(1)\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-m", "delete tests", date="2026-01-03T10:00:00Z")
    (tmp_path / "src/app.py").write_text("uncommitted\n" * 20)
    return tmp_path


def load_metrics():
    assert SCRIPT.exists(), "Git history metrics implementation is missing"
    spec = importlib.util.spec_from_file_location("code_history", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_daily_snapshots_count_lines_and_test_definitions(history_repo):
    """Keep the last commit per UTC day and honor deletions and dirty worktrees."""
    metrics = load_metrics().collect_history(history_repo)
    assert metrics["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-01-01",
        "2026-01-03",
    ]
    assert metrics["package_lines"].tolist() == [2, 2]
    assert metrics["test_lines"].tolist() == [6, 0]
    assert metrics["other_lines"].tolist() == [0, 1]
    assert metrics["total_lines"].tolist() == [8, 3]
    assert metrics["test_count"].tolist() == [2, 0]
    assert git(history_repo, "status", "--porcelain").strip() == "M src/app.py"


def test_test_count_uses_definitions_not_parameter_cases():
    """Count async functions and Test-class methods without counting nested helpers."""
    module = load_metrics()
    source = """@pytest.mark.parametrize('x', [1, 2])
def test_parameterized(x):
    def test_nested():
        pass
async def test_async():
    pass
class TestExample:
    def test_method(self):
        pass
class Helper:
    def test_not_collected(self):
        pass
"""
    assert module.count_tests(source) == 3


def test_plot_exports_both_metrics(history_repo, tmp_path):
    """Export a nonempty figure with separate line-count and test-count panels."""
    module = load_metrics()
    frame = module.collect_history(history_repo)
    destination = tmp_path / "history.png"
    figure = module.plot_history(frame, destination)
    assert len(figure.axes) == 2
    assert "test" in figure.axes[1].get_ylabel().lower()
    assert destination.read_bytes().startswith(b"\x89PNG")
