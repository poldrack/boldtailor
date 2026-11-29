"""Read daily Python line and test-definition counts directly from Git objects."""

import ast
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath
import subprocess
import tokenize

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def git(root, *args, input=None):
    """Run a read-only Git command without checking out a revision."""
    return subprocess.run(
        ["git", *args], cwd=root, input=input, capture_output=True, check=True
    ).stdout


def daily_commits(root, revision):
    """Select the last first-parent commit on each UTC committer date."""
    log = git(root, "log", "--first-parent", "--reverse", "--format=%H %ct", revision)
    days = {}
    for line in log.decode().splitlines():
        commit, timestamp = line.split()
        date = datetime.fromtimestamp(int(timestamp), timezone.utc).date()
        days[date] = commit
    return sorted(days.items())


def python_files(root, commit):
    """Return regular tracked Python paths and blob IDs, excluding symlinks."""
    entries = git(root, "ls-tree", "-r", "-z", commit).split(b"\0")
    files = {}
    for entry in filter(None, entries):
        metadata, path = entry.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        if mode in (b"100644", b"100755") and path.endswith(b".py"):
            files[path.decode("utf-8", errors="surrogateescape")] = oid.decode()
    return files


def read_blobs(root, oids):
    """Read each unique source blob once using Git's batch protocol."""
    payload = "".join(f"{oid}\n" for oid in sorted(oids)).encode()
    stream = BytesIO(git(root, "cat-file", "--batch", input=payload))
    sources = {}
    while header := stream.readline():
        oid, kind, size = header.split()
        raw = stream.read(int(size))
        stream.read(1)
        encoding, _ = tokenize.detect_encoding(BytesIO(raw).readline)
        sources[oid.decode()] = raw.decode(encoding)
    return sources


def count_tests(source):
    """Count top-level test functions and direct methods of Test-prefixed classes."""
    nodes = ast.parse(source).body
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    total = sum(
        isinstance(node, functions) and node.name.startswith("test_") for node in nodes
    )
    for node in nodes:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            total += sum(
                isinstance(method, functions) and method.name.startswith("test_")
                for method in node.body
            )
    return total


def is_test_file(path):
    name = PurePosixPath(path).name
    return name.startswith("test_") or name.endswith("_test.py")


def line_category(path):
    parts = PurePosixPath(path).parts
    if "tests" in parts or is_test_file(path):
        return "test_lines"
    return "package_lines" if parts[0] == "src" else "other_lines"


def snapshot_counts(files, sources, test_cache):
    counts = dict(package_lines=0, test_lines=0, other_lines=0, test_count=0)
    for path, oid in files.items():
        source = sources[oid]
        counts[line_category(path)] += len(source.splitlines())
        if is_test_file(path):
            if oid not in test_cache:
                try:
                    test_cache[oid] = count_tests(source)
                except SyntaxError as error:
                    raise ValueError(
                        f"Cannot parse historical test {path} (blob {oid})"
                    ) from error
            counts["test_count"] += test_cache[oid]
    counts["total_lines"] = sum(
        counts[key] for key in ("package_lines", "test_lines", "other_lines")
    )
    return counts


def collect_history(root, revision="HEAD"):
    """Collect daily snapshots from one branch; ignore uncommitted changes."""
    snapshots = [
        (date, commit, python_files(root, commit))
        for date, commit in daily_commits(root, revision)
    ]
    if not snapshots:
        raise ValueError("No commits found for the requested revision")
    sources = read_blobs(
        root, {oid for _, _, files in snapshots for oid in files.values()}
    )
    test_cache = {}
    rows = [
        dict(date=date, commit=commit, **snapshot_counts(files, sources, test_cache))
        for date, commit, files in snapshots
    ]
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    return frame


def plot_history(frame, destination):
    """Export two aligned time-series panels and return the figure."""
    with plt.style.context("seaborn-v0_8-whitegrid"):
        figure, axes = plt.subplots(
            2, 1, figsize=(11, 8), sharex=True, layout="constrained"
        )
        for column, label, color in (
            ("total_lines", "All Python", "#172554"),
            ("package_lines", "Package (src/)", "#0284c7"),
            ("test_lines", "Tests", "#d97706"),
            ("other_lines", "Other Python", "#7c3aed"),
        ):
            axes[0].step(
                frame["date"],
                frame[column],
                where="post",
                label=label,
                color=color,
                linewidth=2,
            )
        axes[0].set_ylabel("Python lines (including blanks/comments)")
        axes[0].legend(loc="upper left", ncols=2)
        axes[1].step(
            frame["date"],
            frame["test_count"],
            where="post",
            color="#0f766e",
            linewidth=2,
        )
        axes[1].set_ylabel("Test definitions")
        axes[1].set_xlabel(
            "Commit date (UTC) • last first-parent commit per active day"
        )
        locator = mdates.AutoDateLocator()
        axes[1].xaxis.set_major_locator(locator)
        axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        for axis in axes:
            axis.set_ylim(bottom=0)
            axis.spines[["top", "right"]].set_visible(False)
        figure.suptitle(
            "boldtailor · code and tests over time", fontsize=18, fontweight="bold"
        )
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=200, facecolor="white")
    return figure
