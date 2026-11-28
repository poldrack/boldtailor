# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Repository code and tests over time
#
# This notebook exports a two-panel PNG and the underlying CSV to
# `results/repository_history/`. Run all cells from the repository root or
# this notebook's directory with the project's Python environment.
#
# **Definitions:** physical lines in tracked `.py` files, including comments,
# docstrings, and blanks. Package = `src/`; tests = files under a `tests/`
# directory or named `test_*.py` / `*_test.py`; other = remaining Python.
# Non-Python files and `.ipynb` JSON are excluded. Tracked Jupytext `.py`
# sources are included (including their Markdown comments).
#
# Tests are counted statically in `test_*.py` and `*_test.py` throughout the
# repository: top-level `test_` functions and direct `test_` methods of
# `Test`-prefixed classes. Parametrized definitions count once. This is not
# pytest's collected case count: inherited, dynamically generated, skipped,
# and collection-customized tests may differ. Historical code is never run.
#
# Each point is the last commit in first-parent traversal on an active UTC
# committer date. Merges contribute their resulting snapshot. Days without
# commits retain the previous value in the step plot. Only ancestors of the
# selected revision are included; uncommitted edits are excluded. A shallow
# clone will only show the locally available history.

# %%
from pathlib import Path
import sys

import matplotlib.pyplot as plt

ROOT = next(
    path for path in (Path.cwd(), *Path.cwd().parents) if (path / ".git").exists()
)
sys.path.insert(0, str(ROOT / "scripts"))
from code_history import collect_history, plot_history

REVISION = "HEAD"  # Change to a branch, tag, or commit to select its history.
OUTPUT = ROOT / "results" / "repository_history"
OUTPUT.mkdir(parents=True, exist_ok=True)

# %%
history = collect_history(ROOT, revision=REVISION)
history.to_csv(OUTPUT / "code_history.csv", index=False)
print(
    f"{len(history)} daily snapshots, {history.date.min().date()} through {history.date.max().date()}"
)
print(f"Final snapshot: {history.iloc[-1]['commit']}")
history.tail()

# %%
figure = plot_history(history, OUTPUT / "code_history.png")
plt.show()
print(f"Saved image: {OUTPUT / 'code_history.png'}")

# %% [markdown]
# To regenerate the local notebook from the version-controlled text source:
#
# ```bash
# uv run jupytext --to ipynb examples/repository_history/code_history.py
# ```
#
# The `.ipynb` and `results/` artifacts are local outputs, ignored by Git.
