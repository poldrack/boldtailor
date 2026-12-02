# ΔR² Difference Surface Figure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a cortical surface figure showing optimized-minus-canonical task ΔR² for the GLM pair and every fitted beta-series pair, in the notebook, the CLI runner, and the HTML report.

**Architecture:** `boldtailor.workflow.surfaces` gains a pairing helper that turns a `{model_name: ΔR² array}` mapping into `{estimator label: optimized − canonical}` rows, and a signed `delta_r2_difference` color scale for `surface_figure`. The notebook and `boldtailor.workflow.run` each add one panel tuple that calls the helper; `report.py` names the figure in the GLM section.

**Tech Stack:** numpy, matplotlib, nilearn `plot_surf`, pytest, jupytext.

**Spec:** `docs/superpowers/specs/2026-11-29-delta-r2-difference-surface-design.md`

## Global Constraints

- Every command runs through `uv run`.
- Tests are written and run RED before implementation; each test has a one- or two-sentence docstring.
- Existing figures, color scales, and estimates do not change.
- Figure name is exactly `DeltaR2DifferenceSurface`; saved PNG is `desc-DeltaR2DifferenceSurface_plot.png`.
- Colorbar label is exactly `Optimized − canonical task ΔR²` (U+2212 minus, superscript two, as in existing labels).
- A pair is rendered only when both `Canonical<suffix>` and `Optimized<suffix>` exist; nothing is zero-filled.

## Review Focus

- A vertex finite in one model and NaN in the other: the difference must be NaN, so the triangle renders gray (Task 1 test).
- Only one side of a pair fitted (for example `OptimizedTrialRidge` without a canonical ridge): that estimator is dropped, not drawn against zeros (Task 1 test).
- All differences NaN: the scale falls back to ±1 and rendering emits no warnings (Task 1 test).
- A notebook run with `glms` but no `beta_models` surface meshes: the figure still renders the GLM row alone (Task 3 CLI test covers the helper with the GLM pair only; the notebook always has both).
- Volumetric grayordinates with extreme values must not widen the symmetric scale (Task 1 test puts ±999 at the volume index).

---

### Task 1: Pairing helper and signed color scale in `surfaces.py`

**Files:**
- Modify: `src/boldtailor/workflow/surfaces.py` (`_color_scale` at lines 66-99, `_label` at 101-113; add a public helper above `surface_figure`)
- Test: `tests/workflow/test_surfaces.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `delta_r2_differences(delta_r2: dict[str, np.ndarray]) -> dict[str, np.ndarray]`. Keys of the input are model names such as `CanonicalGLM`, `OptimizedTrialOLS`. Output keys are the shared suffixes (`GLM`, `TrialOLS`, `TrialRidge`, `TrialRidgeCV`, `TrialFractionalCV`) in first-seen order of the canonical model; each value is `optimized - canonical` as a new float array with NaN wherever either side is non-finite. Suffixes present on only one side are omitted. Empty input returns `{}`.
- Produces: `surface_figure(..., statistic="delta_r2_difference")` with a symmetric `RdBu_r` scale `(-m, m)` where `m` is the maximum finite absolute cortical value, or `1.0` when there is none; colorbar label `Optimized − canonical task ΔR²`. Row labels for bare suffix names render as `GLM`, `trial OLS`, `trial ridge`, `trial alpha CV`, `trial fractional CV` (same spellings `_label` already uses after the prefix).

- [ ] **Step 1: Write the failing tests**

Append to `tests/workflow/test_surfaces.py` (the file's `cortical_axis` fixture has 8 grayordinates; index 3 is volumetric):

```python
def test_delta_r2_differences_pairs_models_by_estimator_suffix():
    """Pair canonical with optimized ΔR² per estimator, keep NaN, and drop unpaired models."""
    nan = np.nan
    maps = {
        "CanonicalGLM": np.array([0.1, 0.2, nan, 0.0, 0.3]),
        "OptimizedGLM": np.array([0.3, 0.1, 0.5, nan, 0.3]),
        "OptimizedTrialRidge": np.array([0.9, 0.9, 0.9, 0.9, 0.9]),
        "CanonicalTrialOLS": np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        "OptimizedTrialOLS": np.array([0.2, -0.1, 0.0, 0.0, 0.0]),
    }
    result = surfaces().delta_r2_differences(maps)
    assert list(result) == ["GLM", "TrialOLS"]
    np.testing.assert_allclose(result["GLM"], [0.2, -0.1, nan, nan, 0.0])
    np.testing.assert_allclose(result["TrialOLS"], [0.2, -0.1, 0.0, 0.0, 0.0])
    assert surfaces().delta_r2_differences({}) == {}
    np.testing.assert_allclose(maps["CanonicalGLM"], [0.1, 0.2, nan, 0.0, 0.3])


def test_delta_r2_difference_scale_is_symmetric_and_ignores_volume(
    cortical_axis, surface_files
):
    """Use a shared ±max|Δ| red–blue scale from cortical values only, with estimator row labels."""
    _, meshes = surface_files
    maps = {
        "GLM": np.array([0.1, -0.35, np.nan, 999, 0.2, 0, -0.1, 0.05]),
        "TrialOLS": np.array([0.0, 0.1, 0.1, -999, -0.2, 0, 0.3, np.nan]),
    }
    fig = surfaces().surface_figure(
        maps, cortical_axis, meshes, statistic="delta_r2_difference"
    )
    try:
        assert len([a for a in fig.axes if a.name == "3d"]) == 8
        np.testing.assert_allclose(fig.axes[-1].get_ylim(), [-0.35, 0.35])
        assert fig.axes[-1].get_ylabel() == "Optimized − canonical task ΔR²"
        assert fig.axes[0].texts[0].get_text() == "GLM"
        assert fig.axes[4].texts[0].get_text() == "trial OLS"
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_all_nan_delta_r2_difference_falls_back_to_unit_scale(
    cortical_axis, surface_files
):
    """Render an all-NaN difference map on a ±1 scale without warnings."""
    _, meshes = surface_files
    fig = surfaces().surface_figure(
        {"GLM": np.full(8, np.nan)},
        cortical_axis,
        meshes,
        statistic="delta_r2_difference",
    )
    try:
        np.testing.assert_allclose(fig.axes[-1].get_ylim(), [-1, 1])
        fig.canvas.draw()
    finally:
        plt.close(fig)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/workflow/test_surfaces.py -q -W error`
Expected: 3 failures. First with `AttributeError: ... has no attribute 'delta_r2_differences'`, the other two with `ValueError: statistic must be r2, delta_r2, rt, t, or peak_time`.

- [ ] **Step 3: Commit the failing tests**

```bash
git add tests/workflow/test_surfaces.py
git commit -m "test: pair canonical and optimized ΔR² maps and add a signed difference surface scale"
```

- [ ] **Step 4: Implement in `src/boldtailor/workflow/surfaces.py`**

Add `delta_r2_differences(delta_r2)` as described in Interfaces; iterate names starting with `Canonical`, look up `Optimized` + suffix, and compute the difference with `np.where(np.isfinite(a) & np.isfinite(b), b - a, np.nan)` so neither input is mutated. Extend `_color_scale`: add `"delta_r2_difference"` to the allowed set and return `(-limit, limit), "RdBu_r", "Optimized − canonical task ΔR²"` with the same limit rule as `rt`. Extend `_label` so a name with no `Canonical`/`Optimized` prefix is looked up in the same suffix dictionary (hoist that dictionary to a module constant so it is written once). Update the `surface_figure` docstring with one line on the new statistic.

- [ ] **Step 5: Run the module tests to verify they pass**

Run: `uv run pytest tests/workflow/test_surfaces.py -q -W error`
Expected: all pass, including the pre-existing tests.

- [ ] **Step 6: Commit**

```bash
git add src/boldtailor/workflow/surfaces.py
git commit -m "feat: pair canonical and optimized ΔR² maps and add a signed difference surface scale"
```

---

### Task 2: Report placement

**Files:**
- Modify: `src/boldtailor/workflow/report.py:316` (the `"glms"` figure tuple)
- Test: `tests/workflow/test_report.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: the GLM section embeds `DeltaR2DifferenceSurface` immediately after `GLMR2Surface`.

- [ ] **Step 1: Write the failing test**

Append to `tests/workflow/test_report.py`, reusing its `_render` and `_png` helpers:

```python
def test_delta_r2_difference_surface_is_embedded_in_the_glm_section(bids_settings):
    """Place the ΔR² difference surface after the GLM R² surface inside the GLM section."""
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    png = _png(fig)
    plt.close(fig)
    html = _render(
        bids_settings,
        figures={"DeltaR2DifferenceSurface": png, "GLMR2Surface": png},
    )
    glm_start, next_section = html.index('id="glms"'), html.index('id="reliability"')
    r2 = html.index("<h3>GLMR2Surface</h3>")
    difference = html.index("<h3>DeltaR2DifferenceSurface</h3>")
    assert glm_start < r2 < difference < next_section
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/workflow/test_report.py -q -W error -k delta_r2_difference`
Expected: FAIL with `ValueError: substring not found` on the `DeltaR2DifferenceSurface` heading.

- [ ] **Step 3: Commit the failing test**

```bash
git add tests/workflow/test_report.py
git commit -m "test: embed the ΔR² difference surface in the report's GLM section"
```

- [ ] **Step 4: Add the name to the `"glms"` figure tuple in `report.py`**

Change `("GLMComparison", "GLMR2Surface")` to `("GLMComparison", "GLMR2Surface", "DeltaR2DifferenceSurface")`.

- [ ] **Step 5: Run the report tests to verify they pass**

Run: `uv run pytest tests/workflow/test_report.py -q -W error`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/boldtailor/workflow/report.py
git commit -m "feat: embed the ΔR² difference surface in the report's GLM section"
```

---

### Task 3: CLI runner panel

**Files:**
- Modify: `src/boldtailor/workflow/run.py:343-351` (`_surface_maps`)
- Test: `tests/workflow/test_run.py`

**Interfaces:**
- Consumes: `surfaces.delta_r2_differences` from Task 1. In `run.py`, `glms[name]["r2"]` and `models[name].fit["r2"]` are arrays whose row 2 is ΔR².
- Produces: `_surface_maps` yields `("DeltaR2DifferenceSurface", <rows>, "delta_r2_difference")` as its second entry, after `GLMR2Surface`, where `<rows>` is the helper's output over the GLM and beta-model ΔR² rows together.

- [ ] **Step 1: Write the failing test**

Append to `tests/workflow/test_run.py` (it already imports `run as workflow_run`; add `import numpy as np` and `from types import SimpleNamespace` at the top):

```python
def test_surface_maps_include_delta_r2_differences_for_every_fitted_pair():
    """List the signed ΔR² difference panel after GLM R², pairing GLM and beta-series models."""
    r2 = lambda delta: np.array([[0.5, 0.5], [0.4, 0.4], delta])  # noqa: E731
    glms = {
        "CanonicalGLM": {"r2": r2([0.1, 0.2])},
        "OptimizedGLM": {"r2": r2([0.3, 0.1])},
    }
    models = {
        "CanonicalTrialOLS": SimpleNamespace(fit={"r2": r2([0.0, 0.0]), "rt": None}),
        "OptimizedTrialOLS": SimpleNamespace(fit={"r2": r2([0.2, -0.1]), "rt": None}),
        "OptimizedTrialRidge": SimpleNamespace(fit={"r2": r2([0.9, 0.9]), "rt": None}),
    }
    panels = workflow_run._surface_maps(glms, models, None)
    assert [name for name, _, _ in panels][:2] == ["GLMR2Surface", "DeltaR2DifferenceSurface"]
    name, rows, statistic = panels[1]
    assert statistic == "delta_r2_difference"
    assert list(rows) == ["GLM", "TrialOLS"]
    np.testing.assert_allclose(rows["GLM"], [0.2, -0.1])
    np.testing.assert_allclose(rows["TrialOLS"], [0.2, -0.1])
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/workflow/test_run.py -q -W error -k delta_r2_differences`
Expected: FAIL on the panel-name assertion (`['GLMR2Surface', 'BetaR2Surface'] != [...]`).

- [ ] **Step 3: Commit the failing test**

```bash
git add tests/workflow/test_run.py
git commit -m "test: add the ΔR² difference surface panel to the CLI surface maps"
```

- [ ] **Step 4: Extend `_surface_maps` in `run.py`**

Build `delta_r2 = {**{k: v["r2"][2] for k, v in glms.items()}, **{k: m.fit["r2"][2] for k, m in models.items()}}` and insert `("DeltaR2DifferenceSurface", surfaces.delta_r2_differences(delta_r2), "delta_r2_difference")` after the `GLMR2Surface` entry. Keep the function under ten statements; a two-line helper for `delta_r2` is fine.

- [ ] **Step 5: Run the runner tests to verify they pass**

Run: `uv run pytest tests/workflow/test_run.py -q -W error`
Expected: all pass. The existing `test_surfaces_are_looked_up_only_when_requested` must still pass because `session.meshes is None` short-circuits before `_surface_maps`.

- [ ] **Step 6: Commit**

```bash
git add src/boldtailor/workflow/run.py
git commit -m "feat: add the ΔR² difference surface panel to the CLI surface maps"
```

---

### Task 4: Notebook panel, README, and notebook execution test

**Files:**
- Modify: `examples/bids_workflow/nsd_workflow.py:624-651` (the `surface_panels` tuple), then regenerate `examples/bids_workflow/nsd_workflow.ipynb` (gitignored) with jupytext
- Modify: `examples/bids_workflow/README.md:254-284` ("Cortical surface figures")
- Test: `examples/bids_workflow/test_nsd_notebooks.py:400`

**Interfaces:**
- Consumes: `surfaces.delta_r2_differences` from Task 1; in the notebook, `glms[name].r2[2]` and `beta_models[name].fit.r2[2]` are the ΔR² rows. Report placement from Task 2 is what makes the PNG appear in the HTML.
- Produces: `figures["DeltaR2DifferenceSurface"]`, saved and embedded by the unchanged `outputs.workflow_artifacts` / `render_report` path.

- [ ] **Step 1: Extend the failing notebook test**

In `examples/bids_workflow/test_nsd_notebooks.py:400`, add `"DeltaR2DifferenceSurface"` to the tuple of required `desc-<name>_plot.png` files:

```python
    for name in (
        "HRFCurveReliability",
        "GLMR2Surface",
        "DeltaR2DifferenceSurface",
        "BetaR2Surface",
        "RTSurface",
    ):
        assert any(f"desc-{name}_plot.png" in p.name for p in plots)
```

- [ ] **Step 2: Run the notebook test to verify it fails**

Run: `MPLBACKEND=Agg uv run pytest "examples/bids_workflow/test_nsd_notebooks.py::test_workflow_notebook_runs_the_package_workflow_and_shows_its_outputs" --run-notebooks -q -W error`
Expected: FAIL at the `DeltaR2DifferenceSurface` PNG assertion after the notebook executes.

- [ ] **Step 3: Commit the failing test**

```bash
git add examples/bids_workflow/test_nsd_notebooks.py
git commit -m "test: require the ΔR² difference surface PNG from the workflow notebook"
```

- [ ] **Step 4: Add the panel to `nsd_workflow.py`**

Insert, directly after the `GLMR2Surface` tuple inside `surface_panels`:

```python
        (
            "DeltaR2DifferenceSurface",
            surfaces.delta_r2_differences(
                {
                    **{name: fit.r2[2] for name, fit in glms.items()},
                    **{name: model.fit.r2[2] for name, model in beta_models.items()},
                }
            ),
            "delta_r2_difference",
        ),
```

Extend the markdown cell above the surface block (line 605-608) by one sentence saying the difference figure shows optimized minus canonical task ΔR² per estimator on a shared signed scale. Then regenerate the notebook: `uv run jupytext --to ipynb examples/bids_workflow/nsd_workflow.py`.

- [ ] **Step 5: Update the README**

In `examples/bids_workflow/README.md` "Cortical surface figures": after the sentence ending "beta-series models, plus signed beta–RT correlations across all runs." add one sentence: the notebook also shows optimized minus canonical task ΔR² for the GLM pair and each fitted beta-series estimator on a shared symmetric red–blue scale. In the file list sentence add `` `desc-DeltaR2DifferenceSurface_plot.png` `` after `desc-GLMR2Surface_plot.png`.

- [ ] **Step 6: Run the notebook test to verify it passes**

Run: the same command as Step 2.
Expected: PASS.

- [ ] **Step 7: Run the targeted and integration suites**

Run: `uv run pytest tests/workflow/test_surfaces.py tests/workflow/test_report.py tests/workflow/test_run.py -q -W error && uv run pytest -m integration -q -W error`
Expected: all pass.

- [ ] **Step 8: Commit**

```bash
git add examples/bids_workflow/nsd_workflow.py examples/bids_workflow/README.md
git commit -m "feat: show optimized minus canonical task ΔR² on the cortical surface in the NSD workflow"
```
