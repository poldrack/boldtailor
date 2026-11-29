# ΔR² difference surface figure — design

Date: 2026-11-29. Size: small change.

## Intent

Show, per cortical vertex, how much task ΔR² (full minus confound-only R²) the
optimized HRF gains over the canonical HRF. The existing GLM comparison figure
shows this only as a histogram; the existing surface figures show each model's
ΔR² separately, which makes the spatial pattern of the gain hard to read.

## Goals

- One new surface figure, `DeltaR2DifferenceSurface`, with one row per
  canonical/optimized model pair: the GLM pair first, then each beta-series pair
  present in `beta_models` (TrialOLS, and TrialRidge, TrialRidgeCV or
  TrialFractionalCV when fitted). Each row is optimized ΔR² minus canonical ΔR².
- A shared symmetric red–blue color scale across rows, spanning the largest
  finite absolute difference, labeled "Optimized − canonical task ΔR²".
- The figure appears in the notebook, is saved as
  `desc-DeltaR2DifferenceSurface_plot.png`, and is embedded in the HTML report's
  GLM section after `GLMR2Surface`.

## Non-goals

- No change to any estimate, color scale, or layout of existing figures.
- No significance threshold; the map is descriptive like the other surfaces.

## Anti-goals

- Silently dropping a pair when one side is missing. A pair is rendered only when
  both models exist; the missing side is never zero-filled.
- Mixing one-sided and signed scales in one figure.

## Constraints

- Surface rendering stays optional and follows the existing mesh discovery and
  skip-with-note behavior.
- Vertex identity and NaN handling follow `surface_figure` unchanged.
- Tests first (RED–GREEN), `uv run` for every command, pytest functions with
  one-sentence docstrings.

## Approaches considered

1. GLM pair only, one row. Simplest, mirrors the GLM comparison histogram, but
   leaves the beta-series gain invisible on the surface.
2. GLM pair plus every beta-series pair, one figure, shared scale. Chosen by the
   user: it answers the same question for each estimator at once.
3. Extra rows inside the existing `GLMR2Surface`/`BetaR2Surface` figures.
   Rejected: those figures use one-sided scales, so a signed difference row
   would need its own colorbar and break the shared-scale contract.

## Decisions

- `surface_figure` gains a `delta_r2_difference` statistic. Its color scale is
  symmetric about zero with the limit set by the maximum finite |difference|
  (falling back to 1.0 when nothing is finite), colormap `RdBu_r`.
- Pairing lives in one small helper in `boldtailor.workflow.surfaces`
  (`delta_r2_differences(glms, beta_models)`) that returns an ordered dict of
  row label → difference array. Row labels name the estimator ("GLM",
  "trial OLS", "trial ridge", ...), reusing the existing suffix spellings.
- Both the notebook (`examples/bids_workflow/nsd_workflow.py`, synced to the
  `.ipynb` with jupytext) and the CLI runner (`boldtailor.workflow.run`) add the
  figure, since they share `report.py` and the figure list there is the single
  place that controls report placement. My call: keeping the CLI report in sync
  avoids a report section that names a figure the CLI never produces.
- `report.py` places `DeltaR2DifferenceSurface` after `GLMR2Surface` in the
  GLM section. README's figure list and surface-figure prose gain one sentence.

## Left to the builder

- Exact label wording inside the existing `_label` helper.
- Whether the GLM difference is computed from `GlmFit.r2[2]` directly in the
  helper or passed in pre-extracted; keep the helper short either way.
