# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NSD: HRF stability and beta-series changes across sessions
#
# This notebook combines **sub-07, sessions 10–19**. It asks:
#
# 1. How similar are the selected **full HRF curves at the same grayordinate** across sessions?
# 2. How does HRF optimization change mean trial beta, descriptive task t,
#    task-added BOLD ΔR², and within-run beta–RT associations at that grayordinate?
#
# Every session uses the task model named by `rt_model`, with the labels of Mumford
# et al. (2024). This notebook uses **ConsDurRTDur**: a fixed-duration **task**
# regressor per presentation, an RT-duration regressor **response_time_duration**
# (unit-height events at the same onsets lasting each trial's RT), and reference-coded
# **trial_type**. The same model selects HRFs and fits both GLMs in each session.
#
# Completed session results are reused. **Missing sessions are fitted automatically**
# by running the package workflow (`boldtailor.workflow.run.run_workflow`) for each session. With the
# default 533-HRF library and fractional CV, this can be a long computation. Each completed
# session is saved before the next starts; reruns resume from those outputs.
# Set `fit_missing=False` for a strictly read-only session-loading pass.
#

# %% [markdown]
# ## 1. Configuration
#
# Set `NSD_BIDS_ROOT` in the environment, or define
# `NSD_MULTI_CONFIG = {"bids_root": "/path/to/NSD/BIDS"}` before this cell.
# `output_root` (default: the workflow's `derivatives/boldtailor_hrf-..._ridge-...`
# directory for these settings) locates the existing single-session derivatives and receives aggregate
# outputs under `sub-07/func/`. Change `sessions` to select a different set.
#
# `rt_model` chooses how response time enters the task model: `"ConsDurRTDur"` (RT
# duration, used here), `"ConsDurRTMod"` (RT amplitude modulation), or `None` to inherit
# the model of the existing sessions. `"ConsDurNoRT"` has no RT effect to compare and
# is not supported by this notebook.
#
# `analysis_config` forwards optional fitting settings (for example `n_jobs`,
# `block_size`, `hrf_n_samples`, `ridge_mode`, or `max_grayordinates`). Scientific
# settings inherit from the first existing session; without one, the single-session
# workflow defaults apply. Conflicting settings stop before fitting: sessions saved
# with another RT model (or before `rt_model` existed) are not refitted or mixed in,
# so give this analysis its own `output_root` when such results already exist.
# Default comparisons are OLS and fractional CV; use `estimators=["OLS"]` for OLS only.
#
# `min_task_delta_r2` restricts every cross-session summary to estimates with a
# minimal task response. At each grayordinate, a session counts only where its
# **optimized-HRF GLM task ΔR²** (full minus confound-only R²) exceeds the threshold
# (default 0.025); elsewhere the selected HRF is fitted to noise. Set `None` to keep
# every session. Because the optimized model's own fit selects the estimates,
# optimized-minus-canonical changes below are favorable to the optimized model.
#

# %%
from pathlib import Path
import sys

repo = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/boldtailor").is_dir()
)
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from examples.bids_workflow.nsd_settings import nsd_paths, nsd_settings
from examples.bids_workflow.multisession_workflow import (
    ensure_session_outputs,
    resolve_paths,
)
from examples.bids_workflow.multisession_inputs import load_sessions
from examples.bids_workflow.multisession_analysis import analyze_sessions
from examples.bids_workflow.multisession_outputs import (
    beta_summary_table,
    save_multisession,
)
from examples.bids_workflow.multisession_plots import (
    METRIC_LABELS,
    beta_change_figure,
    comparison_surface,
    choose_grayordinate,
    grayordinate_hrf_figure,
    grayordinate_beta_figure,
    glm_effect_figures,
    peak_time_surface,
)
from examples.bids_workflow.session_hrf_plots import agreement_figure
from examples.bids_workflow.cortical_labels import (
    PREFRONTAL,
    fslr_aparc_labels,
    white_meshes,
)
from boldtailor.workflow.surfaces import find_surface_meshes

config = dict(
    subject="sub-07",
    sessions=[f"ses-nsd{i}" for i in range(10, 20)],
    estimators=["OLS", "FractionalCV"],
    # RT model of every session: "ConsDurRTDur", "ConsDurRTMod", or None to inherit
    rt_model="ConsDurRTDur",
    fit_missing=True,
    analysis_config={},
    surface_maps=True,
    surface_meshes=None,
    min_task_delta_r2=0.025,
    freesurfer_root=None,
    prefrontal_grayordinate=None,
    grayordinate=None,
    save_results=True,
)
config.update(globals().get("NSD_MULTI_CONFIG", {}))
requested = {} if config["rt_model"] is None else {"rt_model": config["rt_model"]}
fit_config = resolve_paths(
    {
        **requested,
        **config["analysis_config"],
        **nsd_paths(config),
        "subject": config["subject"],
    },
    config["sessions"],
)
config.update(
    {
        k: fit_config[k]
        for k in ("bids_root", "fmriprep_root", "output_root")
        if k in fit_config
    }
)
output = Path(config["output_root"])
figures = {}


# %% [markdown]
# ## 2. Prepare or reuse each session
#
# Sessions run sequentially; fitting uses the single-session workflow's workers.
# Existing complete results are not refitted. Missing or incomplete session results
# are regenerated by `run_workflow` with `existing_results="overwrite"`, replacing that
# session's outputs in one publication.
# Summary loading uses compact maps, not all sessions' trial-beta arrays at once.
#

# %%
status = ensure_session_outputs(
    fit_config,
    config["sessions"],
    estimators=config["estimators"],
    fit_missing=config["fit_missing"],
)
display(status)
loaded = load_sessions(
    output, config["subject"], config["sessions"], estimators=config["estimators"]
)
result = analyze_sessions(loaded, min_task_delta_r2=config["min_task_delta_r2"])
brain = loaded["brain"]
prep = nsd_settings(fit_config, session=config["sessions"][0]).fmriprep_dir
meshes = (
    find_surface_meshes(prep, config["subject"], paths=config["surface_meshes"])
    if config["surface_maps"]
    else None
)
print(f"{len(loaded['sessions'])} sessions; {len(brain):,} grayordinates")
passing = result["task_response"]["passing_sessions"]
print(
    f"Task delta R2 > {config['min_task_delta_r2']}: "
    f"{(passing >= 1).mean():.1%} of grayordinates in at least one session, "
    f"{(passing >= 2).mean():.1%} in at least two"
)


# %% [markdown]
# ## 3. Full-HRF consistency across sessions
#
# For **each grayordinate**, correlate the full selected HRF curves across time for
# all unordered session pairs. Curves use the same stored time grid, including tails;
# there is no peak alignment. Correlation measures shape agreement, not amplitude.
# All sessions must have the same exact HRF library and spatial axis.
#
# The baseline is each session's correlation with the canonical HRF. Similarity to
# that shared baseline can explain high between-session correlations. The plots show
# matched pairwise comparisons and their difference from this baseline. Session pairs
# share observations: these are descriptive summaries, not independent replicates.
#
# The cortical map shows **Δr = between-session r − matched canonical baseline r**,
# averaged over valid session pairs at each grayordinate. Each pair's baseline is the
# mean of its two session-to-canonical correlations. The diverging scale is centered
# on zero: positive values indicate greater cross-session shape agreement than the
# canonical baseline, while negative values indicate less. This measures HRF shape
# consistency, not improvement in BOLD prediction.
#

# %%
hrf = result["hrf"]
figures["HRFAgreement"] = agreement_figure(hrf)
display(figures["HRFAgreement"])
plt.close(figures["HRFAgreement"])
display(
    pd.DataFrame(
        {
            "pair": hrf["pair_names"],
            "valid_grayordinates": np.isfinite(hrf["pairwise"]).sum(axis=1),
        }
    )
)
if meshes is not None:
    figures["HRFSurface"] = comparison_surface(
        {"HRF Δr": hrf["summary"][2]},
        brain,
        meshes,
        label="Δr: between-session − canonical baseline",
        title="Full-HRF shape agreement above canonical baseline",
    )
    figures["HRFSurface"].axes[-1].yaxis.set_label_position("left")
    display(figures["HRFSurface"])


# %% [markdown]
# ## 3a. Mean HRF time-to-peak across sessions
#
# At each grayordinate, average the **time-to-peak of the selected HRF in each
# session**, in seconds. Peak time is the time of the maximum of the full stored
# HRF curve on the library's 0.1-second grid, including any onset delay. It is not
# the response-delay parameter or the peak time of an averaged HRF curve.
#
# Valid sessions receive equal weight, including sessions selecting the canonical
# HRF. Missing selections are omitted; a location with one valid session shows
# that session's peak time, and locations with no estimates remain gray. The
# sequential color scale covers finite cortical values. The saved
# `desc-multisessionHRF_stat-peaktime.dscalar.nii` contains mean peak time and
# contributing-session count for every grayordinate.
#

# %%
if meshes is not None:
    figures["HRFPeakTime"] = peak_time_surface(result, brain, meshes)
    display(figures["HRFPeakTime"])
else:
    print(
        "Cortical surfaces unavailable; mean peak times and counts will still be saved."
    )


# %% [markdown]
# ## 3b. Mean task response and RT effect across sessions
#
# These conventional GLM coefficient maps show the **mean task response** and the
# **mean RT effect**, separately from the single-trial beta summaries below.
# Each figure shows canonical-HRF, optimized-HRF, and **optimized − canonical**
# maps on a shared, zero-centered color scale.
#
# Under ConsDurRTDur the RT effect is the **RT-duration response**: the coefficient
# of `response_time_duration`, in native signal units for an event of the reference
# duration, like the task coefficient (both are scaled by time on task). The task
# coefficient is the fixed-duration response on trial_type 0 trials beyond what the
# RT-duration regressor explains, with the missing-RT indicator zero in runs that
# include it. Under ConsDurRTMod the RT effect is instead the slope of the
# uncentered `response_time` modulator, in native signal units per second, and the
# task coefficient is the response at zero RT modulation. The figure and its saved
# map are named for the regressor that was fitted.
#
# At each grayordinate, each effect uses the same sessions with finite values for
# both models, weighted equally, and requires at least two matched sessions.
# The delta is the mean within-session coefficient difference. Missing locations
# remain gray.
#
# These are unthresholded effect estimates, not significance maps. Positive deltas
# mean a more positive coefficient, not necessarily a stronger effect or better
# prediction. Native signal scaling can differ between sessions. Maps and valid
# session counts are saved as `desc-multisessionGLM_stat-...` CIFTIs.
#

# %%
if meshes is not None:
    glm_figures = glm_effect_figures(result, brain, meshes)
    figures.update(glm_figures)
    for figure in glm_figures.values():
        display(figure)
else:
    print(
        "Cortical surfaces unavailable; GLM coefficient summaries will still be saved."
    )


# %% [markdown]
# ## 4. Paired changes in task and RT results
#
# Within each session and grayordinate, subtract **canonical from optimized**:
#
# | Metric | Interpretation of a positive change |
# | --- | --- |
# | Mean trial beta | Higher signed mean beta in native signal units |
# | Descriptive task t | Higher signed mean-beta t statistic; the difference is not a t test |
# | Task-added ΔR² | More BOLD variance attributed to trial regressors beyond confounds |
# | Signed beta–RT r | A more positive association; not necessarily a stronger association |
# | Absolute beta–RT r | A stronger association in magnitude, regardless of sign |
#
# Means give sessions equal weight, using the same finite session pairs for both
# models. At least **two valid sessions** are needed at each grayordinate. Counts,
# SDs of paired changes, and the fraction of sessions with a positive change are
# exported. Native beta units can differ in scale across sessions; standardized t,
# ΔR², and RT correlations provide complementary views.
#
# The beta–RT rows are descriptive within-run correlations of single-trial betas with
# response time; they are computed whichever way `rt_model` enters RT in the GLMs.
#
# OLS isolates the HRF change from ridge regularization. Fractional-CV models select
# fractions separately for canonical and optimized HRFs, so their differences include
# both choices. RT participates in CV tuning, and HRFs use the fitted session's data:
# these are **descriptive in-sample changes**, not evidence of out-of-sample improvement.
#

# %%
display(beta_summary_table(result))
figures["BetaChanges"] = beta_change_figure(result)
display(figures["BetaChanges"])

if meshes is not None:
    for i, metric in enumerate(result["metrics"]):
        maps = {e: values["difference_mean"][i] for e, values in result["beta"].items()}
        name = "Change_" + metric
        figures[name] = comparison_surface(
            maps,
            brain,
            meshes,
            label="Optimized − canonical: " + METRIC_LABELS[metric],
            title="Mean paired session change: " + METRIC_LABELS[metric],
            t_scale=metric == "task_t",
        )
        display(figures[name])


# %% [markdown]
# ## 5. Inspect grayordinates
#
# Two locations are shown: the strongest task response anywhere in cortex, and the
# strongest within **prefrontal cortex**. Prefrontal grayordinates come from the
# subject's FreeSurfer `aparc` labels (superior, rostral and caudal middle frontal,
# pars opercularis/triangularis/orbitalis, lateral and medial orbitofrontal, frontal
# pole). Each fsLR vertex takes the label of the nearest native white-surface vertex,
# because fMRIPrep's fsLR surfaces are resampled from those native surfaces.
# `freesurfer_root` defaults to the only `derivatives/freesurfer*` folder under
# `bids_root`; without it or the fsLR surfaces, the prefrontal view is skipped.
#
# Set `grayordinate` or `prefrontal_grayordinate` to a **zero-based CIFTI column index**.
# If omitted, choose the cortical grayordinate with the **strongest consistent task
# response**: it passes the `min_task_delta_r2` filter in the most sessions, with ties
# broken by the highest median optimized-HRF GLM task ΔR² across sessions (falling back
# to any valid grayordinate). This favors a well-fitted location, so its optimized and
# canonical trajectories are not typical of the cortex.
# Change these settings and re-run this section to inspect other locations.
#

# %%
def freesurfer_subject_dir():
    root = config["freesurfer_root"]
    if root is None:
        found = sorted(Path(config["bids_root"], "derivatives").glob("freesurfer*"))
        root = found[0] if len(found) == 1 else None
    folder = None if root is None else Path(root) / config["subject"]
    return folder if folder is not None and folder.is_dir() else None


def show_grayordinate(name, vertex, label=""):
    r2 = [r["task_delta_r2"][vertex] for r in loaded["records"]]
    print(
        f"Grayordinate {vertex}: {brain.name[vertex]}, surface vertex {brain.vertex[vertex]}"
        f"{', ' + label if label else ''}; "
        f"passing sessions {result['task_response']['passing_sessions'][vertex]}, "
        f"median task delta R2 {np.nanmedian(r2):.3f}"
    )
    figures[f"{name}HRFs"] = grayordinate_hrf_figure(loaded, result, vertex)
    display(figures[f"{name}HRFs"])
    figures[f"{name}Betas"], detail = grayordinate_beta_figure(loaded, vertex)
    display(figures[f"{name}Betas"])
    display(detail)


subject_dir = freesurfer_subject_dir()
labels = (
    fslr_aparc_labels(subject_dir, white_meshes(meshes), brain)
    if subject_dir is not None and meshes is not None
    else None
)
vertex = choose_grayordinate(loaded, result, config["grayordinate"])
if vertex is None:
    print("No grayordinate has HRF estimates in two sessions.")
else:
    show_grayordinate("Grayordinate", vertex, "" if labels is None else labels[vertex])

# %% [markdown]
# ### 5a. Strongest prefrontal grayordinate

# %%
if labels is None and config["prefrontal_grayordinate"] is None:
    print("FreeSurfer labels or fsLR surfaces unavailable; prefrontal view skipped.")
else:
    pfc = choose_grayordinate(
        loaded,
        result,
        config["prefrontal_grayordinate"],
        labels=labels,
        regions=PREFRONTAL,
    )
    if pfc is None:
        print("No prefrontal grayordinate passes the task-response filter.")
    else:
        show_grayordinate("Prefrontal", pfc, "" if labels is None else labels[pfc])


# %% [markdown]
# ## 6. Save combined results
#
# Aggregate CIFTIs preserve all grayordinate positions, including NaNs and contribution
# counts. Files include every HRF session-pair correlation, paired beta summaries,
# per-session changes, GLM task and RT-duration coefficient means and deltas, tables, figures,
# and metadata with source-file hashes.
# Only `desc-multisession...` aggregate outputs are replaced on rerun; the contributing
# single-session outputs are preserved. Set `save_results=False` to skip publication.
#

# %%
if config["save_results"]:
    paths = save_multisession(output, loaded, result, figures=figures)
    print(
        f"Saved {len(paths)} aggregate files under {output / config['subject'] / 'func'}"
    )
else:
    paths = ()
    print("Aggregate saving disabled.")
