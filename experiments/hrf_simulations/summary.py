# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     notebook_metadata_filter: kernelspec,jupytext
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: boldtailor (3.12.0)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # RT models and CV HRF selection: summary across three ROIs
#
# Runs `h5-<roi>-cv-v1` (fusiform, lateral occipital, inferior temporal),
# 2026-11-28/29, branch `time-on-task-scaling`. Each simulated vertex uses
# actual NSD onsets, trial types and RTs; RT shapes the neural signal through
# one of four mechanisms. Every dataset is fitted by the package's
# leave-one-run-out CV selector (`select_hrfs(method="cv")`) with all four
# Mumford et al. (2024) task models under time-on-task event scaling, so each
# mechanism has an exactly matched selection model:
#
# | Mechanism | Neural events (per valid trial) | Matched model |
# | --- | --- | --- |
# | none | fixed-duration event, height β | ConsDurNoRT |
# | amplitude | fixed-duration event, height β + γ·RT | ConsDurRTMod |
# | duration | event lasting RT, height β | RTDur |
# | additive_duration | fixed event of height β plus an RT-long event of height γ | ConsDurRTDur |
#
# **Duration conventions: brief vs stimulus.** The convention is the length
# given to the "fixed-duration" events above, and it is used both to generate
# the data and to fit them (the two always match):
#
# | | brief | stimulus |
# | --- | --- | --- |
# | Fixed event length | 0.1 s, a near-impulse at image onset | 3 s, the NSD image's on-screen duration |
# | Assumes neural activity... | is a short burst at onset, whatever the viewing time | lasts as long as the image is shown |
# | Generation: none, amplitude, additive_duration | fixed component lasts 0.1 s | fixed component lasts 3 s |
# | Fitting: ConsDurNoRT, ConsDurRTMod, ConsDurRTDur | fixed columns use 0.1 s events | fixed columns use 3 s events |
# | Reference duration (beta = peak response to an event this long) | 0.1 s | 3 s |
#
# Two things do not depend on the convention. The RT-long events of the
# duration and additive-duration mechanisms (and of RTDur and the
# ConsDurRTDur RT column) always last RT. Missing and incorrect trials are
# always modelled as 3 s nuisance events. So pure-duration data are generated
# once and fitted under both conventions, and RTDur fits them identically up
# to the beta scale; its rows match across conventions.
#
# The convention changes how much the fixed and RT components look alike. A
# 0.1 s event and a ~1.2 s RT event have similar BOLD shapes (the RT event is
# about 0.6 s later), whereas a 3 s event is broader and later than most RT
# events. Errors are larger under the brief convention for every mechanism;
# compare conventions as two scenarios, not as two analysis choices for the
# same data.
#
# **The mechanism names describe the simulated neural input, not the resulting
# BOLD shape.** NSD RTs
# (median 1.2 s, 5th–95th percentile 0.6–2.8 s) are short relative to the HRF,
# so an RT-long event's BOLD response is, to within 0.3–6.5% (shape RMSE), the
# brief-event response scaled by RT and delayed by RT/2. In BOLD terms, then:
# *amplitude* gives responses of height 1 + γ·RT at a fixed latency, while
# *duration* gives responses proportional to RT (no constant part) whose
# latency grows by RT/2 (0.3–1.4 s), so larger responses also arrive later.
#
# The endpoint is recovery of the known HRF (RMSE between unit-peak curves),
# not goodness of fit. The ROIs share truths and timing and differ only in
# calibrated noise and SNR, so they are noise replications, not anatomical
# claims. Replicates are Monte Carlo draws for one participant's timing.
#
# **Stratification rules used here.** Unless stated, rows are full-session fits
# of the core block (7 truths, AR(1) and spectral noise, median SNR, γ = 0.5,
# three sessions). Data are generated and fitted with the same duration
# convention; the duration mechanism ignores the convention, so its datasets
# are fitted under both.
# The SNR, RT-strength and other special blocks contain only the canonical and
# off-grid truths, so they are compared against the core block restricted to
# the same truths (and session, for single-session blocks).
#
# Per-ROI detail is in `<roi>-results.ipynb`.

# %%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

pd.set_option("display.width", 160)
root = Path(os.environ.get("HRF_SIM_REPORT", "./reports"))
ROIS = ["fusiform", "lateraloccipital", "inferiortemporal"]
TAG = "h5-{}-cv-v1"
missing = [r for r in ROIS if not (root / TAG.format(r) / "summary.tsv").is_file()]
if missing:
    raise FileNotFoundError(f"Missing reports under {root}: {missing}")


def read(name):
    return pd.concat(
        [
            pd.read_csv(root / TAG.format(r) / f"{name}.tsv", sep="\t").assign(roi=r)
            for r in ROIS
        ],
        ignore_index=True,
    )


summary = read("summary")
paired = read("paired_summary")
agreement = read("agreement_summary")
identification = read("identification_summary")
stability = read("stability")
crossed = pd.concat(
    [
        pd.read_csv(root / TAG.format(r) / "crossed_scores.tsv.gz", sep="\t").assign(
            roi=r
        )
        for r in ROIS
    ],
    ignore_index=True,
)

MODELS = ["ConsDurNoRT", "RTDur", "ConsDurRTMod", "ConsDurRTDur"]
MECHANISMS = ["none", "amplitude", "duration", "additive_duration"]
MATCHED = dict(
    zip(MECHANISMS, ["ConsDurNoRT", "ConsDurRTMod", "RTDur", "ConsDurRTDur"])
)
COLORS = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
ROI_COLORS = dict(zip(ROIS, ["#2a78d6", "#eb6834", "#1baf7a"]))
INK, MUTED = "#2b2b2a", "#6f6e69"
SPECIAL_TRUTHS = ["canonical", "offgrid"]


def full(frame, block="core"):
    return frame[(frame.split == "full") & (frame.block == block)]


def grid(frame, value, rows="mechanism", columns="model"):
    table = frame.groupby([rows, columns])[value].mean().unstack(columns)
    return table.reindex(
        index=[m for m in MECHANISMS if m in table.index],
        columns=[m for m in MODELS if m in table],
    )


def label_color(image, value):
    r, g, b, _ = image.cmap(image.norm(value))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


def heatmap(ax, table, cmap, title, fmt="{:.3f}", center=False, span=None, box=True):
    values = table.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if span is None:
        limit = max(np.abs(finite).max() if len(finite) else 0.0, 1e-6)
        span = (-limit, limit) if center else (0.0, limit)
    image = ax.imshow(values, cmap=cmap, aspect="auto", vmin=span[0], vmax=span[1])
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    for i, row in enumerate(table.index):
        for j, column in enumerate(table.columns):
            if np.isfinite(values[i, j]):
                ax.text(
                    j,
                    i,
                    fmt.format(values[i, j]),
                    ha="center",
                    va="center",
                    color=label_color(image, values[i, j]),
                    fontsize=9,
                )
            if box and MATCHED.get(row) == column:
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2
                    )
                )
    ax.set_title(title, fontsize=10)
    ax.tick_params(length=0)


core = full(summary)
print(f"{len(summary):,} summary cells; core cells: {len(core):,}")
print("datasets per (mechanism, model) in the core analysis:")
display(core.groupby(["mechanism", "model"]).n.sum().unstack())

# %% [markdown]
# ## Key findings
#
# 1. **How RT acts matters more than whether it is modelled.** Under the
#    amplitude mechanism (BOLD height 1 + γ·RT, fixed latency), ignoring RT
#    (ConsDurNoRT) costs only 0.004–0.006 RMSE relative to the matched
#    ConsDurRTMod: unmodelled amplitude variation adds noise but does not
#    move the response in time. Under the duration mechanism (height ∝ RT,
#    latency + RT/2), ignoring RT is the worst choice: ConsDurNoRT's error is
#    1.6–2.3× the best model's (0.23 vs 0.14 brief, 0.23 vs 0.10 stimulus),
#    and its selected HRFs peak 0.6–2.0 s late, as the HRF absorbs the
#    RT-dependent latency. (A first-order estimate of the amplitude-weighted
#    delay, E[RT²]/2E[RT] ≈ 0.8 s, explains the direction but not the full
#    2 s brief-convention bias.) Misspecified RT models distort HRF *timing*
#    (peak, onset), not just fit quality.
# 2. **ConsDurRTDur is the most robust selection model.** It has the lowest
#    mean error in every ROI, is best under both duration mechanisms (beating
#    the "matched" RTDur by 0.03–0.08 under pure duration), costs nothing when
#    RT has no effect and at most 0.016 when RT acts on amplitude.
# 3. **RTDur is a poor selection model even when it is the true model.** It
#    has the lowest split-half stability, rarely picks the same HRF as any
#    other model (2–24% agreement), peaks 0.5–0.9 s late in the stimulus
#    convention and under its own mechanism, and costs up to 0.045 RMSE when
#    RT does not act through duration. RTDur forces every response to scale
#    with RT and shift by RT/2; when that is wrong the HRF compensates, and
#    when it is right HRF latency and the RT-dependent delay still trade off.
#    ConsDurRTDur nests RTDur (with equal condition betas) and adds a
#    constant component, which appears to break that trade-off.
# 4. **Held-out CV R² does not identify the RT mechanism.** The matched model
#    wins on held-out fit in 51–68% of datasets for the none and amplitude
#    mechanisms, 30–37% for additive duration and only 16–19% for pure
#    duration; ConsDurRTMod and ConsDurRTDur absorb most wins. Do not choose
#    the RT model by CV fit.
# 5. **Results replicate across ROIs.** ConsDurRTDur < ConsDurRTMod < the
#    other two in all three ROIs; lower-SNR inferior temporal cortex is
#    0.010–0.016 worse throughout. SNR, noise family and run-to-run amplitude
#    variation shift errors but not the ranking.
# 6. **Open observation: a γ-specific selection trap.** For the off-grid truth
#    with additive-duration signals in the brief convention, γ = 0.5 sends
#    every model, the matched one included, to the same late-peaking
#    candidate (≈5 s peak bias, curve RMSE ≈0.31), although the library holds
#    a near-exact match (floor RMSE 0.02); γ = 0.25 and 1.0 do not. This drives
#    the high brief additive-duration errors and the dip in the dose-response
#    curves. It has not yet been checked noise-free.
#
# The numbers behind each statement are in the sections below.

# %% [markdown]
# ## 1. Calibrated SNR by ROI
# The ROIs differ only in their noise calibration. Inferior temporal cortex
# has roughly half the SNR of the other two.

# %%
snr_cells = summary[(summary.split == "full") & summary.block.isin(["core", "snr"])]
display(
    snr_cells.groupby(["roi", "snr_level"]).snr.mean().unstack().reindex(ROIS).round(3)
)

# %% [markdown]
# ## 2. HRF recovery error by mechanism and selection model
# Mean curve RMSE (pooled over ROIs, truths, noise families and sessions), by
# fitted duration convention. Outlined cells are the matched model. No fit
# failed in any cell.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, convention in zip(axes, ["brief", "stimulus"]):
    heatmap(
        ax,
        grid(core[core.convention == convention], "curve_rmse_mean"),
        "Blues",
        f"Curve RMSE, {convention} convention",
    )
fig.tight_layout()
plt.show()
print("failure rate, max over cells:", core.failure_rate.max())
display(
    core.groupby(["convention", "mechanism", "model"])
    .curve_rmse_mean.mean()
    .unstack()
    .reindex(columns=MODELS)
    .round(3)
)

# %% [markdown]
# ## 3. Cost of misspecification (paired)
# Each model's RMSE minus the matched model's RMSE on identical data. Error bars
# are ±2 Monte Carlo standard errors of the pooled mean. Negative values mean
# the model beat the matched one.

# %%
excess = full(paired)


def pooled(frame, value, mcse, by):
    grouped = frame.groupby(by)
    return pd.DataFrame(
        {
            "mean": grouped[value].mean(),
            "mcse": grouped[mcse].apply(lambda x: np.sqrt((x**2).sum()) / len(x)),
        }
    )


cost = pooled(
    excess,
    "curve_rmse_minus_matched_mean",
    "curve_rmse_minus_matched_mcse",
    ["convention", "mechanism", "model"],
)
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
for row, convention in enumerate(["brief", "stimulus"]):
    for ax, mechanism in zip(axes[row], MECHANISMS):
        part = cost.loc[(convention, mechanism)].reindex(MODELS)
        ax.bar(
            range(len(MODELS)),
            part["mean"],
            yerr=2 * part["mcse"],
            color=[COLORS[m] for m in MODELS],
            width=0.7,
            error_kw=dict(ecolor=MUTED),
        )
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(range(len(MODELS)), MODELS, rotation=30, ha="right")
        ax.set_title(
            f"{mechanism} ({convention})\nmatched: {MATCHED[mechanism]}", fontsize=9
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[row, 0].set_ylabel("RMSE minus matched")
fig.tight_layout()
plt.show()
display(cost["mean"].unstack().reindex(columns=MODELS).round(3))

# %% [markdown]
# ## 4. Timing distortions: peak, onset and width bias
# Signed bias of the selected HRF relative to the truth, in seconds (positive =
# later or wider). Ignoring RT when RT lengthens the response shifts the
# selected HRF late; RTDur peaks late under every mechanism.

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 7))
for row, convention in enumerate(["brief", "stimulus"]):
    subset = core[core.convention == convention]
    for ax, (value, label) in zip(
        axes[row],
        [
            ("peak_bias_mean", "Peak-time bias (s)"),
            ("onset_bias_mean", "Onset bias (s)"),
            ("fwhm_bias_mean", "FWHM bias (s)"),
        ],
    ):
        heatmap(
            ax,
            grid(subset, value),
            "RdBu_r",
            f"{label}, {convention}",
            fmt="{:+.2f}",
            center=True,
            span=(-2, 2),
        )
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Do different RT models pick the same HRF?
# Share of datasets in which two models selected the same library candidate,
# and the RMSE between their selected curves, averaged over mechanisms.

# %%
pairs = full(agreement)
pairs = pairs.assign(pair=pairs.model_a + " / " + pairs.model_b)
display(
    pairs.groupby(["pair", "convention"])[["agreement_rate", "shape_rmse_mean"]]
    .mean()
    .unstack()
    .round(2)
)
display(pairs.groupby(["mechanism", "pair"]).agreement_rate.mean().unstack(0).round(2))

# %% [markdown]
# ## 6. Can held-out CV R² identify the RT mechanism?
# Rows are the generating mechanism; cells are the share of datasets in which
# each selection model had the best held-out CV R². A perfect identifier would
# put 1.0 on the outlined diagonal.

# %%
confusion = full(identification)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, convention in zip(axes, ["brief", "stimulus"]):
    rows = confusion[confusion.convention == convention]
    counts = rows.groupby(["matched_model", "identified_model"]).n.sum().unstack()
    counts = counts.reindex(index=MODELS, columns=MODELS).fillna(0)
    rates = counts.div(counts.sum(axis=1), axis=0)
    rates.index = [k for m in rates.index for k, v in MATCHED.items() if v == m]
    heatmap(
        ax, rates, "Blues", f"Identification, {convention}", fmt="{:.2f}", span=(0, 1)
    )
    ax.set_xlabel("Model with best held-out CV R²")
    ax.set_ylabel("Generating mechanism")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Replication across ROIs
# Mean curve RMSE per ROI and model (all mechanisms and conventions), and
# the per-ROI ranking of models.

# %%
by_roi = core.groupby(["roi", "model"]).curve_rmse_mean.mean().unstack()
by_roi = by_roi.reindex(index=ROIS, columns=MODELS)
display(by_roi.round(3))
display(by_roi.rank(axis=1).astype(int))
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
for ax, mechanism in zip(axes, MECHANISMS):
    part = (
        core[core.mechanism == mechanism]
        .groupby(["roi", "model"])
        .curve_rmse_mean.mean()
        .unstack()
        .reindex(index=ROIS, columns=MODELS)
    )
    for k, roi in enumerate(ROIS):
        ax.plot(
            range(len(MODELS)),
            part.loc[roi],
            marker="o",
            markersize=7,
            linewidth=2,
            color=ROI_COLORS[roi],
            label=roi,
        )
    ax.set_xticks(range(len(MODELS)), MODELS, rotation=30, ha="right")
    ax.set_title(f"{mechanism} (matched: {MATCHED[mechanism]})", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Curve RMSE")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Moderators
# ### SNR
# The SNR block (canonical and off-grid truths only) against the core block
# restricted to the same truths.

# %%
same = summary[
    (summary.split == "full")
    & summary.block.isin(["core", "snr"])
    & summary.truth.isin(SPECIAL_TRUTHS)
]
snr_table = (
    same.groupby(["mechanism", "snr_level", "model"])
    .curve_rmse_mean.mean()
    .unstack()
    .reindex(columns=MODELS)
)
display(snr_table.round(3))

# %% [markdown]
# ### Truth shape and noise family

# %%
display(
    core.groupby(["truth", "model"])
    .curve_rmse_mean.mean()
    .unstack()
    .reindex(columns=MODELS)
    .round(3)
)
display(
    core.groupby(["mechanism", "truth", "model"])
    .peak_bias_mean.mean()
    .unstack()
    .reindex(columns=MODELS)
    .loc["duration"]
    .round(2)
)
display(
    core.groupby(["noise", "model"])
    .curve_rmse_mean.mean()
    .unstack()
    .reindex(columns=MODELS)
    .round(3)
)

# %% [markdown]
# ### RT effect strength (dose response)
# γ scales the RT effect for amplitude and additive-duration mechanisms. The
# core block supplies γ = 0.5; all three γ levels are restricted to session 10
# and the canonical and off-grid truths so the strata match. The brief
# additive-duration peak at γ = 0.5 comes entirely from the off-grid truth
# (finding 6; table below).

# %%
dose = summary[
    (summary.split == "full")
    & summary.block.isin(["core", "rt_strength"])
    & (summary.session == 10)
    & summary.truth.isin(SPECIAL_TRUTHS)
    & summary.mechanism.isin(["amplitude", "additive_duration"])
]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
panels = [
    (m, c) for m in ["amplitude", "additive_duration"] for c in ["brief", "stimulus"]
]
for ax, (mechanism, convention) in zip(axes, panels):
    rows = dose[(dose.mechanism == mechanism) & (dose.convention == convention)]
    for model in MODELS:
        line = rows[rows.model == model].groupby("gamma").curve_rmse_mean.mean()
        ax.plot(
            line.index,
            line,
            marker="o",
            markersize=7,
            linewidth=2,
            color=COLORS[model],
            label=model,
        )
    ax.set_xlabel("RT effect strength γ")
    ax.set_title(f"{mechanism}, {convention}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Curve RMSE")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()
trap = dose[(dose.mechanism == "additive_duration") & (dose.convention == "brief")]
display(
    trap.groupby(["truth", "gamma", "model"])[["curve_rmse_mean", "peak_bias_mean"]]
    .mean()
    .unstack()
    .round(2)
)
display(
    dose.groupby(["mechanism", "convention", "gamma", "model"])
    .curve_rmse_mean.mean()
    .unstack()
    .reindex(columns=MODELS)
    .round(3)
)

# %% [markdown]
# ### Run-to-run amplitude variation, white noise, condition contrast
# Special blocks against core rows with the same truths and session. CV pools
# amplitudes across runs; the run-variation block (run coefficient SD 0.25)
# tests that assumption.

# %%
reference = summary[
    (summary.split == "full")
    & (summary.session == 10)
    & summary.truth.isin(SPECIAL_TRUTHS)
    & summary.block.isin(["core", "run_variation", "contrast"])
]
display(
    reference.groupby(["block", "model"])
    .curve_rmse_mean.mean()
    .unstack()
    .reindex(columns=MODELS)
    .round(3)
)

# %% [markdown]
# ## 9. Split-half stability
# Correlation between the HRFs selected from each half of the session.

# %%
display(
    stability.groupby(["model", "convention"])
    .half_shape_correlation.agg(["median", "mean"])
    .unstack()
    .reindex(MODELS)
    .round(3)
)

# %% [markdown]
# ## 10. Downstream condition contrasts
# Each selected HRF is used to fit the trial-type contrast under all four
# evaluation models with unpenalized OLS. *Selection error* is the contrast
# from the selected HRF minus the contrast from the true HRF under the same
# evaluation model, so it isolates HRF selection. Contrasts are in physical
# design units (per second of unit-peak HRF), so brief-convention regressors
# are ~30× smaller and their contrasts heavy-tailed; we report the median
# absolute selection error, separately per convention.

# %%
cross = crossed[(crossed.split == "full") & (crossed.block == "core")]
cross = cross.assign(abs_selection_error=cross.selection_contrast_error.abs())
for convention in ["brief", "stimulus"]:
    rows = cross[cross.convention == convention]
    table = (
        rows.groupby(["mechanism", "model"])
        .abs_selection_error.median()
        .unstack()
        .reindex(index=MECHANISMS, columns=MODELS)
    )
    print(f"{convention}: median |selection error|, pooled over evaluation models")
    display(table.round(3))

# %% [markdown]
# ## Caveats
#
# - All truths lie in or near the candidate library; the off-grid truths test
#   interpolation, not out-of-library shapes.
# - Replicates are draws on one participant's NSD timing (three sessions), so
#   uncertainty is Monte Carlo error, not between-subject variability.
# - ROIs differ only in calibrated noise; the shared ranking says the
#   conclusions are robust to the noise levels seen in these regions.
# - The per-ROI notebooks' dose-response and SNR tables compare blocks with
#   different truth sets; use the matched-strata versions here.
