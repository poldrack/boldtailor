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
# # How RT models change CV HRF selection
#
# Simulated vertices use actual NSD onsets, trial types and RTs. Each dataset
# is *generated* by one of the four Mumford et al. (2024) RT models and
# *fitted* by the package's leave-one-run-out CV with each of the same four
# models as the *selection* model, scaled by time on task. Rows of every table
# are the generating model and columns the selection model, so the matched
# (correctly specified) cell is the diagonal:
#
# | Generating model | Neural events (per valid trial) | Report label |
# | --- | --- | --- |
# | ConsDurNoRT | fixed-duration event, height β | `none` |
# | ConsDurRTMod | fixed-duration event, height β + γ·RT | `amplitude` |
# | RTDur | event lasting RT, height β | `duration` |
# | ConsDurRTDur | fixed event of height β plus an RT-long event of height γ | `additive_duration` |
#
# The report files label generating models by the right-hand column; this
# notebook translates them on load. Fixed-duration events last 0.1 s (brief
# convention) or the 3 s stimulus (stimulus convention), in both generation and
# fitting; RT-long events always last RT. See `summary.ipynb` for the
# cross-ROI summary and a fuller explanation of the conventions.
#
# The endpoint is recovery of the known HRF, not goodness of fit. Shape errors
# condition on successful fits; failure rates include every replicate.
# Figures pool truths and noise families within the core block for an overview;
# use the stratified tables for conclusions. The special blocks (SNR, RT
# strength, ...) contain only some truths and sessions, so each is compared
# with core rows restricted to the same truths and sessions. Replicates are Monte Carlo draws
# for one participant's timing, not independent participants.
#
# Set `HRF_SIM_REPORT` to a directory produced by the `report` command. A smoke
# report contains synthetic test data, not scientific results.

# %%
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

no_long_text_outputs = True
report = Path(os.environ.get("HRF_SIM_REPORT", "./reports/expanded-cv-v1"))
print(report)
if not (report / "summary.tsv").is_file():
    raise FileNotFoundError(
        f"Generate a simulation report first, or set HRF_SIM_REPORT: {report}"
    )


def read(name):
    return pd.read_csv(report / f"{name}.tsv", sep="\t")


summary = read("summary")
paired = read("paired_summary")
agreement = read("agreement_summary")
identification = read("identification_summary")
noise = read("noise")
stability = read("stability")

MODELS = ["ConsDurNoRT", "RTDur", "ConsDurRTMod", "ConsDurRTDur"]
# Report labels for the generating model (the `mechanism` column).
GENERATING = dict(
    none="ConsDurNoRT",
    amplitude="ConsDurRTMod",
    duration="RTDur",
    additive_duration="ConsDurRTDur",
)
for frame in (summary, paired, agreement, identification):
    frame["mechanism"] = frame["mechanism"].replace(GENERATING)
# Reference palette: categorical slots 1-4, blue sequential, blue/red diverging.
COLORS = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
SEQUENTIAL = "Blues"
DIVERGING = "RdBu_r"
INK, MUTED = "#2b2b2a", "#6f6e69"


def core(frame):
    """Full-session fits of the core block (all blocks in smoke reports)."""
    frame = frame[frame.split == "full"]
    return frame[frame.block == "core"] if "block" in frame else frame


def same_strata(frame, block):
    """Core rows restricted to the truths and sessions of a special block."""
    special = frame[frame.block == block]
    return frame[
        frame.block.isin(["core", block])
        & frame.truth.isin(special.truth.unique())
        & frame.session.isin(special.session.unique())
    ]


def grid(frame, value, rows="mechanism", columns="model"):
    """Generating model (rows) by selection model (columns)."""
    table = frame.groupby([rows, columns])[value].mean().unstack(columns)
    present = [m for m in MODELS if m in table.index]
    return table.reindex(index=present, columns=[m for m in MODELS if m in table])


def label_color(image, value):
    """White text on dark cells, ink on light ones."""
    r, g, b, _ = image.cmap(image.norm(value))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


def heatmap(ax, table, cmap, title, fmt="{:.2f}", center=False, span=None):
    values = table.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if span is None:
        limit = max(np.abs(finite).max() if len(finite) else 0.0, 1e-6)
        span = (-limit, limit) if center else (0.0, max(limit, 1e-6))
    image = ax.imshow(values, cmap=cmap, aspect="auto", vmin=span[0], vmax=span[1])
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    for i, mechanism in enumerate(table.index):
        for j, model in enumerate(table.columns):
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
            if mechanism == model:
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2
                    )
                )
    ax.set_title(title, fontsize=10)
    ax.tick_params(length=0)


# %% [markdown]
# ## 1. Selection error by generating and selection model
# Mean HRF curve RMSE (unit-peak curves) and signed peak-time bias, by duration
# convention. Rows: generating model; columns: selection model; outlined
# diagonal: matched. Positive bias means the
# selected HRF peaks later than the truth.

# %%
full = core(summary)
conventions = sorted(full.convention.unique())
fig, axes = plt.subplots(
    2, len(conventions), figsize=(5.5 * len(conventions), 7), squeeze=False
)
for k, convention in enumerate(conventions):
    subset = full[full.convention == convention]
    heatmap(
        axes[0, k],
        grid(subset, "curve_rmse_mean"),
        SEQUENTIAL,
        f"Curve RMSE, {convention} convention",
    )
    heatmap(
        axes[1, k],
        grid(subset, "peak_bias_mean"),
        DIVERGING,
        f"Peak-time bias (s), {convention} convention",
        fmt="{:+.2f}",
        center=True,
    )
fig.tight_layout()
plt.show()
columns = [
    "curve_rmse_mean",
    "peak_bias_mean",
    "fwhm_bias_mean",
    "onset_bias_mean",
    "undershoot_bias_mean",
    "failure_rate",
]
table = (
    full.groupby(["convention", "mechanism", "model"])[columns]
    .mean()
    .rename_axis(index=["convention", "generating", "selection"])
    .round(3)
)
display(table if not no_long_text_outputs else table.head(32))

# %% [markdown]
# ## 2. Cost of misspecification
# Each selection model's error minus the generating model's error (selection
# with the matched model) on identical data (same signal, noise and timing).
# Panels are generating models; bars show the mean and error bars two Monte
# Carlo standard errors.

# %%
excess = core(paired)
present = [m for m in MODELS if m in set(excess.mechanism)]
fig, axes = plt.subplots(
    1, len(present), figsize=(4 * len(present), 3.8), sharey=True, squeeze=False
)
for ax, mechanism in zip(axes[0], present):
    rows = excess[excess.mechanism == mechanism]
    means = rows.groupby("model").curve_rmse_minus_matched_mean.mean().reindex(MODELS)
    mcse = rows.groupby("model").curve_rmse_minus_matched_mcse.mean().reindex(MODELS)
    ax.bar(
        range(len(MODELS)),
        means.to_numpy(),
        yerr=2 * mcse.to_numpy(),
        color=[COLORS[m] for m in MODELS],
        width=0.7,
        error_kw=dict(ecolor=MUTED),
    )
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(range(len(MODELS)), MODELS, rotation=30, ha="right")
    ax.set_title(f"generated by {mechanism}", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("RMSE minus matched model")
fig.tight_layout()
plt.show()
display(
    excess.groupby(["convention", "mechanism", "model"])[
        [
            "curve_rmse_minus_matched_mean",
            "curve_rmse_minus_matched_mcse",
            "peak_bias_minus_matched_mean",
        ]
    ]
    .mean()
    .rename_axis(index=["convention", "generating", "selection"])
    .round(3)
)

# %% [markdown]
# ## 3. Do different RT models pick the same HRF?
# Agreement rate: the fraction of datasets in which a pair of selection models
# chose the same library candidate (pairs with a failed fit excluded). Shape
# distance is the RMSE between their selected unit-peak curves.

# %%
pairs = core(agreement)
display(
    pairs.groupby(["convention", "mechanism", "model_a", "model_b"])[
        ["agreement_rate", "shape_rmse_mean"]
    ]
    .mean()
    .rename_axis(index=["convention", "generating", "model_a", "model_b"])
    .round(3)
)

# %% [markdown]
# ## 4. Can held-out fit identify the generating model?
# For each dataset, the selection model with the highest held-out CV R²
# "identifies" the generating model. Rows are the generating model; cells are
# the share of datasets won by each selection model. ConsDurRTMod- and
# RTDur-generated signals can be nearly indistinguishable; that is a result,
# not a failure of the analysis.

# %%
confusion = core(identification)
for convention in sorted(confusion.convention.unique()):
    rows = confusion[confusion.convention == convention]
    counts = rows.groupby(["matched_model", "identified_model"]).n.sum().unstack()
    counts = counts.reindex(
        index=[m for m in MODELS if m in counts.index],
        columns=[m for m in MODELS + ["none"] if m in counts],
    )
    rates = counts.div(counts.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    heatmap(ax, rates, SEQUENTIAL, "", span=(0.0, 1.0))
    ax.set_xlabel("Model with best held-out CV R²")
    ax.set_ylabel("Generating model")
    ax.set_title(f"Identification rates, {convention} convention", fontsize=10)
    ax.tick_params(length=0)
    fig.tight_layout()
    plt.show()
    display(rates.round(3))

# %% [markdown]
# ## 5. Dose response: RT effect strength
# The RT-strength block varies γ (0.25, 1.0) for ConsDurRTMod- and
# ConsDurRTDur-generated data; the core block supplies γ = 0.5, restricted to
# the RT-strength block's truths and session so the three levels are
# comparable. The matched-RT block equalizes the RT component's RMS across
# conventions. Shown only when those blocks are present.

# %%
if "block" in summary and (summary.block == "rt_strength").any():
    dose = same_strata(summary[summary.split == "full"], "rt_strength")
    dose = dose[dose.mechanism.isin(["ConsDurRTMod", "ConsDurRTDur"])]
    for (mechanism, convention), rows in dose.groupby(["mechanism", "convention"]):
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for model in MODELS:
            line = rows[rows.model == model].groupby("gamma").curve_rmse_mean.mean()
            if len(line):
                ax.plot(
                    line.index,
                    line.to_numpy(),
                    marker="o",
                    markersize=8,
                    linewidth=2,
                    color=COLORS[model],
                    label=model,
                )
        ax.set_xlabel("RT effect strength γ")
        ax.set_ylabel("Curve RMSE")
        ax.set_title(f"generated by {mechanism}, {convention} convention", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        plt.show()
    matched_rt = summary[(summary.split == "full") & (summary.block == "matched_rt")]
    if len(matched_rt):
        display(
            matched_rt.groupby(["mechanism", "convention", "model"])[
                ["curve_rmse_mean", "peak_bias_mean"]
            ]
            .mean()
            .rename_axis(index=["generating", "convention", "selection"])
            .round(3)
        )

# %% [markdown]
# ## 6. Downstream condition contrasts
# Each selection model is evaluated under all four task models. Selection bias
# is the contrast difference from the same evaluation model fitted with the
# known HRF, so it isolates the effect of HRF selection.

# %%
crossed_path = report / "crossed_summary.tsv"
if crossed_path.exists():
    crossed = core(pd.read_csv(crossed_path, sep="\t"))
    crossed["mechanism"] = crossed["mechanism"].replace(GENERATING)
    display(
        crossed.groupby(["mechanism", "convention", "model", "evaluation_model"])[
            ["contrast_bias", "known_hrf_bias", "selection_bias"]
        ]
        .mean()
        .round(4)
        .head(32)
    )

# %% [markdown]
# ## 7. Moderators and diagnostics
# Error by truth, noise family and SNR quantile (the SNR block against core rows
# with the same truths and sessions); recovery above the library approximation
# floor; noise realizations against donors; split-half stability.

# %%
for factor in ("truth", "noise"):
    display(full.groupby([factor, "model"]).curve_rmse_mean.mean().unstack().round(3))
if "block" in summary and (summary.block == "snr").any():
    snr = same_strata(summary[summary.split == "full"], "snr")
    display(
        snr.groupby(["snr_level", "model"]).curve_rmse_mean.mean().unstack().round(3)
    )
excess_path = report / "excess_recovery.tsv"
if excess_path.exists():
    floor = core(pd.read_csv(excess_path, sep="\t"))
    display(floor.groupby("model")["mean"].mean().round(3))
display(
    noise.groupby("noise")[["variance", "acf1", "donor_variance", "donor_rho"]].mean()
)
if len(stability):
    display(
        stability.groupby(["model", "convention"])[
            ["both_recovered", "half_shape_correlation"]
        ]
        .mean()
        .round(3)
    )

# %% [markdown]
# ## Example HRF shapes
# The first at most 200 full-session fits in sorted case order: a deterministic
# illustration, not a representative sample.

# %%
shapes = json.loads((report / "shapes.json").read_text())[:8]
rows = max(1, int(np.ceil(len(shapes) / 4)))
fig, axes = plt.subplots(
    rows, 4, figsize=(15, 3 * rows), sharex=True, sharey=True, squeeze=False
)
for ax in axes.ravel()[len(shapes) :]:
    ax.set_visible(False)
for ax, row in zip(axes.ravel(), shapes):
    times = np.arange(len(row["truth"])) * 0.1
    ax.plot(
        times,
        row["estimated"],
        color=COLORS[row["model"]],
        linewidth=2,
        label="Selected HRF",
    )
    ax.plot(
        times, row["truth"], color=INK, linewidth=1.5, linestyle="--", label="True HRF"
    )
    ax.set_title(f"{row['model']} / {row['convention']}", fontsize=9)
    ax.set_xlabel("Seconds")
    ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()
