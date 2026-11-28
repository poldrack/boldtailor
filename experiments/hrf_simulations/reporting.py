"""Portable recovery summaries with failures and paired Monte Carlo comparisons."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.hrf_simulations.io import atomic_text, verify, write_json
from experiments.hrf_simulations.selection_inputs import IDENTIFICATION_MODELS

GROUPS = [
    "session",
    "truth",
    "mechanism",
    "convention",
    "noise",
    "snr",
    "model",
    "split",
]


EXTRAS = (
    "block",
    "regressor_scaling",
    "run_coefficient_sd",
    "gamma",
    "betas",
    "match_rt_rms",
    "generating_convention",
    "snr_level",
)
CASE_KEYS = ["id", "convention", "split"]


def _groups(table, model=True):
    columns = GROUPS + [c for c in EXTRAS if c in table]
    return columns if model else [c for c in columns if c != "model"]


def _first(group, columns):
    return {c: group[c].iloc[0] for c in columns if c in group}


def summarize(table):
    groups = _groups(table)
    # Shape biases are absent from tables written before they were recorded.
    shapes = {
        f"{name}_bias_mean": (f"{name}_bias", "mean")
        for name in ("fwhm", "onset", "undershoot")
        if f"{name}_bias" in table
    }
    result = (
        table.groupby(groups, dropna=False)
        .agg(
            **shapes,
            n=("failed", "size"),
            n_failed=("failed", "sum"),
            failure_rate=("failed", "mean"),
            n_recovered=("curve_rmse", "count"),
            curve_rmse_mean=("curve_rmse", "mean"),
            curve_rmse_sd=("curve_rmse", "std"),
            peak_bias_mean=("peak_bias_seconds", "mean"),
            peak_absolute_error_mean=("peak_absolute_error", "mean"),
        )
        .reset_index()
    )
    result["curve_rmse_mcse"] = result.curve_rmse_sd / np.sqrt(result.n_recovered)
    result["failure_rate_mcse"] = np.sqrt(
        result.failure_rate * (1 - result.failure_rate) / result.n
    )
    return result


def paired_differences(table):
    """Each selection model's error minus the matched model's on the same data."""
    keys = ["id", "convention", "split"]
    matched = table.loc[
        table.model == table.matched_model,
        keys + ["curve_rmse", "peak_bias_seconds"],
    ].rename(
        columns=dict(curve_rmse="matched_rmse", peak_bias_seconds="matched_peak_bias")
    )
    paired = table.merge(matched, on=keys, how="left", validate="many_to_one")
    paired["curve_rmse_minus_matched"] = paired.curve_rmse - paired.matched_rmse
    paired["peak_bias_minus_matched"] = (
        paired.peak_bias_seconds - paired.matched_peak_bias
    )
    return paired


def paired_summary(paired):
    """Mean and Monte Carlo error of each model's excess over the matched model."""
    result = (
        paired.groupby(_groups(paired), dropna=False)
        .agg(
            n=("curve_rmse_minus_matched", "size"),
            n_paired=("curve_rmse_minus_matched", "count"),
            curve_rmse_minus_matched_mean=("curve_rmse_minus_matched", "mean"),
            curve_rmse_minus_matched_sd=("curve_rmse_minus_matched", "std"),
            peak_bias_minus_matched_mean=("peak_bias_minus_matched", "mean"),
        )
        .reset_index()
    )
    result["curve_rmse_minus_matched_mcse"] = (
        result.curve_rmse_minus_matched_sd / np.sqrt(result.n_paired)
    )
    return result


def _ordered_models(models):
    order = {m: i for i, m in enumerate(IDENTIFICATION_MODELS)}
    return sorted(set(models), key=lambda m: order.get(m, len(order)))


def model_agreement(table, curves):
    """Whether each pair of selection models picked the same HRF on the same data.

    Rows of ``curves`` align with ``table``. Pairs with a failed fit are NaN.
    """
    keys = _groups(table, model=False)
    rows = []
    for _, group in table.groupby(CASE_KEYS, sort=False):
        by_model = {row.model: index for index, row in group.iterrows()}
        for a, b in combinations(_ordered_models(by_model), 2):
            i, j = by_model[a], by_model[b]
            both = not (table.failed[i] or table.failed[j])
            rows.append(
                dict(
                    **_first(group, CASE_KEYS + keys),
                    model_a=a,
                    model_b=b,
                    same_candidate=(
                        float(table.candidate_id[i] == table.candidate_id[j])
                        if both
                        else np.nan
                    ),
                    shape_rmse=(
                        float(np.sqrt(np.mean((curves[i] - curves[j]) ** 2)))
                        if both
                        else np.nan
                    ),
                )
            )
    return pd.DataFrame(rows)


def agreement_summary(agreement):
    columns = ["n", "n_compared", "agreement_rate", "shape_rmse_mean"]
    if agreement.empty:  # a single selection model has no pairs
        return pd.DataFrame(columns=["model_a", "model_b", *columns])
    keys = _groups(agreement, model=False) + ["model_a", "model_b"]
    return (
        agreement.groupby(keys, dropna=False)
        .agg(
            n=("same_candidate", "size"),
            n_compared=("same_candidate", "count"),
            agreement_rate=("same_candidate", "mean"),
            shape_rmse_mean=("shape_rmse", "mean"),
        )
        .reset_index()
    )


def identified_models(table):
    """The selection model with the best held-out CV R^2, per case and split.

    Failed fits cannot win; a case with no successful fit identifies none.
    """
    keys = _groups(table, model=False)
    rows = []
    for _, group in table.groupby(CASE_KEYS, sort=False):
        ok = group[~group.failed.astype(bool) & np.isfinite(group.cv_r2)]
        winner = ok.model[ok.cv_r2.idxmax()] if len(ok) else "none"
        rows.append(
            dict(
                **_first(group, CASE_KEYS + keys + ["matched_model"]),
                identified_model=winner,
                correct=winner == group.matched_model.iloc[0],
            )
        )
    return pd.DataFrame(rows)


def identification_summary(identified):
    """Confusion counts and rates of generating mechanism by identified model."""
    keys = _groups(identified, model=False) + ["matched_model"]
    counts = (
        identified.groupby(keys + ["identified_model"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    totals = counts.groupby(keys, dropna=False).n.transform("sum")
    counts["rate"] = counts.n / totals
    return counts


def half_stability(table, curves):
    rows = []
    for (model, convention), group in table.groupby(["model", "convention"]):
        halves = group[group.split.isin(["half1", "half2"])].sort_values("split")
        if len(halves) != 2:
            continue
        a, b = curves[halves.index.to_numpy()]
        valid = np.isfinite(a).all() and np.isfinite(b).all()
        rows.append(
            dict(
                id=group.id.iloc[0],
                model=model,
                convention=convention,
                both_recovered=bool(valid),
                half_shape_correlation=(
                    float(np.corrcoef(a, b)[0, 1]) if valid else np.nan
                ),
            )
        )
    return rows


def _plot(table, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full = table[(table.split == "full") & (~table.failed)]
    mechanisms = list(table.mechanism.unique())
    fig, axes = plt.subplots(
        1, len(mechanisms), figsize=(5 * len(mechanisms), 4), squeeze=False
    )
    for ax, mechanism in zip(axes[0], mechanisms, strict=True):
        data = full[full.mechanism == mechanism]
        if not data.empty:
            data.groupby("model").curve_rmse.mean().plot.bar(ax=ax)
        ax.set_title(mechanism)
        ax.set_ylabel("HRF RMSE (successful fits)")
        ax.tick_params(axis="x", rotation=35)
    fig.suptitle(
        "Descriptive recovery overview\nSee summary.tsv for individual conditions",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _noise_rows(manifest, generation):
    rows = []
    family = manifest["case"]["noise"]
    for i, (diag, donor) in enumerate(
        zip(
            generation["noise_diagnostics"],
            generation["donor_diagnostics"],
            strict=True,
        )
    ):
        rho = manifest["profile"]["rho"] if family == "ar1" else 0.0
        expected = (
            donor["acf"]
            if family == "spectral"
            else rho ** np.arange(1, len(diag["acf"]) + 1)
        )
        power = np.array(diag["periodogram"])
        donor_power = np.array(donor["periodogram"])
        rows.append(
            dict(
                id=manifest["case"]["id"],
                run=i,
                noise=family,
                variance=diag["variance"],
                acf1=diag["acf"][0],
                donor_variance=donor["variance"],
                donor_rho=donor["acf"][0],
                expected_variance=(
                    donor["variance"]
                    if family == "spectral"
                    else manifest["profile"]["variance"]
                ),
                acf_rmse=float(
                    np.sqrt(np.mean((np.array(diag["acf"]) - expected) ** 2))
                ),
                spectral_relative_power_error=(
                    float(
                        np.linalg.norm(power - donor_power)
                        / np.linalg.norm(donor_power)
                    )
                    if family == "spectral" and np.linalg.norm(donor_power) > 0
                    else np.nan
                ),
            )
        )
    return rows


def _expanded_reports(table, crossed, destination):
    if crossed:
        cross = pd.concat(crossed, ignore_index=True)
        cross.to_csv(destination / "crossed_scores.tsv.gz", sep="\t", index=False)
        keys = GROUPS + [
            c
            for c in (
                "evaluation_model",
                "block",
                "gamma",
                "betas",
                "match_rt_rms",
                "run_coefficient_sd",
                "regressor_scaling",
                "generating_convention",
            )
            if c in cross
        ]
        cross_summary = (
            cross.groupby(keys, dropna=False)
            .agg(
                n=("failed", "size"),
                n_recovered=("contrast_error", "count"),
                contrast_bias=("contrast_error", "mean"),
                contrast_sd=("contrast_error", "std"),
                known_hrf_bias=("known_hrf_contrast_error", "mean"),
                selection_bias=("selection_contrast_error", "mean"),
            )
            .reset_index()
        )
        cross_summary["contrast_mcse"] = cross_summary.contrast_sd / np.sqrt(
            cross_summary.n_recovered
        )
        cross_summary.to_csv(destination / "crossed_summary.tsv", sep="\t", index=False)
    if "curve_rmse_excess" in table:
        table.groupby(
            GROUPS
            + [
                c
                for c in (
                    "block",
                    "gamma",
                    "betas",
                    "match_rt_rms",
                    "run_coefficient_sd",
                    "regressor_scaling",
                )
                if c in table
            ],
            dropna=False,
        ).curve_rmse_excess.agg(["count", "mean", "std"]).reset_index().to_csv(
            destination / "excess_recovery.tsv", sep="\t", index=False
        )


def build_report(source, destination):
    source, destination = Path(source), Path(destination)
    paths = sorted(p.parent for p in source.glob("case-*/COMPLETE.json"))
    if not paths:
        raise ValueError("no completed simulation cases")
    tables, provenance, noise, shapes, stability = [], [], [], [], []
    crossed, agreement = [], []
    for folder in paths:
        record = verify(folder)
        table = pd.read_csv(folder / "scores.tsv", sep="\t")
        tables.append(table)
        if (folder / "crossed_scores.tsv").exists():
            crossed.append(pd.read_csv(folder / "crossed_scores.tsv", sep="\t"))
        provenance.append(dict(case=folder.name, hashes=record))
        generation = json.loads((folder / "generation.json").read_text())
        manifest = json.loads((folder / "manifest.json").read_text())
        noise.extend(_noise_rows(manifest, generation))
        with np.load(folder / "hrfs.npz") as data:
            truth = data["truth"]
            stability.extend(half_stability(table, data["curves"]))
            agreement.append(model_agreement(table, data["curves"]))
            for index, row in table.iterrows():
                if row["split"] == "full" and len(shapes) < 200:
                    shapes.append(
                        dict(
                            id=row["id"],
                            model=row["model"],
                            convention=row["convention"],
                            truth=truth.tolist(),
                            estimated=data["curves"][index].tolist(),
                        )
                    )
    destination.mkdir(parents=True, exist_ok=True)
    table = pd.concat(tables, ignore_index=True)
    _expanded_reports(table, crossed, destination)
    atomic_text(
        destination / "summary.tsv", summarize(table).to_csv(sep="\t", index=False)
    )
    paired = paired_differences(table)
    agreement = pd.concat(agreement, ignore_index=True)
    identified = identified_models(table)
    for name, frame in (
        ("paired", paired),
        ("paired_summary", paired_summary(paired)),
        ("agreement_summary", agreement_summary(agreement)),
        ("identification", identified),
        ("identification_summary", identification_summary(identified)),
    ):
        atomic_text(destination / f"{name}.tsv", frame.to_csv(sep="\t", index=False))
    atomic_text(
        destination / "noise.tsv", pd.DataFrame(noise).to_csv(sep="\t", index=False)
    )
    atomic_text(
        destination / "stability.tsv",
        pd.DataFrame(
            stability,
            columns=[
                "id",
                "model",
                "convention",
                "both_recovered",
                "half_shape_correlation",
            ],
        ).to_csv(sep="\t", index=False),
    )
    table.to_csv(destination / "scores.tsv.gz", sep="\t", index=False)
    write_json(destination / "shapes.json", shapes)
    write_json(destination / "provenance.json", provenance)
    _plot(table, destination / "recovery.png")
    return table
