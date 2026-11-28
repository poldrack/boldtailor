"""Shape-bias metrics and the RT-model analyses built from CV fits."""

import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODELS = ["ConsDurNoRT", "RTDur", "ConsDurRTMod", "ConsDurRTDur"]


def _gaussian(peak, sigma, dip=0.0):
    from experiments.hrf_simulations.metrics import TIMES

    bump = np.exp(-0.5 * ((TIMES - peak) / sigma) ** 2)
    trough = dip * np.exp(-0.5 * ((TIMES - peak - 6) / 2.0) ** 2)
    return bump - trough


def test_shape_descriptors_match_analytic_gaussians():
    """Peak, width, onset and undershoot follow the closed-form Gaussian values."""
    from experiments.hrf_simulations.metrics import shape_descriptors

    sigma = 1.5
    result = shape_descriptors(_gaussian(6.0, sigma))
    assert result["peak_time"] == pytest.approx(6.0)
    assert result["fwhm"] == pytest.approx(2 * np.sqrt(2 * np.log(2)) * sigma, abs=0.01)
    onset = 6.0 - sigma * np.sqrt(2 * np.log(10))
    assert result["onset"] == pytest.approx(onset, abs=0.01)
    assert result["undershoot"] == pytest.approx(0.0, abs=1e-6)
    dipped = shape_descriptors(_gaussian(6.0, sigma, dip=0.25))
    assert dipped["undershoot"] == pytest.approx(0.25, abs=0.01)


def test_recovery_reports_signed_shape_biases(monkeypatch):
    """Biases are selected minus truth; failed fits keep NaN biases."""
    from experiments.hrf_simulations import metrics

    curves = {"slow": _gaussian(7.0, 2.0), "fast": _gaussian(5.0, 1.0, dip=0.2)}
    monkeypatch.setattr(metrics, "curve", lambda candidate: curves[candidate])
    monkeypatch.setattr(metrics, "_candidate_id", lambda candidate: 0)
    result = metrics.recovery("slow", "fast")
    expected = {
        k: metrics.shape_descriptors(curves["slow"])[k]
        - metrics.shape_descriptors(curves["fast"])[k]
        for k in ("fwhm", "onset", "undershoot")
    }
    assert result["fwhm_bias"] == pytest.approx(expected["fwhm"])
    assert result["onset_bias"] == pytest.approx(expected["onset"])
    assert result["undershoot_bias"] == pytest.approx(expected["undershoot"])
    assert result["peak_bias_seconds"] == pytest.approx(2.0)
    failed = metrics.recovery(None, "fast")
    assert all(np.isnan(failed[f"{k}_bias"]) for k in ("fwhm", "onset", "undershoot"))


def _fits():
    """One case, two conventions; candidate IDs and CV scores chosen by hand."""
    rows = []
    for convention, ids, scores in (
        ("brief", [3, 3, 7, 3], [0.20, 0.25, 0.30, np.nan]),
        ("stimulus", [1, 2, 2, 2], [0.40, 0.10, 0.35, 0.38]),
    ):
        for model, cid, score in zip(MODELS, ids, scores, strict=True):
            rows.append(
                dict(
                    id="case",
                    session=11,
                    truth="canonical",
                    mechanism="amplitude",
                    noise="white",
                    snr=1.0,
                    repeat=0,
                    convention=convention,
                    split="full",
                    model=model,
                    matched_model="ConsDurRTMod",
                    candidate_id=cid,
                    failed=np.isnan(score),
                    cv_r2=score,
                )
            )
    table = pd.DataFrame(rows)
    curves = np.array([np.full(5, float(c)) for c in table.candidate_id])
    curves[table.failed.to_numpy()] = np.nan
    return table, curves


def test_agreement_compares_every_pair_of_selection_models():
    """Pairs agree when they pick the same candidate; failures are not agreement."""
    from experiments.hrf_simulations.reporting import model_agreement

    table, curves = _fits()
    agreement = model_agreement(table, curves).set_index(
        ["convention", "model_a", "model_b"]
    )
    assert len(agreement) == 2 * 6
    assert agreement.loc[("brief", "ConsDurNoRT", "RTDur"), "same_candidate"]
    assert not agreement.loc[("brief", "ConsDurNoRT", "ConsDurRTMod"), "same_candidate"]
    assert agreement.loc[("brief", "ConsDurNoRT", "ConsDurRTMod"), "shape_rmse"] == 4.0
    failed = agreement.loc[("brief", "ConsDurNoRT", "ConsDurRTDur")]
    assert np.isnan(failed.same_candidate) and np.isnan(failed.shape_rmse)


def test_identification_picks_the_model_with_the_best_held_out_score():
    """The winning RT model has the highest CV R^2 among successful fits."""
    from experiments.hrf_simulations.reporting import identified_models

    table, _ = _fits()
    winners = identified_models(table).set_index("convention")
    assert winners.loc["brief", "identified_model"] == "ConsDurRTMod"
    assert winners.loc["stimulus", "identified_model"] == "ConsDurNoRT"
    assert winners.loc["brief", "correct"]
    assert not winners.loc["stimulus", "correct"]


def test_report_writes_rt_model_tables(tmp_path):
    """The smoke report holds the RT-model analysis tables and shape biases."""
    from experiments.hrf_simulations.cli import main

    main(["smoke", "--output", str(tmp_path)])
    report = tmp_path / "report"
    summary = pd.read_csv(report / "summary.tsv", sep="\t")
    for name in ("peak_bias_mean", "fwhm_bias_mean", "onset_bias_mean"):
        assert name in summary
    agreement = pd.read_csv(report / "agreement_summary.tsv", sep="\t")
    assert set(agreement.model_a) | set(agreement.model_b) == set(MODELS)
    identification = pd.read_csv(report / "identification_summary.tsv", sep="\t")
    assert identification.n.sum() > 0
    paired = pd.read_csv(report / "paired_summary.tsv", sep="\t")
    assert "curve_rmse_minus_matched_mean" in paired


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_results_notebook_runs_on_a_smoke_report(tmp_path, monkeypatch):
    """The notebook source executes end to end against a fresh report."""
    from experiments.hrf_simulations.cli import main

    main(["smoke", "--output", str(tmp_path)])
    monkeypatch.setenv("HRF_SIM_REPORT", str(tmp_path / "report"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    runpy.run_path(str(Path(__file__).with_name("results.py")), run_name="__main__")
