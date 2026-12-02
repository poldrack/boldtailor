"""Cross-session comparisons preserve spatial identity and matched observations."""

import importlib
import json

from matplotlib.figure import Figure
import nibabel as nib
import numpy as np
import pytest

from boldtailor.hrf_library import legacy_fingerprint


def api(module):
    try:
        return importlib.import_module("examples.bids_workflow.multisession_" + module)
    except ModuleNotFoundError:
        pytest.fail(f"Multi-session {module} is not implemented")


def test_loading_and_hrf_correlations_use_full_curves(saved_sessions):
    """Verify loading and HRF correlations use full curves."""
    root, sessions, library, brain = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    assert loaded["brain"] == brain
    result = api("analysis").analyze_sessions(loaded)
    expected = np.corrcoef(library.curves[0], library.curves[1])[0, 1]
    np.testing.assert_allclose(result["hrf"]["pairwise"][:, 0], [expected, 1, expected])
    np.testing.assert_allclose(result["hrf"]["pairwise"][:, 1], 1)
    assert np.isnan(result["hrf"]["pairwise"][:, 2]).all()
    summary = result["beta"]["OLS"]
    names = result["metrics"]
    np.testing.assert_allclose(
        summary["difference_mean"][names.index("mean_beta"), :2], [2, -2]
    )
    np.testing.assert_allclose(
        summary["difference_mean"][names.index("rt_r"), 0], -0.2, atol=1e-7
    )
    np.testing.assert_allclose(
        summary["difference_mean"][names.index("rt_abs_r"), 0], 0.2, atol=1e-7
    )
    np.testing.assert_array_equal(summary["valid_sessions"][:, 2], 0)


def test_paired_summary_uses_same_sessions_for_both_models():
    """Verify paired summary uses same sessions for both models."""
    canonical = np.array([[1.0, 2, np.nan], [3, np.nan, np.nan], [5, 8, np.nan]])
    optimized = np.array([[2.0, np.nan, np.nan], [np.nan, 4, np.nan], [8, 10, np.nan]])
    result = api("analysis").paired_summary(canonical, optimized)
    np.testing.assert_array_equal(result["valid_sessions"], [2, 1, 0])
    np.testing.assert_allclose(result["canonical_mean"], [3, np.nan, np.nan])
    np.testing.assert_allclose(result["optimized_mean"], [5, np.nan, np.nan])
    np.testing.assert_allclose(result["difference_mean"], [2, np.nan, np.nan])
    np.testing.assert_allclose(result["difference_sd"], [np.sqrt(2), np.nan, np.nan])
    np.testing.assert_allclose(result["positive_fraction"], [1, np.nan, np.nan])


def test_mean_peak_time_averages_session_peaks_and_exports_counts(saved_sessions):
    """Verify mean peak time averages session peaks and exports counts."""
    root, sessions, _, brain = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    loaded["records"][0]["hrf_indices"][1] = -1
    loaded["records"][2]["hrf_indices"][1] = np.nan
    result = api("analysis").analyze_sessions(loaded)
    # These library curves peak at 5.1 s (SPM) and 2.5 s (custom), not 6/3 s.
    expected = [12.7 / 3, 2.5, np.nan]
    np.testing.assert_allclose(result["hrf"]["peak_time_mean"], expected)
    paths = api("outputs").save_multisession(root, loaded, result)
    image = nib.load(next(p for p in paths if "HRF_stat-peaktime" in p.name))
    assert image.header.get_axis(1) == brain
    assert image.header.get_axis(0).name.tolist() == [
        "mean_peak_time_seconds",
        "valid_sessions",
    ]
    np.testing.assert_allclose(image.get_fdata()[0], expected, atol=1e-6)
    np.testing.assert_array_equal(image.get_fdata()[1], [3, 1, 0])
    metadata = json.loads(
        next(p for p in paths if p.name.endswith("_metadata.json")).read_text()
    )
    assert metadata["hrf_peak_time"]["units"] == "seconds"
    assert metadata["hrf_peak_time"]["minimum_sessions"] == 1


def test_loader_reads_each_sessions_optimized_glm_task_delta_r2(saved_sessions):
    """Verify each session record carries its optimized-HRF GLM task delta R2 map."""
    root, sessions, _, _ = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    np.testing.assert_allclose(
        loaded["records"][0]["task_delta_r2"], [0.01, 0.1, np.nan]
    )
    np.testing.assert_allclose(loaded["records"][1]["task_delta_r2"], [0.1, 0.1, np.nan])


def test_task_response_filter_drops_sessions_below_threshold(saved_sessions):
    """Verify session estimates with optimized GLM task delta R2 below the threshold
    are excluded from HRF, beta, and GLM summaries, and passing counts are kept."""
    root, sessions, library, _ = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    result = api("analysis").analyze_sessions(loaded, min_task_delta_r2=0.025)
    expected = np.corrcoef(library.curves[1], library.curves[0])[0, 1]
    np.testing.assert_allclose(
        result["hrf"]["pairwise"][:, 0], [np.nan, np.nan, expected]
    )
    np.testing.assert_allclose(result["hrf"]["pairwise"][:, 1], 1)
    np.testing.assert_allclose(result["hrf"]["peak_time_mean"][0], (2.5 + 5.1) / 2)
    np.testing.assert_array_equal(
        result["beta"]["OLS"]["valid_sessions"][:, 0], 2
    )
    np.testing.assert_array_equal(result["beta"]["OLS"]["valid_sessions"][:, 1], 3)
    np.testing.assert_array_equal(result["glm"]["valid_sessions"][:, 0], 2)
    response = result["task_response"]
    assert response["min_task_delta_r2"] == 0.025
    np.testing.assert_array_equal(response["passing_sessions"], [2, 3, 0])


def test_task_response_filter_is_off_without_a_threshold(saved_sessions):
    """Verify no threshold keeps every session estimate, including weak responses."""
    root, sessions, _, _ = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    result = api("analysis").analyze_sessions(loaded)
    assert np.isfinite(result["hrf"]["pairwise"][:, 0]).all()
    assert result["task_response"]["min_task_delta_r2"] is None
    np.testing.assert_array_equal(
        result["task_response"]["passing_sessions"], [3, 3, 0]
    )


def test_saved_metadata_records_the_task_response_filter(saved_sessions):
    """Verify aggregate metadata records the threshold and the map it was applied to."""
    root, sessions, _, brain = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    result = api("analysis").analyze_sessions(loaded, min_task_delta_r2=0.025)
    paths = api("outputs").save_multisession(root, loaded, result)
    metadata = json.loads(
        next(p for p in paths if p.name.endswith("_metadata.json")).read_text()
    )
    assert metadata["task_response_filter"]["min_task_delta_r2"] == 0.025
    assert "OptimizedGLM" in metadata["task_response_filter"]["source"]
    image = nib.load(next(p for p in paths if "Response_stat-sessions" in p.name))
    assert image.header.get_axis(1) == brain
    np.testing.assert_array_equal(image.get_fdata()[0], [2, 3, 0])


def test_glm_effect_means_match_sessions_and_export_units(saved_sessions):
    """Verify GLM effect means match sessions and export units."""
    root, sessions, _, brain = saved_sessions
    path = next((root / "sub-07" / sessions[2]).rglob("*OptimizedGLM_stat-effects*"))
    image = nib.load(path)
    values = image.get_fdata()
    values[1, 1] = np.nan
    nib.save(nib.Cifti2Image(values, header=image.header), path)
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    result = api("analysis").analyze_sessions(loaded)
    assert result["glm_metrics"] == ("task", "response_time_duration")
    expected = {
        "canonical_mean": [[11, -5, np.nan], [0.2, -0.3, np.nan]],
        "optimized_mean": [[13, -7, np.nan], [0.4, -0.6, np.nan]],
        "difference_mean": [[2, -2, np.nan], [0.2, -0.3, np.nan]],
        "valid_sessions": [[3, 3, 0], [3, 2, 0]],
    }
    for stat, values in expected.items():
        np.testing.assert_allclose(result["glm"][stat], values, atol=1e-7)
    paths = api("outputs").save_multisession(root, loaded, result)
    for stat, values in expected.items():
        saved = nib.load(next(p for p in paths if f"GLM_stat-{stat}." in p.name))
        assert saved.header.get_axis(1) == brain
        assert saved.header.get_axis(0).name.tolist() == [
            "task",
            "response_time_duration",
        ]
        np.testing.assert_allclose(saved.get_fdata(), values, atol=1e-7)
    meta = json.loads(
        next(p for p in paths if p.name.endswith("_metadata.json")).read_text()
    )
    assert meta["glm_units"] == {
        "task": "native signal units",
        "response_time_duration": "native signal units for an event of the reference duration",
    }
    sources = {row["path"] for row in meta["sources"]}
    assert str(path) in sources
    assert len([p for p in sources if "GLM_stat-effects" in p]) == 6


def test_loader_rejects_misaligned_grayordinates(saved_sessions):
    """Verify loader rejects misaligned grayordinates."""
    root, sessions, _, _ = saved_sessions
    path = next(
        (root / "sub-07" / sessions[1]).rglob("*CanonicalTrialOLS_stat-activation*")
    )
    image = nib.load(path)
    axis = nib.cifti2.BrainModelAxis.from_surface([2, 0, 3], 5, "CortexLeft")
    nib.save(
        nib.Cifti2Image(
            image.get_fdata(),
            header=nib.Cifti2Header.from_axes((image.header.get_axis(0), axis)),
        ),
        path,
    )
    with pytest.raises(ValueError, match="axis|grayordinate"):
        api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])


@pytest.mark.parametrize(
    "pattern", ["*CanonicalTrialOLS_stat-rsquared*", "*CanonicalGLM_stat-effects*"]
)
def test_loader_rejects_wrong_scalar_names(saved_sessions, pattern):
    """Verify loader rejects wrong scalar names."""
    root, sessions, _, brain = saved_sessions
    path = next((root / "sub-07" / sessions[0]).rglob(pattern))
    image = nib.load(path)
    nib.save(
        nib.Cifti2Image(
            image.get_fdata(),
            header=nib.Cifti2Header.from_axes(
                (nib.cifti2.ScalarAxis(["a", "b", "c"]), brain)
            ),
        ),
        path,
    )
    with pytest.raises(ValueError, match="map names"):
        api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])


def test_loader_rejects_incompatible_libraries_and_missing_results(saved_sessions):
    """Verify loader rejects incompatible libraries and missing results."""
    root, sessions, _, _ = saved_sessions
    path = next(
        (root / "sub-07" / sessions[0]).rglob("*_desc-boldtailor_metadata.json")
    )
    metadata = json.loads(path.read_text())
    metadata["library_fingerprint"] = "different"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="library"):
        api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    with pytest.raises(FileNotFoundError, match="ses-nsd99"):
        api("inputs").load_sessions(
            root, "sub-07", ["ses-nsd99", "ses-nsd98"], estimators=["OLS"]
        )


def test_at_least_two_distinct_sessions_are_required(saved_sessions):
    """Verify at least two distinct sessions are required."""
    root, sessions, _, _ = saved_sessions
    for selected in ([sessions[0]], [sessions[0], sessions[0]]):
        with pytest.raises(ValueError, match="two.*unique"):
            api("inputs").load_sessions(root, "sub-07", selected, estimators=["OLS"])


def test_loader_rejects_different_global_alpha_selection_percentiles(saved_sessions):
    """Verify loader rejects different global alpha selection percentiles."""
    root, sessions, _, _ = saved_sessions
    for i, session in enumerate(sessions):
        folder = root / "sub-07" / session / "func"
        for source in folder.glob("*TrialOLS_*.dscalar.nii"):
            source.with_name(
                source.name.replace("TrialOLS", "TrialRidgeCV")
            ).write_bytes(source.read_bytes())
        path = next(folder.glob("*_desc-boldtailor_metadata.json"))
        meta = json.loads(path.read_text())
        meta["settings"].update(ridge_mode="cv", ridge_percentile=50 if i == 0 else 90)
        path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="ridge_percentile"):
        api("inputs").load_sessions(root, "sub-07", sessions, estimators=["RidgeCV"])


def test_sessions_with_different_task_models_cannot_be_pooled(saved_sessions):
    """Verify sessions with different task models cannot be pooled."""
    root, sessions, _, _ = saved_sessions
    inputs = api("inputs")
    first, other = (
        inputs.load_one_session(root, "sub-07", s, ["OLS"]) for s in sessions[:2]
    )
    first["metadata"]["task_model_fingerprint"] = "1" * 64
    other["metadata"]["task_model_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="task_model_fingerprint"):
        inputs._compatible(first, other, ["OLS"])


def test_sessions_with_different_hrf_normalization_cannot_be_pooled(saved_sessions):
    """Verify sessions with different HRF normalization cannot be pooled."""
    root, sessions, _, _ = saved_sessions
    inputs = api("inputs")
    first, other = (
        inputs.load_one_session(root, "sub-07", s, ["OLS"]) for s in sessions[:2]
    )
    first["metadata"]["hrf_normalization"] = "peak_one_event_response"
    other["metadata"]["hrf_normalization"] = "discrete_sum_one"
    with pytest.raises(ValueError, match="hrf_normalization"):
        inputs._compatible(first, other, ["OLS"])


def _rename_rt_regressor(root, sessions, name):
    """Rewrite saved sessions so their RT regressor is ``name`` (None drops it)."""
    for session in sessions:
        folder = root / "sub-07" / session / "func"
        path = next(folder.glob("*_desc-boldtailor_metadata.json"))
        meta = json.loads(path.read_text())
        old = meta["regressors"]
        new = [name if r == "response_time_duration" else r for r in old]
        meta["regressors"] = [r for r in new if r is not None]
        path.write_text(json.dumps(meta))
        for effects in folder.glob("*GLM_stat-effects*"):
            image = nib.load(effects)
            keep = [i for i, r in enumerate(new) if r is not None]
            axes = (
                nib.cifti2.ScalarAxis(meta["regressors"]),
                image.header.get_axis(1),
            )
            nib.save(
                nib.Cifti2Image(
                    image.get_fdata()[keep], header=nib.Cifti2Header.from_axes(axes)
                ),
                effects,
            )


def test_rt_amplitude_sessions_report_the_rt_slope_and_its_units(saved_sessions):
    """ConsDurRTMod sessions pair the response_time slope, in units per second."""
    root, sessions, _, _ = saved_sessions
    _rename_rt_regressor(root, sessions, "response_time")
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    result = api("analysis").analyze_sessions(loaded)
    assert result["glm_metrics"] == ("task", "response_time")
    np.testing.assert_allclose(
        result["glm"]["canonical_mean"][1, :2], [0.2, -0.4], atol=1e-7
    )
    paths = api("outputs").save_multisession(root, loaded, result)
    meta = json.loads(
        next(p for p in paths if p.name.endswith("_metadata.json")).read_text()
    )
    assert meta["glm_units"] == {
        "task": "native signal units",
        "response_time": "native signal units per second",
    }


def test_sessions_with_different_rt_regressors_cannot_be_pooled(saved_sessions):
    """An RT-duration session and an RT-amplitude session are not paired."""
    root, sessions, _, _ = saved_sessions
    _rename_rt_regressor(root, sessions[1:2], "response_time")
    with pytest.raises(ValueError, match="GLM regressors"):
        api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])


def test_sessions_without_an_rt_regressor_are_rejected(saved_sessions):
    """ConsDurNoRT outputs have no RT effect to compare, so loading says so."""
    root, sessions, _, _ = saved_sessions
    _rename_rt_regressor(root, sessions, None)
    with pytest.raises(ValueError, match="response-time regressor"):
        api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])


@pytest.mark.parametrize(
    "regressor, key, title, units",
    [
        (
            "response_time_duration",
            "GLMResponseTimeDuration",
            "Mean RT-duration response",
            "Native signal units (reference-duration event)",
        ),
        (
            "response_time",
            "GLMResponseTime",
            "Mean RT effect",
            "Native signal units per second",
        ),
    ],
)
def test_glm_figures_name_the_rt_regressor_that_was_fitted(
    saved_sessions, monkeypatch, regressor, key, title, units
):
    """GLM figures are keyed, titled and labelled for the session RT regressor."""
    root, sessions, _, brain = saved_sessions
    if regressor != "response_time_duration":
        _rename_rt_regressor(root, sessions, regressor)
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    result = api("analysis").analyze_sessions(loaded)
    plots, calls = api("plots"), []

    def surface(maps, brain, meshes, *, label, title):
        calls.append((label, title, maps))
        figure = Figure()
        figure.subplots()
        return figure

    monkeypatch.setattr(plots, "comparison_surface", surface)
    figures = plots.glm_effect_figures(result, brain, meshes=None)
    assert list(figures) == ["GLMTask", key]
    label, shown, maps = calls[1]
    assert (label, shown) == (units, f"{title} across sessions: GLM coefficients")
    row = result["glm_metrics"].index(regressor)
    np.testing.assert_array_equal(
        maps["CanonicalGLM"], result["glm"]["canonical_mean"][row]
    )


def _rewrite_library(root, session, curves, fingerprint):
    base = root / f"sub-07/{session}/func/sub-07_{session}_task-nsdcore"
    npz = base.with_name(base.name + "_desc-HRF_library.npz")
    with np.load(npz) as archive:
        times = archive["times"]
    np.savez_compressed(npz, times=times, curves=curves)
    meta_path = base.with_name(base.name + "_desc-boldtailor_metadata.json")
    meta = json.loads(meta_path.read_text())
    meta["library_fingerprint"] = fingerprint
    meta_path.write_text(json.dumps(meta))


def test_platform_noise_in_saved_curves_with_a_legacy_fingerprint_loads(
    saved_sessions,
):
    """Accept curves within tolerance when metadata holds the pre-change curve-byte fingerprint."""
    root, sessions, library, _ = saved_sessions
    noisy = library.curves + 1e-13
    _rewrite_library(root, sessions[0], noisy, legacy_fingerprint(library, noisy))
    record = api("inputs").load_one_session(root, "sub-07", sessions[0], ["OLS"])
    assert record["library"].fingerprint == library.fingerprint


@pytest.mark.parametrize("case", ["curves", "fingerprint"])
def test_saved_library_beyond_tolerance_or_with_unknown_fingerprint_is_rejected(
    saved_sessions, case
):
    """Reject curves that differ by more than noise, and fingerprints matching neither form."""
    root, sessions, library, _ = saved_sessions
    curves = library.curves + (1e-3 if case == "curves" else 0.0)
    fingerprint = library.fingerprint if case == "curves" else "0" * 64
    _rewrite_library(root, sessions[0], curves, fingerprint)
    with pytest.raises(ValueError, match="inconsistent"):
        api("inputs").load_one_session(root, "sub-07", sessions[0], ["OLS"])


def test_default_grayordinate_has_the_strongest_consistent_task_response(
    saved_sessions,
):
    """Verify the default single-grayordinate view picks a location passing the task
    filter in the most sessions, then the highest median task delta R2."""
    root, sessions, _, _ = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    plots = api("plots")
    filtered = api("analysis").analyze_sessions(loaded, min_task_delta_r2=0.025)
    assert plots.choose_grayordinate(loaded, filtered) == 1
    for record in loaded["records"]:
        record["task_delta_r2"] = np.array([0.3, 0.1, np.nan])
    unfiltered = api("analysis").analyze_sessions(loaded)
    assert plots.choose_grayordinate(loaded, unfiltered) == 0
    assert plots.choose_grayordinate(loaded, unfiltered, requested=1) == 1


def test_grayordinate_choice_can_be_limited_to_labelled_regions(saved_sessions):
    """Verify a region restriction picks the strongest response within those labels,
    and returns None when no labelled grayordinate is available."""
    root, sessions, _, _ = saved_sessions
    loaded = api("inputs").load_sessions(root, "sub-07", sessions, estimators=["OLS"])
    plots = api("plots")
    for record in loaded["records"]:
        record["task_delta_r2"] = np.array([0.3, 0.1, np.nan])
    result = api("analysis").analyze_sessions(loaded)
    labels = np.array(["lateraloccipital", "rostralmiddlefrontal", "superiorfrontal"])
    regions = ("rostralmiddlefrontal", "superiorfrontal")
    choose = plots.choose_grayordinate
    assert choose(loaded, result, labels=labels, regions=regions) == 1
    assert choose(loaded, result, labels=labels, regions=("frontalpole",)) is None
