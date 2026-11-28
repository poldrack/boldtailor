import warnings

import numpy as np
import pandas as pd
import pytest
from nilearn.glm import compute_contrast
from nilearn.glm.contrasts import expression_to_contrast_vector
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
from nilearn.glm.first_level.hemodynamic_models import glover_hrf

from boldtailor.data import from_arrays
from boldtailor.fit import fit, task_delta_r2
from boldtailor.model import ModelSpec
from boldtailor.provenance import RunSources, SourceRef
from boldtailor.results import make_task_delta_r2_result
from tests.oracles import SHARED_DELTA_ACTIVITY_KEYS, replace_indices
from tests.oracles import (
    peak_design_matrix,
    nilearn_original_space_r2,
    nilearn_pooled_ols_r2,
)


def _delta_r2_sources(*, signal_byte_size=4096) -> tuple[RunSources, ...]:
    return (
        RunSources(
            signal=SourceRef(
                role="signal",
                uri="sub-01/func/sub-01_task-delta_run-01_bold.tsv",
                media_type="text/tab-separated-values",
                byte_size=signal_byte_size,
                modified_at="2026-08-09T12:00:00Z",
            ),
            events=SourceRef(
                role="events",
                uri="sub-01/func/sub-01_task-delta_run-01_events.tsv",
                media_type="text/tab-separated-values",
                byte_size=1024,
                modified_at="2026-08-09T12:01:00Z",
            ),
            confounds=SourceRef(
                role="confounds",
                uri="sub-01/func/sub-01_task-delta_run-01_confounds.tsv",
                media_type="text/tab-separated-values",
                byte_size=2048,
                modified_at="2026-08-09T12:02:00Z",
            ),
        ),
    )


@pytest.fixture(scope="module")
def delta_r2_problem():
    rng = np.random.default_rng(20260809)
    n_scans = 100
    frame_times = np.arange(n_scans) * 1.5
    onsets = np.arange(3.0, 138.0, 6.0)
    events = pd.DataFrame(
        {
            "onset": onsets,
            "duration": np.full(onsets.shape, 1.5),
            "trial_type": np.resize(["face", "house"], onsets.shape),
        }
    )
    confounds = pd.DataFrame(
        {"motion_x": np.sin(np.linspace(0.0, 4.0 * np.pi, n_scans))}
    )
    model = ModelSpec(
        contrasts={"face_gt_house": "face - house"},
        confounds=("motion_x",),
        drift_model="cosine",
        high_pass=0.01,
        noise_model="ar1",
    )
    design = peak_design_matrix(
        frame_times,
        events=events,
        hrf_model=model.hrf_model,
        drift_model=model.drift_model,
        high_pass=model.high_pass,
        drift_order=model.drift_order,
        add_regs=confounds,
        min_onset=model.min_onset,
        oversampling=model.oversampling,
    )
    coefficients = np.zeros((design.shape[1], 4))
    coefficients[design.columns.get_loc("face")] = [2.5, 2.0, 3.0, 2.2]
    coefficients[design.columns.get_loc("house")] = [-1.5, -2.0, -1.0, -2.5]
    coefficients[design.columns.get_loc("motion_x")] = [0.5, -0.4, 0.3, -0.2]
    coefficients[design.columns.get_loc("constant")] = [10.0, 12.0, 8.0, 9.0]
    signals = design.to_numpy() @ coefficients
    signals += rng.normal(0.0, 0.15, signals.shape)
    data = from_arrays(
        signals,
        events,
        frame_times=frame_times,
        confounds=confounds,
        sources=_delta_r2_sources(),
    )
    return data, model, fit(data, model)


def _nilearn_contrast(signals, design, noise_model):
    labels, regression_results = run_glm(
        signals,
        design.to_numpy(),
        noise_model=noise_model,
    )
    vector = expression_to_contrast_vector("face - house", design.columns)
    return compute_contrast(
        labels,
        regression_results,
        vector,
        stat_type="t",
    )


def _full_ols_designs(data, model):
    return tuple(
        peak_design_matrix(
            frame_times,
            events=events,
            hrf_model=model.hrf_model,
            drift_model=model.drift_model,
            high_pass=model.high_pass,
            drift_order=model.drift_order,
            add_regs=confounds.loc[:, list(model.confounds)],
            min_onset=model.min_onset,
            oversampling=model.oversampling,
        )
        for frame_times, events, confounds in zip(
            data.frame_times,
            data.events,
            data.confounds,
            strict=True,
        )
    )


def _nuisance_ols_designs(data, model):
    return tuple(
        make_first_level_design_matrix(
            frame_times,
            events=None,
            hrf_model=None,
            drift_model=model.drift_model,
            high_pass=model.high_pass,
            drift_order=model.drift_order,
            add_regs=confounds.loc[:, list(model.confounds)],
            min_onset=model.min_onset,
            oversampling=model.oversampling,
        )
        for frame_times, confounds in zip(
            data.frame_times,
            data.confounds,
            strict=True,
        )
    )


@pytest.mark.integration
def test_fit_matches_nilearn_ols_contrast(single_run_problem):
    """Verify fit matches Nilearn OLS contrast."""
    signals, events, design, model = single_run_problem

    result = fit(from_arrays(signals, events, tr=2.0), model)
    expected = _nilearn_contrast(signals, design, "ols")

    np.testing.assert_allclose(result.effect("face_gt_house"), expected.effect_size())
    np.testing.assert_allclose(
        result.variance("face_gt_house"), expected.effect_variance()
    )
    np.testing.assert_allclose(result.stat("face_gt_house"), expected.stat())
    np.testing.assert_allclose(result.z_score("face_gt_house"), expected.z_score())
    np.testing.assert_allclose(
        result.one_sided_p_value("face_gt_house"),
        expected.p_value(),
    )
    assert result.contrast_names == ("face_gt_house",)


@pytest.mark.integration
def test_fit_matches_nilearn_ar1_contrast(single_run_problem):
    """Verify fit matches Nilearn AR(1) contrast."""
    signals, events, design, _ = single_run_problem
    model = ModelSpec(
        contrasts={"face_gt_house": "face - house"},
        drift_model=None,
        noise_model="ar1",
    )

    result = fit(from_arrays(signals, events, tr=2.0), model)
    expected = _nilearn_contrast(signals, design, "ar1")

    np.testing.assert_allclose(result.effect("face_gt_house"), expected.effect_size())
    np.testing.assert_allclose(
        result.variance("face_gt_house"), expected.effect_variance()
    )
    np.testing.assert_allclose(result.stat("face_gt_house"), expected.stat())


@pytest.mark.parametrize("noise_model", ["ols", "ar1"])
def test_fit_accepts_zero_sst_features_without_inference_warnings(
    single_run_problem,
    noise_model,
):
    """Verify fit accepts zero SST features without inference warnings."""
    signals, events, design, _ = single_run_problem
    varying = signals[:, :1]
    mixed = np.column_stack(
        (
            varying[:, 0],
            np.zeros(len(signals)),
            np.full(len(signals), 5.0),
        )
    )
    model = ModelSpec(
        contrasts={"face_gt_house": {"face": 1.0, "house": -1.0}},
        drift_model=None,
        noise_model=noise_model,
    )
    expected = _nilearn_contrast(varying, design, noise_model)
    expected_r2 = nilearn_original_space_r2(varying, design, noise_model)[0]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = fit(from_arrays(mixed, events, tr=2.0), model)

    name = "face_gt_house"
    np.testing.assert_allclose(result.effect(name)[0], expected.effect_size()[0])
    np.testing.assert_allclose(
        result.variance(name)[0],
        expected.effect_variance()[0],
    )
    np.testing.assert_allclose(result.stat(name)[0], expected.stat()[0])
    np.testing.assert_allclose(result.z_score(name)[0], expected.z_score()[0])
    np.testing.assert_allclose(
        result.one_sided_p_value(name)[0],
        expected.p_value()[0],
    )
    for values in (result.run_r2[0], result.r2):
        np.testing.assert_allclose(values[0], expected_r2)
        assert np.isnan(values[1:]).all()
    for accessor in ("effect", "variance", "stat", "z_score", "one_sided_p_value"):
        values = getattr(result, accessor)(name)
        assert np.isnan(values[1:]).all(), accessor


def test_feature_constant_in_one_run_has_undefined_contrasts(single_run_problem):
    """Verify feature constant in one run has undefined contrasts."""
    signals, events, _, _ = single_run_problem
    first = np.column_stack([signals[:, 0], signals[:, 0] * 0.5 + 1.0])
    second = first.copy()
    second[:, 1] = 7.0
    model = ModelSpec(
        contrasts={"face_gt_house": {"face": 1.0, "house": -1.0}},
        drift_model=None,
        noise_model="ols",
    )
    result = fit(from_arrays([first, second], [events, events], tr=2.0), model)
    assert np.isfinite(result.stat("face_gt_house")[0])
    assert np.isnan(result.stat("face_gt_house")[1])
    assert np.isnan(result.effect("face_gt_house")[1])


def test_fit_rejects_run_without_positive_residual_degrees_of_freedom(
    single_run_problem,
):
    """Verify fit rejects run without positive residual degrees of freedom."""
    signals, events, _, _ = single_run_problem
    saturated_times = np.array([0.0, 2.0])
    saturated_events = pd.DataFrame(
        {
            "onset": [0.0],
            "duration": [1.0],
            "trial_type": ["face"],
        }
    )
    saturated_design = peak_design_matrix(
        saturated_times,
        events=saturated_events,
        hrf_model="glover",
        drift_model=None,
        min_onset=-24.0,
    )
    saturated_signals = saturated_design.to_numpy() @ np.array([[1.0], [2.0]])
    model = ModelSpec(
        contrasts={"face": {"face": 1.0}},
        drift_model=None,
        noise_model="ols",
    )

    assert saturated_design.shape == (2, 2)
    assert np.linalg.matrix_rank(saturated_design) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            ValueError,
            match="run 1.*residual degrees of freedom.*0",
        ):
            fit(
                from_arrays(
                    (signals[:, :1], saturated_signals),
                    (events, saturated_events),
                    frame_times=(np.arange(30) * 2.0, saturated_times),
                ),
                model,
            )


def test_fit_returns_readonly_arrays(single_run_problem):
    """Verify fit returns read-only arrays."""
    signals, events, design, model = single_run_problem

    result = fit(from_arrays(signals, events, tr=2.0), model)
    coefficients = np.linalg.lstsq(design.to_numpy(), signals, rcond=None)[0]
    prediction = design.to_numpy() @ coefficients
    residual_sum = np.sum((signals - prediction) ** 2, axis=0)
    total_sum = np.sum((signals - signals.mean(axis=0)) ** 2, axis=0)
    expected_r2 = 1.0 - residual_sum / total_sum

    assert result.r2.shape == (2,)
    np.testing.assert_allclose(result.r2, expected_r2)
    assert len(result.run_r2) == 1
    np.testing.assert_allclose(result.run_r2[0], expected_r2)
    arrays = (
        result.r2,
        result.run_r2[0],
        result.effect("face_gt_house"),
        result.variance("face_gt_house"),
        result.stat("face_gt_house"),
        result.z_score("face_gt_house"),
        result.one_sided_p_value("face_gt_house"),
    )
    for values in arrays:
        assert type(values) is np.ndarray
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0


def test_fit_owns_designs_and_exposes_immutable_provenance(single_run_problem):
    """Verify fit owns designs and exposes immutable provenance."""
    signals, events, _, model = single_run_problem
    result = fit(from_arrays(signals, events, tr=2.0), model)

    returned = result.design_matrices[0]
    returned.iloc[0, 0] = -99.0

    assert result.design_matrices[0].iloc[0, 0] != -99.0
    assert result.design_provenance[0]["excluded_event_count"] == 0
    assert result.design_provenance[0]["min_onset_cutoff"] == -24.0
    with pytest.raises(TypeError):
        result.design_provenance[0]["excluded_event_count"] = 3


def test_fit_extends_input_provenance_and_exposes_result_provenance(
    single_run_problem, complete_sources
):
    """Verify fit extends input provenance and exposes result provenance."""
    signals, events, _, model = single_run_problem
    data = from_arrays(signals, events, tr=2.0, sources=complete_sources(1))
    before = data.provenance.to_dict()

    first = fit(data, model)
    second = fit(data, model)

    assert data.provenance.to_dict() == before
    assert first.provenance.to_dict()["sources"] == before["sources"]
    assert first.provenance.execution_id != data.provenance.execution_id
    assert second.provenance.execution_id != first.provenance.execution_id
    assert len(first.provenance.activities) == len(data.provenance.activities) + 1
    assert [activity["name"] for activity in first.provenance.activities] == [
        "normalize",
        "fit",
    ]


def test_fit_analysis_fingerprint_depends_on_data_and_model(
    single_run_problem, complete_sources
):
    """Verify fit analysis fingerprint depends on data and model."""
    signals, events, _, model = single_run_problem
    data = from_arrays(signals, events, tr=2.0, sources=complete_sources(1))

    same = fit(
        data,
        ModelSpec(
            contrasts={"face_gt_house": {"face": 1.0, "house": -1.0}},
            drift_model=None,
            noise_model="ols",
            event_scaling="peak",
        ),
    )
    changed = fit(
        data,
        ModelSpec(
            contrasts={"face_gt_house": {"face": 1.0, "house": -1.0}},
            drift_model=None,
            noise_model="ar1",
            event_scaling="peak",
        ),
    )
    anonymous = fit(from_arrays(signals, events, tr=2.0), model)

    assert same.provenance.analysis_fingerprint is not None
    assert (
        same.provenance.analysis_fingerprint
        == fit(data, model).provenance.analysis_fingerprint
    )
    assert (
        changed.provenance.analysis_fingerprint != same.provenance.analysis_fingerprint
    )
    assert anonymous.provenance.analysis_fingerprint is None
    assert any(
        warning["code"] == "provenance_quality"
        for warning in anonymous.provenance.warnings
    )


def test_fit_serializes_model_spec_and_run_diagnostics(
    single_run_problem, complete_sources
):
    """Verify fit serializes model spec and run diagnostics."""
    signals, events, _, _ = single_run_problem
    signals = signals.copy()
    signals[0, 0] = 987654.5
    confounds = pd.DataFrame({"motion_x": np.linspace(-1.0, 1.0, len(events) * 5)})
    model = ModelSpec(
        contrasts={
            "face_gt_house": "face_glover_hrf - house_glover_hrf",
            "face_only": {"face_glover_hrf": 1.0},
        },
        confounds=("motion_x",),
        hrf_model=glover_hrf,
        drift_model="cosine",
        high_pass=0.02,
        oversampling=20,
        min_onset=-10.0,
        noise_model="ols",
    )

    result = fit(
        from_arrays(
            signals, events, tr=2.0, confounds=confounds, sources=complete_sources(1)
        ),
        model,
    )
    activity = result.provenance.to_dict()["activities"][-1]
    run = activity["runs"][0]
    serialized = result.provenance.canonical_json()

    assert activity["model"] == {
        "contrasts": {
            "face_gt_house": {
                "kind": "expression",
                "value": "face_glover_hrf - house_glover_hrf",
            },
            "face_only": {
                "kind": "weights",
                "weights": {"face_glover_hrf": 1.0},
            },
        },
        "confounds": ["motion_x"],
        "hrf_model": {
            "kind": "callable",
            "module": "nilearn.glm.first_level.hemodynamic_models",
            "qualname": "glover_hrf",
        },
        "drift_model": "cosine",
        "high_pass": 0.02,
        "drift_order": 1,
        "oversampling": 20,
        "min_onset": -10.0,
        "noise_model": "ols",
    }
    assert run["timing_source"] == "tr"
    assert run["n_scans"] == signals.shape[0]
    assert run["n_features"] == signals.shape[1]
    assert run["design_columns"] == list(result.design_matrices[0].columns)
    assert run["design_rank"] == int(
        np.linalg.matrix_rank(result.design_matrices[0].to_numpy())
    )
    assert (
        run["residual_dof"] == result.design_matrices[0].shape[0] - run["design_rank"]
    )
    assert run["excluded_event_count"] == 0
    assert run["min_onset_cutoff"] == -10.0
    assert "987654.5" not in serialized
    assert "signals" not in serialized
    assert "design_values" not in serialized
    assert "feature_diagnostics" not in serialized
    assert "effect_size" not in serialized


def test_fit_marks_local_callable_hrf_as_partially_reproducible(
    single_run_problem, complete_sources
):
    """Verify fit marks local callable HRF as partially reproducible."""
    signals, events, _, _ = single_run_problem

    def local_hrf(frame_times, oversampling=50):
        return np.asarray(glover_hrf(2.0, oversampling=oversampling))

    model = ModelSpec(
        contrasts={"face_gt_house": {"face_local_hrf": 1.0, "house_local_hrf": -1.0}},
        hrf_model=local_hrf,
        drift_model=None,
        noise_model="ols",
    )

    result = fit(
        from_arrays(signals, events, tr=2.0, sources=complete_sources(1)),
        model,
    )
    activity = result.provenance.activities[-1]
    serialized = result.provenance.canonical_json()

    assert activity["model"]["hrf_model"] == {
        "kind": "callable",
        "reproducibility": "partial",
    }
    assert any(
        "callable" in warning["message"] for warning in result.provenance.warnings
    )
    assert "local_hrf" not in str(activity["model"]["hrf_model"])
    assert "<function" not in serialized
    assert "0x" not in serialized


def test_task_delta_r2_compares_complete_and_nuisance_models(delta_r2_problem):
    """Verify task delta R-squared compares complete and nuisance models."""
    data, model, full_result = delta_r2_problem

    comparison = task_delta_r2(data, model, full_result)
    expected_full_ols_r2 = nilearn_pooled_ols_r2(
        data.signals,
        _full_ols_designs(data, model),
    )
    expected_nuisance_ols_r2 = nilearn_pooled_ols_r2(
        data.signals,
        _nuisance_ols_designs(data, model),
    )
    expected_raw = expected_full_ols_r2 - expected_nuisance_ols_r2

    np.testing.assert_allclose(comparison.full_r2, expected_full_ols_r2)
    np.testing.assert_allclose(comparison.nuisance_r2, expected_nuisance_ols_r2)
    np.testing.assert_allclose(comparison.raw_delta_r2, expected_raw)
    assert np.all(comparison.raw_delta_r2 >= -1e-12)
    np.testing.assert_allclose(comparison.delta_r2, np.maximum(expected_raw, 0.0))
    assert comparison.negative_voxel_count == int(
        np.count_nonzero(comparison.raw_delta_r2 < 0.0)
    )
    assert comparison.raw_min == pytest.approx(comparison.raw_delta_r2.min())

    arrays = (
        comparison.full_r2,
        comparison.nuisance_r2,
        comparison.raw_delta_r2,
        comparison.delta_r2,
    )
    assert {values.shape for values in arrays} == {(data.n_features,)}
    for values in arrays:
        assert values.ndim == 1
        assert values.dtype == np.dtype("float64")
        assert values.flags.owndata is True
        assert not np.shares_memory(values, full_result.r2)
        assert type(values) is np.ndarray
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0

    returned = comparison.nuisance_design_matrices[0]
    returned.iloc[0, 0] = -99.0
    assert comparison.nuisance_design_matrices[0].iloc[0, 0] != -99.0


@pytest.mark.parametrize(
    ("full", "nuisance"),
    [
        (np.array([]), np.array([])),
        (np.ones((1, 1)), np.ones(1)),
        (np.ones(2), np.ones(1)),
        (np.array([np.nan]), np.zeros(1)),
        (np.zeros(1), np.array([np.inf])),
    ],
)
def test_make_task_delta_r2_result_rejects_invalid_inputs(
    delta_r2_problem,
    full,
    nuisance,
):
    """Verify make task delta R-squared result rejects invalid inputs."""
    _, _, full_result = delta_r2_problem

    with pytest.raises(ValueError):
        make_task_delta_r2_result(
            full_r2=full,
            nuisance_r2=nuisance,
            nuisance_designs=(pd.DataFrame({"constant": [1.0]}),),
            provenance=full_result.provenance,
        )


def test_make_task_delta_r2_result_rejects_overflow_without_warning(
    delta_r2_problem,
):
    """Verify make task delta R-squared result rejects overflow without warning."""
    _, _, full_result = delta_r2_problem
    maximum = np.finfo(np.float64).max

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            ValueError,
            match="derived delta r-squared values must be finite",
        ):
            make_task_delta_r2_result(
                full_r2=np.array([maximum]),
                nuisance_r2=np.array([-maximum]),
                nuisance_designs=(pd.DataFrame({"constant": [1.0]}),),
                provenance=full_result.provenance,
            )


@pytest.mark.parametrize(
    "nuisance_design",
    [
        pd.DataFrame({"payload": [{"nested": [1.0]}]}),
        pd.DataFrame({"constant": [np.nan]}),
    ],
    ids=("nested-object", "nonfinite"),
)
def test_make_task_delta_r2_result_rejects_nonfinite_or_nonnumeric_nuisance_designs(
    delta_r2_problem,
    nuisance_design,
):
    """Verify make task delta R-squared result rejects nonfinite or nonnumeric nuisance
    designs.
    """
    _, _, full_result = delta_r2_problem

    with pytest.raises(
        ValueError,
        match="nuisance designs must be finite numeric matrices",
    ):
        make_task_delta_r2_result(
            full_r2=np.array([0.4]),
            nuisance_r2=np.array([0.2]),
            nuisance_designs=(nuisance_design,),
            provenance=full_result.provenance,
        )


def test_task_delta_r2_rejects_full_result_for_changed_model(delta_r2_problem):
    """Verify task delta R-squared rejects full result for changed model."""
    data, model, full_result = delta_r2_problem
    changed_model = ModelSpec(
        contrasts=model.contrasts,
        confounds=model.confounds,
        drift_model=model.drift_model,
        high_pass=model.high_pass,
        noise_model="ols",
    )

    with pytest.raises(ValueError, match="provenance identity"):
        task_delta_r2(data, changed_model, full_result)


def test_task_delta_r2_rejects_full_result_for_changed_data(delta_r2_problem):
    """Verify task delta R-squared rejects full result for changed data."""
    data, model, full_result = delta_r2_problem
    changed_data = from_arrays(
        data.signals,
        data.events,
        frame_times=data.frame_times,
        confounds=data.confounds,
        sources=_delta_r2_sources(signal_byte_size=4097),
    )

    with pytest.raises(ValueError, match="provenance identity"):
        task_delta_r2(changed_data, model, full_result)


def test_task_delta_r2_succeeds_with_anonymous_in_memory_data(delta_r2_problem):
    """Verify task delta R-squared succeeds with anonymous in-memory data."""
    data, model, _ = delta_r2_problem
    anonymous = from_arrays(
        data.signals,
        data.events,
        frame_times=data.frame_times,
        confounds=data.confounds,
    )
    anonymous_result = fit(anonymous, model)
    result = task_delta_r2(anonymous, model, anonymous_result)
    assert result.delta_r2 is not None


def test_task_delta_r2_records_parent_model_and_diagnostics(delta_r2_problem):
    """Verify task delta R-squared records parent model and diagnostics."""
    data, model, full_result = delta_r2_problem

    comparison = task_delta_r2(data, model, full_result)
    activity = comparison.provenance.to_dict()["activities"][-1]

    assert set(activity) >= SHARED_DELTA_ACTIVITY_KEYS
    assert activity["undefined_features"] == 0
    assert activity["name"] == "task_delta_r2"
    assert (
        activity["parent_analysis_fingerprint"]
        == full_result.provenance.analysis_fingerprint
    )
    assert activity["definition"] == "full_r2 - nuisance_r2"
    assert activity["clip_below_zero"] is True
    assert activity["diagnostic_noise_model"] == "ols"
    assert activity["inferential_noise_model"] == "ar1"
    assert activity["nuisance_model"]["events"] is False
    assert activity["nuisance_model"]["noise_model"] == "ols"
    assert activity["clip_policy"] == "numerical_roundoff_guard"
    assert activity["diagnostics"]["negative_voxel_count"] == (
        comparison.negative_voxel_count
    )
    assert activity["runs"][0]["design_columns"] == list(
        comparison.nuisance_design_matrices[0].columns
    )
    serialized = comparison.provenance.canonical_json()
    assert "design_values" not in serialized
    assert "signals" not in serialized


def _assert_constant_feature_undefined(result, name, index):
    for accessor in ("effect", "variance", "stat", "z_score", "one_sided_p_value"):
        assert np.isnan(getattr(result, accessor)(name)[index]), accessor
    assert np.isnan(result.run_r2[0][index])
    assert np.isnan(result.r2[index])


@pytest.mark.parametrize(
    ("value", "dtype", "noise_model"),
    [(0.1, np.float64, "ar1"), (123.456, np.float32, "ols")],
)
def test_rounding_level_constants_are_undefined(
    single_run_problem, value, dtype, noise_model
):
    """Verify rounding level constants are undefined."""
    signals, events, _, _ = single_run_problem
    mixed = np.column_stack([signals[:, 0], np.full(len(signals), value)])
    model = ModelSpec(
        contrasts={"face_gt_house": {"face": 1.0, "house": -1.0}},
        drift_model=None,
        noise_model=noise_model,
    )
    data = from_arrays(mixed.astype(dtype), events, tr=2.0)
    result = fit(data, model)
    _assert_constant_feature_undefined(result, "face_gt_house", 1)
    assert np.isfinite(result.stat("face_gt_house")[0])


@pytest.mark.parametrize("hrf_name", ["spm", "glover"])
def test_plain_string_hrf_designs_use_peak_kernels(single_run_problem, hrf_name):
    """Verify plain string HRF designs use peak kernels."""
    from dataclasses import replace

    from tests.oracles import oracle_event_scales, peak_kernel

    signals, events, _, model = single_run_problem
    model = model.replace(hrf_model=hrf_name)
    data = from_arrays(signals, events, frame_times=np.arange(30) * 2.0)
    design = fit(data, model).design_matrices[0]
    assert list(design.columns) == ["face", "house", "constant"]
    scales = oracle_event_scales(
        peak_kernel(hrf_name), events.onset, events.duration, np.arange(30) * 2.0
    )
    expected = make_first_level_design_matrix(
        np.arange(30) * 2.0,
        events=events.assign(modulation=scales),
        hrf_model=peak_kernel(hrf_name),
        drift_model=None,
        min_onset=-24.0,
    )
    np.testing.assert_allclose(design.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_canonical_selection_and_plain_spm_fit_agree_in_scale(selected_fixture):
    """Verify canonical selection and plain spm fit agree in scale."""
    from boldtailor.model import TaskModel

    data, selection = selected_fixture
    canonical_only = replace_indices(selection, np.zeros(data.n_features, dtype=int))
    model = ModelSpec(
        contrasts={"task": "task"},
        hrf_model="spm",
        drift_model=None,
        noise_model="ols",
        task_model=TaskModel(event_scaling="peak"),
    )
    plain = fit(data, model)
    selected = fit(
        data,
        model,
        hrf_selection=canonical_only,
        feature_signature=selection.feature_signature,
    )
    np.testing.assert_allclose(selected.effect("task"), plain.effect("task"))


@pytest.mark.parametrize("hrf_name", ["spm", "glover"])
def test_plain_string_hrf_fit_records_peak_normalization(single_run_problem, hrf_name):
    """Verify plain string HRF fit records peak normalization."""
    from dataclasses import replace

    signals, events, _, model = single_run_problem
    data = from_arrays(signals, events, frame_times=np.arange(30) * 2.0)
    result = fit(data, model.replace(hrf_model=hrf_name))
    activity = result.provenance.to_dict()["activities"][-1]
    assert activity["model"]["hrf_normalization"] == "peak_one_event_response"


@pytest.mark.parametrize("hrf_name", ["spm + derivative", "glover + derivative"])
def test_nilearn_basis_fit_records_nilearn_sum_normalization(
    single_run_problem, hrf_name
):
    """Verify Nilearn basis fit records Nilearn sum normalization."""
    from dataclasses import replace

    signals, events, _, model = single_run_problem
    data = from_arrays(signals, events, frame_times=np.arange(30) * 2.0)
    result = fit(data, model.replace(hrf_model=hrf_name, contrasts={"face": "face"}))
    activity = result.provenance.to_dict()["activities"][-1]
    assert activity["model"]["hrf_normalization"] == "nilearn_sum_one"


@pytest.mark.parametrize("hrf_name", ["spm", "glover"])
def test_plain_fit_prints_nothing(single_run_problem, hrf_name, capsys):
    """Verify plain fit prints nothing."""
    from dataclasses import replace

    signals, events, _, model = single_run_problem
    data = from_arrays(signals, events, frame_times=np.arange(30) * 2.0)
    capsys.readouterr()
    fit(data, model.replace(hrf_model=hrf_name))
    assert capsys.readouterr().out == ""


def _user_kernel(tr, oversampling=50):
    return np.exp(-np.arange(0, 20, tr / oversampling) / 4.0)


@pytest.mark.parametrize("hrf_model", ["fir", _user_kernel])
def test_fir_and_user_kernels_record_no_normalization(single_run_problem, hrf_model):
    """Verify fir and user kernels record no normalization."""
    from dataclasses import replace

    from boldtailor.model import model_identity

    _, _, _, model = single_run_problem
    identity = model_identity(model.replace(hrf_model=hrf_model))
    assert identity.activity.get("hrf_normalization") is None


def test_standard_glm_operation_can_run_without_public_dispatch(delta_r2_problem):
    """Verify standard GLM operation can run without public dispatch."""
    from boldtailor._standard_glm import fit_standard_glm, standard_task_delta_r2

    data, model, expected = delta_r2_problem
    actual = fit_standard_glm(data, model)
    np.testing.assert_allclose(
        actual.effect("face_gt_house"), expected.effect("face_gt_house")
    )
    assert (
        actual.provenance.analysis_fingerprint
        == expected.provenance.analysis_fingerprint
    )
    actual_delta = standard_task_delta_r2(data, model, actual)
    expected_delta = task_delta_r2(data, model, expected)
    np.testing.assert_allclose(actual_delta.delta_r2, expected_delta.delta_r2)
    assert (
        actual_delta.provenance.analysis_fingerprint
        == expected_delta.provenance.analysis_fingerprint
    )
    with pytest.raises(ValueError, match="feature_signature requires"):
        fit_standard_glm(data, model, feature_signature="unexpected")
