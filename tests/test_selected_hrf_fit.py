"""Spatial grouping must preserve trial/feature order and normalized estimates."""

from dataclasses import fields, replace
import sys
import numpy as np
import pytest

from tests.oracles import PEAK
from nilearn.glm.first_level import compute_regressor

from boldtailor.data import from_arrays
from boldtailor.hrf_library import HrfLibrary
from boldtailor.hrf_selection import select_hrfs
from boldtailor.single_trial import fit_single_trials
from tests.oracles import replace_indices, scaled_condition


@pytest.mark.parametrize("alpha", [0.0, 0.1])
@pytest.mark.integration
def test_grouped_betas_and_r_squared_match_augmented_ols(selected_fixture, alpha):
    """Verify grouped betas and r squared match augmented OLS."""
    from boldtailor.single_trial import fit_selected_hrfs

    data, selection = selected_fixture
    result = fit_selected_hrfs(
        data,
        hrf_selection=selection,
        ridge_alpha=alpha,
        feature_signature="ordered-axis",
    )
    np.testing.assert_array_equal(result.design.hrf_indices, selection.hrf_indices)
    sses = []
    nulls = []
    totals = []
    for r, (y, e, t, n) in enumerate(
        zip(data.signals, data.events, data.frame_times, data.confounds, strict=True)
    ):
        nuisance = np.column_stack([n, np.ones(len(t))])
        sse = []
        null = []
        total = []
        for v, cid in enumerate(selection.hrf_indices[:4]):
            c = selection.library.candidates[cid]
            x = np.column_stack(
                [
                    compute_regressor(
                        scaled_condition([o], [d], 1.0, c.kernel, t), c.kernel, t
                    )[0][:, 0]
                    for o, d in zip(e.onset, e.duration, strict=True)
                ]
            )
            xr = x - nuisance @ np.linalg.lstsq(nuisance, x, rcond=None)[0]
            penalty = np.column_stack(
                [
                    np.diag(np.sqrt(alpha) * np.linalg.norm(xr, axis=0)),
                    np.zeros((3, nuisance.shape[1])),
                ]
            )
            matrix = np.column_stack([x, nuisance])
            expected = np.linalg.lstsq(
                np.vstack([matrix, penalty]), np.r_[y[:, v], np.zeros(3)], rcond=None
            )[0]
            np.testing.assert_allclose(
                result.run_betas[r][:, v], expected[:3], atol=1e-11
            )
            # Custom convolution may use equivalent floating-point summation;
            # exact canonical compatibility is tested separately.
            np.testing.assert_allclose(
                result.design.rebuild_matrix(r, int(cid)),
                matrix,
                rtol=1e-11,
                atol=3e-12,
            )
            sse.append(np.sum((y[:, v] - matrix @ expected) ** 2))
            null.append(
                np.sum(
                    (
                        y[:, v]
                        - nuisance @ np.linalg.lstsq(nuisance, y[:, v], rcond=None)[0]
                    )
                    ** 2
                )
            )
            total.append(np.sum((y[:, v] - y[:, v].mean()) ** 2))
        sses.append(sse)
        nulls.append(null)
        totals.append(total)
        assert np.isnan(result.run_betas[r][:, 4]).all()
    full = 1 - np.sum(sses, axis=0) / np.sum(totals, axis=0)
    nuisance = 1 - np.sum(nulls, axis=0) / np.sum(totals, axis=0)
    np.testing.assert_allclose(result.full_r2[:4], full, atol=1e-12)
    np.testing.assert_allclose(result.nuisance_r2[:4], nuisance, atol=1e-12)
    np.testing.assert_allclose(result.delta_r2[:4], full - nuisance, atol=1e-12)
    assert np.isnan(result.full_r2[4])
    assert result.trial_table.image.tolist() == [4, 4, 5] * 3
    assert result.trial_table.response_time.isna().sum() == 3


def test_identity_checks_and_apply_to_new_runs(selected_fixture):
    """Verify identity checks and apply to new runs."""
    from boldtailor.single_trial import fit_selected_hrfs

    data, selection = selected_fixture
    for signature in (None, "different-axis"):
        with pytest.raises(ValueError, match="signature"):
            fit_selected_hrfs(
                data, hrf_selection=selection, feature_signature=signature
            )
    incompatible = replace(
        selection, library=HrfLibrary.from_parameters([[4, 12, 1, 1, 6, 0, 36]])
    )
    with pytest.raises(ValueError, match="library|fingerprint|identity"):
        fit_selected_hrfs(
            data, hrf_selection=incompatible, feature_signature="ordered-axis"
        )
    invalid = replace(selection, hrf_indices=[1, 0, 1, 99, -1])
    with pytest.raises(ValueError, match="HRF|hrf|identity"):
        fit_selected_hrfs(data, hrf_selection=invalid, feature_signature="ordered-axis")
    subset = from_arrays(
        data.signals[1],
        data.events[1],
        frame_times=data.frame_times[1],
        confounds=data.confounds[1],
    )
    result = fit_selected_hrfs(
        subset,
        hrf_selection=selection,
        feature_signature="ordered-axis",
        run_labels=["new-run"],
    )
    assert len(result.run_betas) == 1
    assert result.trial_table.run_label.unique().tolist() == ["new-run"]
    fewer = from_arrays(
        data.signals[1][:, :3],
        data.events[1],
        frame_times=data.frame_times[1],
        confounds=data.confounds[1],
    )
    with pytest.raises(ValueError, match="feature"):
        fit_selected_hrfs(
            fewer, hrf_selection=selection, feature_signature="ordered-axis"
        )


def test_canonical_only_matches_legacy_including_per_run_constant(selected_fixture):
    """Verify canonical only matches legacy including per run constant."""
    from boldtailor.single_trial import fit_selected_hrfs

    data, _ = selected_fixture
    ys = [np.array(y) for y in data.signals]
    ys[1][:, 0] = 100
    data = from_arrays(
        ys, data.events, frame_times=data.frame_times, confounds=data.confounds
    )
    selection = select_hrfs(
        data, library=HrfLibrary.from_parameters([]), task_model=PEAK
    )
    for alpha in [0.0, 0.1]:
        actual = fit_selected_hrfs(data, hrf_selection=selection, ridge_alpha=alpha)
        legacy = fit_single_trials(data, ridge_alpha=alpha)
        for a, b in zip(actual.run_betas, legacy.run_betas, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(actual.full_r2, legacy.full_r2, atol=1e-12)
        np.testing.assert_allclose(actual.nuisance_r2, legacy.nuisance_r2, atol=1e-12)


def test_grouped_results_own_nested_metadata_and_record_designs(selected_fixture):
    """Verify grouped results own nested metadata and record designs."""
    from boldtailor.single_trial import fit_selected_hrfs

    data, selection = selected_fixture
    result = fit_selected_hrfs(
        data, hrf_selection=selection, feature_signature="ordered-axis"
    )
    for values in (
        *result.run_betas,
        result.design.hrf_indices,
        *(
            result.design.rebuild_matrix(r, c)
            for r in range(data.n_runs)
            for c in (0, 1, 2)
        ),
    ):
        assert type(values) is np.ndarray
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0
    edited = result.design.rebuild_matrix(0, 1).copy()
    expected = edited.copy()
    edited[:] = 0
    np.testing.assert_array_equal(result.design.rebuild_matrix(0, 1), expected)
    table = result.trial_table
    table.loc[0, "details"]["tags"].append(999)
    assert result.trial_table.loc[0, "details"] == {"tags": [0]}
    assert result.design.selection_provenance == selection.provenance
    info = result.provenance.to_dict()["activities"][-1]
    assert info["library_fingerprint"] == selection.library.fingerprint
    assert info["design_fingerprint"]
    assert info["hrf_assignment_fingerprint"]
    assert info["hrf_normalization"] == "peak_one_event_response"


def test_selected_design_rebuilds_the_fitted_matrix_on_demand(selected_fixture):
    """Verify selected design rebuilds the fitted matrix on demand."""
    from boldtailor._run_design import prepare_runs
    from boldtailor.single_trial import fit_selected_hrfs

    data, selection = selected_fixture
    result = fit_selected_hrfs(
        data, hrf_selection=selection, feature_signature="ordered-axis"
    )
    run = prepare_runs(data, selection.library, task_model=PEAK)[0]
    expected = np.column_stack([run.trial_matrix(1), run.nuisance])
    np.testing.assert_array_equal(result.design.rebuild_matrix(0, 1), expected)
    assert not hasattr(result.design, "matrices")
    assert len(result.design.design_fingerprint) == 64
    info = result.provenance.to_dict()["activities"][-1]
    assert result.design.design_fingerprint == info["design_fingerprint"]


@pytest.mark.parametrize(
    "key", [(0, 0), (0, 2), (0, 3), (3, 1), (-1, 1), (0, -1), (1.0, 1)]
)
def test_selected_design_rejects_pairs_that_were_not_fitted(selected_fixture, key):
    """Verify selected design rejects pairs that were not fitted."""
    from boldtailor.single_trial import fit_selected_hrfs

    data, selection = selected_fixture
    narrow = replace_indices(selection, [1, 1, 1, 1, -1])
    result = fit_selected_hrfs(
        data, hrf_selection=narrow, feature_signature="ordered-axis"
    )
    assert result.design.rebuild_matrix(0, 1).shape[0] == len(data.frame_times[0])
    with pytest.raises(KeyError):
        result.design.rebuild_matrix(*key)


def _retained_bytes(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_retained_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_retained_bytes(v) for v in value)
    return sys.getsizeof(value)


def _design_bytes(design):
    return sum(
        _retained_bytes(value)
        for name, value in vars(design).items()
        if name != "_rebuild"
    )


def test_result_memory_does_not_scale_with_selected_hrf_count(selected_fixture):
    """Verify result memory does not scale with selected HRF count."""
    from boldtailor.single_trial import fit_selected_hrfs

    data, selection = selected_fixture
    narrow = replace_indices(selection, [1, 1, 1, 1, -1])
    results = [
        fit_selected_hrfs(data, hrf_selection=s, feature_signature="ordered-axis")
        for s in (narrow, selection)
    ]
    counts = [
        len(set(r.design.hrf_indices[r.design.hrf_indices >= 0])) for r in results
    ]
    assert counts == [1, 3]
    assert _design_bytes(results[0].design) == _design_bytes(results[1].design)
    for result in results:
        betas = sum(a.nbytes for a in result.run_betas)
        assert _design_bytes(result.design) < 10 * betas
        arrays = [
            value
            for name, value in vars(result.design).items()
            if isinstance(value, np.ndarray) and name != "hrf_indices"
        ]
        assert all(a.size <= data.n_features for a in arrays)


def test_fit_run_returns_a_named_group_run_fit(selected_fixture):
    """A run's fit carries its own design digest; no hash object is passed in."""
    from boldtailor import _selected_hrf_fit as module
    from boldtailor.hrf_selection import prepare_runs

    data, selection = selected_fixture
    runs = prepare_runs(data, selection.library, task_model=PEAK)
    ids = selection.hrf_indices
    fit = module._fit_run(runs[0], data.signals[0], ids, 0.0, 0)
    assert type(fit) is module.GroupRunFit
    assert [f.name for f in fields(module.GroupRunFit)] == [
        "betas",
        "full_sse",
        "nuisance_sse",
        "total_ss",
        "diagnostics",
        "ridge_alphas",
        "design_digest",
    ]
    again = module._fit_run(runs[0], data.signals[0], ids, 0.0, 0)
    other = module._fit_run(runs[1], data.signals[1], ids, 0.0, 1)
    assert len(fit.design_digest) == 64
    assert fit.design_digest == again.design_digest != other.design_digest
    assert fit.betas.shape == (len(data.events[0]), data.n_features)
    assert {d["run_index"] for d in fit.diagnostics} == {0}


def test_selected_trial_operation_takes_keywords_only():
    """Verify selected trial operation takes keywords only."""
    import inspect

    from boldtailor._selected_hrf_fit import fit_selected_hrf_trials

    parameters = list(inspect.signature(fit_selected_hrf_trials).parameters.values())[
        1:
    ]
    assert parameters
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters)


def test_explicit_trial_design_rebuild_and_materialization(selected_fixture):
    """Verify explicit trial design rebuild and materialization."""
    from boldtailor.single_trial import fit_selected_hrfs

    data, selection = selected_fixture
    result = fit_selected_hrfs(
        data, hrf_selection=selection, feature_signature="ordered-axis"
    )
    matrices = result.materialize_designs()
    ids = set(int(cid) for cid in selection.hrf_indices if cid >= 0)
    assert set(matrices) == {(r, cid) for r in range(data.n_runs) for cid in ids}
    for key, matrix in matrices.items():
        np.testing.assert_array_equal(matrix, result.design.rebuild_matrix(*key))
        assert not matrix.flags.writeable
    matrices.clear()
    assert result.materialize_designs()
