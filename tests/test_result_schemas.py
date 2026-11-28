from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

from tests.oracles import PEAK

from boldtailor.fractional_ridge import score_fraction_candidates
from boldtailor.ridge_selection import score_ridge_candidates


@pytest.mark.parametrize("fractional", [False, True])
def test_candidate_scores_name_the_grid_and_scientific_basis(ridge_problem, fractional):
    """Verify candidate scores name the grid and scientific basis."""
    from boldtailor import ridge_results

    data, predictors, _ = ridge_problem
    function = score_fraction_candidates if fractional else score_ridge_candidates
    options = {"fractions": [0.3, 1, 0.7]} if fractional else {"alphas": [1, 0, 0.1]}
    result = function(data, predictors, **options)
    assert type(result) is ridge_results.CandidateScores
    assert result.regularization == (
        "fractional_ridge" if fractional else "normalized_ridge"
    )
    assert result.grid == ((1.0, 0.7, 0.3) if fractional else (0.0, 0.1, 1.0))
    assert result.cv_r2.shape == (3, data.n_features)
    np.testing.assert_allclose(
        result.cv_r2,
        1 - result.fold_sse.sum(axis=0) / result.fold_sst.sum(axis=0),
    )
    assert result.fold_hrf_indices.dtype == np.int64
    assert all(mask.dtype == bool for mask in result.trial_masks)
    with pytest.raises(ValueError, match="regularization"):
        replace(result, regularization="unknown")


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("fractional", [False, True])
def test_trial_results_share_science_and_name_their_design(
    selected_fixture, selected, fractional
):
    """Verify trial results share science and name their design."""
    from boldtailor.single_trial import fit_single_trials, fit_selected_hrfs
    from boldtailor import single_trial_results as results

    data, selection = selected_fixture
    function = fit_selected_hrfs if selected else fit_single_trials
    options = (
        dict(hrf_selection=selection, feature_signature="ordered-axis")
        if selected
        else {}
    )
    options.update({"ridge_fraction": 0.5} if fractional else {"ridge_alpha": 0.1})
    result = function(data, **options)
    assert type(result) is results.SingleTrialResult
    expected_type = (
        results.SelectedTrialDesign if selected else results.SharedTrialDesign
    )
    assert type(result.design) is expected_type
    assert len(result.run_betas) == data.n_runs
    assert np.isnan(result.run_betas[0][:, -1]).all()
    if selected:
        np.testing.assert_array_equal(result.design.hrf_indices, selection.hrf_indices)
        assert result.design.selection_provenance == selection.provenance
        exposed = result.design.rebuild_matrix(0, 1).copy()
        expected = exposed.copy()
        exposed[:] = 0
        np.testing.assert_array_equal(result.design.rebuild_matrix(0, 1), expected)
    else:
        exposed = result.design.matrices[0]
        expected = exposed.copy(deep=True)
        exposed.iloc[:, :] = 0
        pd.testing.assert_frame_equal(result.design.matrices[0], expected)


def test_shared_trial_design_owns_its_input_table():
    """Verify shared trial design owns its input table."""
    from boldtailor.single_trial_results import SharedTrialDesign

    matrix = pd.DataFrame({"trial": [1.0, 2.0], "constant": [1.0, 1.0]})
    expected = matrix.copy(deep=True)
    design = SharedTrialDesign(_matrices=(matrix,))
    matrix.iloc[:, :] = 99
    pd.testing.assert_frame_equal(design.matrices[0], expected)


def test_selected_trial_design_owns_arrays_and_rebuilt_matrices(selected_fixture):
    """Verify selected trial design owns arrays and rebuilt matrices."""
    from boldtailor.single_trial_results import SelectedTrialDesign

    _, selection = selected_fixture
    matrix = np.arange(6.0).reshape(3, 2)
    expected = matrix.copy()
    ids = np.array([1, -1])
    design = SelectedTrialDesign(
        hrf_indices=ids,
        design_fingerprint="0" * 64,
        selection_provenance=selection.provenance,
        _rebuild=lambda run, hrf_id: matrix,
    )
    returned = design.rebuild_matrix(0, 1)
    matrix[:] = 99
    ids[:] = 0
    np.testing.assert_array_equal(returned, expected)
    np.testing.assert_array_equal(design.hrf_indices, [1, -1])
    assert not design.rebuild_matrix(0, 1).flags.writeable
    assert not design.hrf_indices.flags.writeable
    assert design.design_fingerprint == "0" * 64


def test_custom_hrf_has_a_shared_trial_design(selected_fixture):
    """Verify custom HRF has a shared trial design."""
    from boldtailor.single_trial import fit_single_trials
    from boldtailor.single_trial_results import SharedTrialDesign

    data, selection = selected_fixture
    result = fit_single_trials(data, hrf_model=selection.library.candidates[1])
    assert type(result.design) is SharedTrialDesign
    assert len(result.design.matrices) == data.n_runs


def _glm_instances(problem):
    from boldtailor.fit import fit, task_delta_r2

    data, model, selection, _ = problem
    canonical = model.replace(hrf_model="spm")
    full = fit(data, canonical)
    return {
        "AnalysisResult": lambda: full,
        "TaskDeltaR2Result": lambda: task_delta_r2(data, canonical, full),
        "HrfAnalysisResult": lambda: fit(
            data, model, hrf_selection=selection, feature_signature="axis-v1"
        ),
    }


def _selected_instances(selected_fixture):
    from boldtailor.hrf_selection import evaluate_hrf_split
    from boldtailor.single_trial import fit_selected_hrfs, fit_single_trials

    data, selection = selected_fixture
    signature = dict(feature_signature="ordered-axis")
    selected = lambda: fit_selected_hrfs(data, hrf_selection=selection, **signature)
    return {
        "HrfSelectionResult": lambda: selection,
        "HrfEvaluationResult": lambda: evaluate_hrf_split(
            data,
            library=selection.library,
            train_runs=[0, 1],
            test_runs=[2],
            task_model=PEAK,
        ),
        "SingleTrialResult": lambda: fit_single_trials(data),
        "SharedTrialDesign": lambda: fit_single_trials(data).design,
        "SelectedTrialDesign": lambda: selected().design,
    }


def _ridge_instances(ridge_problem):
    from boldtailor.fractional_ridge import select_ridge_fractions
    from boldtailor.ridge_selection import select_ridge_penalty
    from boldtailor.single_trial import fit_single_trials
    from boldtailor.trial_encoding import evaluate_trial_encoding

    data, predictors, _ = ridge_problem
    scores = [[0.1, 0.4, 0.2], [0.3, 0.1, 0.2]]
    return {
        "TrialEncodingResult": lambda: evaluate_trial_encoding(
            fit_single_trials(data).run_betas,
            predictors,
            train_runs=[0, 1, 2],
            test_runs=[3, 4],
        ),
        "RidgeSelection": lambda: select_ridge_penalty(scores, [0.0, 1.0]),
        "CandidateScores": lambda: score_ridge_candidates(
            data, predictors, alphas=[0.0, 1.0]
        ),
        "FractionSelection": lambda: select_ridge_fractions(scores, [1.0, 0.5]),
    }


_GROUPS = {
    "hrf_glm_problem": (
        _glm_instances,
        ["AnalysisResult", "TaskDeltaR2Result", "HrfAnalysisResult"],
    ),
    "selected_fixture": (
        _selected_instances,
        [
            "HrfSelectionResult",
            "HrfEvaluationResult",
            "SingleTrialResult",
            "SharedTrialDesign",
            "SelectedTrialDesign",
        ],
    ),
    "ridge_problem": (
        _ridge_instances,
        [
            "TrialEncodingResult",
            "RidgeSelection",
            "CandidateScores",
            "FractionSelection",
        ],
    ),
}
RESULT_CLASSES = [
    (fixture, name) for fixture, (_, names) in _GROUPS.items() for name in names
]


@pytest.fixture(params=RESULT_CLASSES, ids=[name for _, name in RESULT_CLASSES])
def result_instance(request):
    fixture, name = request.param
    builders = _GROUPS[fixture][0](request.getfixturevalue(fixture))
    instance = builders[name]()
    assert type(instance).__name__ == name
    return instance


def test_result_classes_reject_positional_construction(result_instance):
    """Verify result classes reject positional construction."""
    cls = type(result_instance)
    assert all(item.kw_only for item in fields(cls))
    values = [getattr(result_instance, f.name) for f in fields(cls) if f.init]
    with pytest.raises(TypeError):
        cls(*values)


def _writable_copies(value):
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, tuple) and value and isinstance(value[0], np.ndarray):
        return tuple(np.array(v, copy=True) for v in value)
    if isinstance(value, tuple) and value and isinstance(value[0], pd.DataFrame):
        return tuple(frame.copy(deep=True) for frame in value)
    return None


def _items(value):
    return value if isinstance(value, tuple) else (value,)


def _scribble(value):
    for item in _items(value):
        if isinstance(item, pd.DataFrame):
            item.iloc[:, :] = 7.0
        else:
            item[...] = 1 if item.dtype == bool else 7


def _assert_kept(kept, original):
    if isinstance(original, pd.DataFrame):
        pd.testing.assert_frame_equal(kept, original)
        return
    np.testing.assert_array_equal(kept, original)
    assert not kept.flags.writeable


def test_result_classes_own_their_arrays(result_instance):
    """Verify result classes own their arrays."""
    owned = 0
    for item in fields(result_instance):
        source = _writable_copies(getattr(result_instance, item.name))
        if source is None:
            continue
        expected = _writable_copies(source)
        rebuilt = replace(result_instance, **{item.name: source})
        _scribble(source)
        stored = getattr(rebuilt, item.name)
        for kept, original in zip(_items(stored), _items(expected), strict=True):
            _assert_kept(kept, original)
        owned += 1
    assert owned


@pytest.fixture
def reml_diagnostics():
    """A real engine selection with a nontrivial library-position mapping."""
    from boldtailor import hrf_results
    from boldtailor.reml import RemlGroup, fit_reml, select_random_effects_design

    rng = np.random.default_rng(87)
    z = rng.normal(size=(30, 2))
    groups = [
        RemlGroup(
            z @ np.array([[3.0, 2.0], [2.0, -3.0]]) + rng.normal(size=(30, 2)),
            np.ones((30, 1)),
        )
    ]
    selected = select_random_effects_design(groups, [[z]])
    return hrf_results.RemlHrfDiagnostics(
        selection=selected,
        candidate_ids=np.array([1]),
        canonical_fit=fit_reml(groups, [None]),
        delta_criterion=np.array([2.0, 3.0]),
        reference_hrf_id=0,
    )


def test_hrf_results_distinguish_selection_methods(selected_fixture, reml_diagnostics):
    """REML diagnostics never masquerade as CV scores, while CV stays compatible."""
    _, cv = selected_fixture
    assert cv.method == "cv" and cv.reml is None
    ids = np.full(cv.hrf_indices.shape, -1)
    # Use a matching two-feature result for this schema-level example.
    ids = np.array([1, 1])
    reml = replace(
        cv,
        method="reml",
        reml=reml_diagnostics,
        hrf_indices=ids,
        cv_r2=None,
        canonical_cv_r2=None,
        delta_cv_r2=None,
    )
    assert reml.cv_r2 is None
    np.testing.assert_array_equal(reml.reml.candidate_ids, [1])
    assert not reml.reml.candidate_ids.flags.writeable
    assert not reml.reml.delta_criterion.flags.writeable
    with pytest.raises(ValueError, match="diagnostic|CV|cv"):
        replace(cv, reml=reml_diagnostics)
    with pytest.raises(ValueError, match="diagnostic|CV|cv"):
        replace(reml, cv_r2=np.zeros(2))
    with pytest.raises(ValueError, match="method"):
        replace(cv, method="other")


def test_reml_diagnostics_own_arrays(reml_diagnostics):
    """Mutating inputs to diagnostics cannot change saved IDs or comparisons."""
    ids, delta = np.array([1]), np.array([3.0, 4.0])
    result = replace(reml_diagnostics, candidate_ids=ids, delta_criterion=delta)
    ids[:] = 0
    delta[:] = 9
    np.testing.assert_array_equal(result.candidate_ids, [1])
    np.testing.assert_array_equal(result.delta_criterion, [3.0, 4.0])
