"""Scientific validation of task-guided denoising on predeclared synthetic data.

Seeds, effect sizes, and the outer run are fixed in `denoising_fixtures`
(VALIDATION_*) and were declared before these tests were first run. Evidence
of benefit comes only from known task coefficients and from an outer run that
never enters selection; the winning inner-CV score is not used as evidence.
"""

from pathlib import Path
import re

import numpy as np
import pytest

from tests.oracles import convolve_events
from boldtailor.data import from_arrays
from boldtailor.denoising import select_denoising, with_denoising
from boldtailor.fit import fit
from boldtailor.hrf_selection import select_hrfs
from boldtailor.model import ModelSpec, TaskModel
from tests.denoising_fixtures import make_denoising_fixture, make_validation_dataset

BASELINE = ("drift", "cosine")
MODEL = ModelSpec(contrasts={"task": "task"}, confounds=BASELINE, drift_model=None)

# Recorded history (seeds and effect sizes unchanged since predeclaration):
# under the original fixed 0.0 threshold on the winning HRF's CV R² the
# recovery checks below failed and were strict xfail (28 of 30 noise features
# scored above 0; the final pool held 2 features; 0 PCs won). Task 5's
# per-fold Gaussian-mixture threshold made them pass. Task 6 replaced the
# procedure with the GLMsingle-aligned one (full-data HRFs, ON-OFF R² pool,
# single pool, median performance, pcstop); the checks were rerun unchanged.
# Under Task 6 the no-benefit tests failed (pcstop chose 6 PCs on independent
# noise) and were strict xfail. Task 7 added the predeclared F-test
# significance gate (default settings); rerun once unchanged, the gate rejects
# k*=6 (m=1 of n=10, binomial p=0.40) and the recovery data keep k*=1 (m=6 of
# n=6), so the xfail markers were removed. Task 8 made the gate AR(1)
# prewhitened by default (gate_noise_model="ar1") and added the predeclared
# independent-AR(0.5) no-benefit dataset (seed 20261006); the checks above
# and below were rerun unchanged with the default gate.


def denoise(dataset):
    return select_denoising(
        dataset.training, task_model=TaskModel(), library=dataset.library
    )


def selected_fit(data, library, names=()):
    selection = select_hrfs(data, library=library, task_model=TaskModel())
    model = MODEL.replace(confounds=(*BASELINE, *names))
    return selection, fit(data, model, hrf_selection=selection)


def rmse(estimate, truth):
    return float(np.sqrt(np.mean((np.asarray(estimate) - truth) ** 2)))


@pytest.fixture(scope="module")
def recovery():
    return make_validation_dataset("recovery")


@pytest.fixture(scope="module")
def recovery_result(recovery):
    return denoise(recovery)


@pytest.fixture(scope="module")
def arms(recovery, recovery_result):
    """(selection, fit) on training runs without and with the selected PCs."""
    augmented = with_denoising(recovery.training, recovery_result)
    names = recovery_result.component_names
    return dict(
        baseline=selected_fit(recovery.training, recovery.library),
        denoised=selected_fit(augmented, recovery.library, names),
    )


def test_shared_noise_yields_a_positive_component_count(recovery_result):
    """Verify shared noise yields a positive component count."""
    assert recovery_result.n_components > 0


def test_denoising_improves_training_coefficient_recovery(recovery, arms):
    """Verify denoising improves training coefficient recovery."""
    errors = {
        arm: rmse(result.effect("task")[recovery.task], recovery.amplitudes)
        for arm, (_, result) in arms.items()
    }
    assert errors["denoised"] < errors["baseline"]


def predicted_task_signal(dataset, selection, effects):
    """Outer-run task time series from training coefficients and frozen HRFs."""
    events, times = dataset.outer.events[0], dataset.outer.frame_times[0]
    columns = []
    for feature in dataset.task:
        candidate = dataset.library.candidates[selection.hrf_indices[feature]]
        regressor = sum(
            convolve_events([onset], [duration], times, candidate)
            for onset, duration in zip(events.onset, events.duration)
        )
        columns.append(effects[feature] * regressor)
    return np.column_stack(columns)


def test_frozen_estimates_predict_outer_signal(recovery, arms):
    """Verify frozen training estimates better predict the outer task signal."""
    truth = recovery.outer_task_signal[:, recovery.task]
    errors = {
        arm: rmse(
            predicted_task_signal(recovery, selection, result.effect("task")), truth
        )
        for arm, (selection, result) in arms.items()
    }
    assert errors["denoised"] < errors["baseline"]


def frozen_pool_pcs(outer, pool, count):
    """Outer-run PCs from the frozen pool: lstsq-projected, normalized, SVD."""
    confounds = outer.confounds[0].to_numpy()
    nuisance = np.column_stack([confounds, np.ones(len(confounds))])
    y = outer.signals[0][:, pool]
    residual = y - nuisance @ np.linalg.lstsq(nuisance, y, rcond=None)[0]
    residual = residual / np.linalg.norm(residual, axis=0)
    return np.linalg.svd(residual, full_matrices=False)[0][:, :count]


def outer_with_pcs(outer, components, names):
    confounds = outer.confounds[0].assign(**dict(zip(names, components.T)))
    return from_arrays(
        list(outer.signals),
        list(outer.events),
        frame_times=list(outer.frame_times),
        confounds=[confounds],
    )


def test_frozen_pool_improves_outer_betas(
    recovery, recovery_result, arms
):
    """Verify frozen pool and count improve outer run beta recovery."""
    names = recovery_result.component_names
    components = frozen_pool_pcs(
        recovery.outer, recovery_result.noise_pool, recovery_result.n_components
    )
    denoised_outer = outer_with_pcs(recovery.outer, components, names)
    baseline = fit(recovery.outer, MODEL, hrf_selection=arms["baseline"][0])
    denoised = fit(
        denoised_outer,
        MODEL.replace(confounds=(*BASELINE, *names)),
        hrf_selection=arms["denoised"][0],
    )
    truth = recovery.amplitudes
    task = recovery.task
    assert rmse(denoised.effect("task")[task], truth) < rmse(
        baseline.effect("task")[task], truth
    )


@pytest.fixture(scope="module")
def no_benefit():
    return make_validation_dataset("no_benefit")


def test_without_shared_noise_zero_components_are_chosen(no_benefit):
    # Requirement change (Task 6): score_tolerance was replaced by GLMsingle's
    # pcstop rule, so "zero wins or ties" is now "the rule chooses zero".
    """Verify without shared noise zero components are chosen."""
    assert denoise(no_benefit).n_components == 0


def test_no_shared_noise_default_library(no_benefit):
    """Verify without shared noise the default library also chooses zero."""
    result = select_denoising(no_benefit.training, task_model=TaskModel())
    assert result.n_components == 0


@pytest.fixture(scope="module")
def no_benefit_ar1():
    return make_validation_dataset("no_benefit_ar1")


def test_independent_ar1_noise_chooses_zero(no_benefit_ar1):
    """Task 8 criterion (1): independent AR(0.5) noise, default (ar1) gate."""
    result = denoise(no_benefit_ar1)
    assert result.significance_gate.noise_model == "ar1"
    assert result.n_components == 0


# ---- documentation example -------------------------------------------------------


def documented_example():
    guide = Path("docs/user-guide.md").read_text()
    section = guide.split("## Task-guided denoising", 1)[1]
    return re.search(r"```python\n(.*?)```", section, re.S).group(1)


def test_user_guide_denoising_example_runs():
    """The guide's example, verbatim, on data where a positive count is chosen."""
    fixture = make_denoising_fixture()
    events = [e.assign(trial_type="task") for e in fixture.data.events]
    data = from_arrays(
        list(fixture.data.signals),
        events,
        frame_times=list(fixture.data.frame_times),
        confounds=list(fixture.data.confounds),
    )
    model = ModelSpec(
        contrasts={"task": "task"},
        confounds=("motion_x", "drift", "cosine"),
        drift_model=None,
        task_model=fixture.task_model,
    )
    namespace = dict(
        data=data,
        task_model=fixture.task_model,
        library=fixture.library,
        model=model,
    )
    exec(documented_example(), namespace)
    names = namespace["denoising"].component_names
    assert names
    assert namespace["fitted_model"].confounds == (*model.confounds, *names)
    assert namespace["result"].effect("task").shape == (data.n_features,)
