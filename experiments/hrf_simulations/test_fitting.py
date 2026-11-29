from dataclasses import replace

import numpy as np
import pytest

from boldtailor.hrf_library import HrfCandidate, HrfLibrary
from experiments.hrf_estimation.sensitivity import synthetic_templates

MODELS = ("ConsDurNoRT", "RTDur", "ConsDurRTMod", "ConsDurRTDur")
# Each generating mechanism and its exactly matched selection model.
MATCHED = dict(
    none=("ConsDurNoRT", [1.0, 1.0]),
    amplitude=("ConsDurRTMod", [1.0, 1.0, 0.5]),
    duration=("RTDur", [1.0, 1.0]),
    additive_duration=("ConsDurRTDur", [1.0, 1.0, 0.5]),
)


@pytest.fixture
def runs():
    return synthetic_templates()[:2]


@pytest.fixture
def library():
    return HrfLibrary(
        (
            HrfCandidate(0, "spm", (6, 16, 1, 1, 6, 0, 32)),
            HrfCandidate(1, "double_gamma", (3.5, 12, 0.8, 1.5, 6, 0, 36)),
            HrfCandidate(2, "double_gamma", (8, 20, 1.2, 1.5, 6, 0, 36)),
        )
    )


@pytest.fixture
def planted(runs, library):
    """Noisy single-vertex runs generated from the first candidate's design."""
    from experiments.hrf_simulations.design import task_design

    rng = np.random.default_rng(5)
    data = []
    for r in runs:
        p = task_design(r, library.candidates[0], "ConsDurRTMod", "stimulus")
        signal = p.task @ [1.0, 2.0, 0.5] + rng.normal(0, 0.2, len(r.frame_times))
        data.append(replace(r, signals=signal[:, None]))
    return data


def test_legacy_random_scaling_is_rejected(planted, library):
    """Legacy column scaling cannot silently change the package's design."""
    from experiments.hrf_simulations.fitting import fit

    with pytest.raises(ValueError, match="regressor_scaling"):
        fit(
            planted,
            library,
            "ConsDurNoRT",
            "brief",
            settings={"regressor_scaling": "unit_rms"},
        )


def test_reference_is_the_convention_duration(planted):
    """Brief events use 0.1 s; stimulus events use their shared duration."""
    from experiments.hrf_simulations.selection_inputs import reference_duration

    assert reference_duration(planted, "brief") == 0.1
    shared = planted[0].events.duration.iloc[0]
    assert reference_duration(planted, "stimulus") == shared
    varied = planted[0].events.assign(
        duration=np.linspace(1, 3, len(planted[0].events))
    )
    with pytest.raises(ValueError, match="stimulus durations"):
        reference_duration([replace(planted[0], events=varied)], "stimulus")


def package_inputs(runs, library, model, convention):
    """Independently map valid trials and canonical junk into package inputs."""
    from boldtailor.data import from_arrays
    from boldtailor.model import Modulator, TaskModel
    from experiments.hrf_simulations.design import task_design

    events, confounds = [], []
    for run in runs:
        e = run.events
        valid = (
            (e.missing_data == 0)
            & (e.is_correct == 1)
            & np.isfinite(e.response_time)
            & (e.response_time > 0)
        )
        selected = e.loc[valid].copy()
        fixed = 0.1 if convention == "brief" else selected.duration
        selected["duration"] = selected.response_time if model == "RTDur" else fixed
        events.append(selected)
        nuisance = run.confounds.drop(columns="intercept").copy()
        junk = task_design(run, library.candidates[0], "ConsDurNoRT", "stimulus").junk
        nuisance["selection_missing"] = junk[:, 0]
        nuisance["selection_incorrect"] = junk[:, 1]
        confounds.append(nuisance)
    mods = [Modulator("trial_type", kind="categorical", levels=(0, 1))]
    if model == "ConsDurRTMod":
        mods.append(Modulator("response_time"))
    if model == "ConsDurRTDur":
        mods.append(Modulator("response_time", kind="duration"))
    reference = 0.1 if convention == "brief" else float(runs[0].events.duration.iloc[0])
    return from_arrays(
        [r.signals for r in runs],
        events,
        frame_times=[r.frame_times for r in runs],
        confounds=confounds,
    ), TaskModel(tuple(mods), reference_duration=reference)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("convention", ["brief", "stimulus"])
def test_identification_matches_public_package(planted, library, model, convention):
    """Simulation identification must match the public CV selector."""
    from boldtailor.hrf_selection import select_hrfs
    from experiments.hrf_simulations.fitting import fit

    data, task_model = package_inputs(planted, library, model, convention)
    expected = select_hrfs(
        data,
        method="cv",
        library=library,
        task_model=task_model,
        run_labels=[r.run_id for r in planted],
    )
    actual = fit(planted, library, model, convention)
    winner = int(expected.hrf_indices[0])
    assert actual.kernels == ((library.candidates[winner] if winner >= 0 else None),)
    assert actual.diagnostics["selection_method"] == "cv"
    assert actual.diagnostics["training_run_ids"] == [r.run_id for r in planted]
    assert actual.diagnostics["task_model"] == task_model.to_dict()
    np.testing.assert_allclose(actual.diagnostics["cv_r2"], expected.cv_r2)
    assert "criterion" not in actual.diagnostics
    assert "rho" not in actual.diagnostics


@pytest.mark.parametrize("mechanism", sorted(MATCHED))
@pytest.mark.parametrize("truth_id", [1, 2])
@pytest.mark.parametrize("convention", ["brief", "stimulus"])
def test_matched_model_recovers_noiseless_truth(
    runs, library, mechanism, truth_id, convention
):
    """Noise-free data from each RT mechanism select the true HRF when the
    selection model matches the generating one in physical units."""
    from experiments.hrf_simulations.design import task_design
    from experiments.hrf_simulations.fitting import fit

    model, betas = MATCHED[mechanism]
    truth = library.candidates[truth_id]
    data = [
        replace(
            r,
            signals=(task_design(r, truth, model, convention).task @ betas)[:, None],
        )
        for r in runs
    ]
    assert fit(data, library, model, convention).kernels == (truth,)


def test_default_cache_holds_all_pilot_design_groups():
    """Verify default cache holds all pilot design groups."""
    from experiments.hrf_simulations.fitting import DesignCache

    assert DesignCache().max_entries >= 533 * 12 * 4 * 2


def test_curve_metrics_and_failure_accounting(library):
    """Verify curve metrics and failure accounting."""
    from experiments.hrf_simulations.metrics import recovery, library_floor

    truth = library.candidates[0]
    result = recovery(truth, truth)
    assert result["curve_rmse"] == 0
    assert result["curve_correlation"] == pytest.approx(1.0)
    assert recovery(None, truth)["failed"]
    assert library_floor(truth, library)["min_curve_rmse"] == 0


def test_reused_cache_does_not_reuse_training_signals(planted, library):
    """A design cache can be shared across draws without retaining old BOLD data."""
    from experiments.hrf_simulations.fitting import DesignCache, fit

    cache = DesignCache()
    args = (library, "ConsDurRTMod", "brief")
    fit(planted, *args, cache=cache)
    changed = [replace(r, signals=3 * r.signals) for r in planted]
    cached = fit(changed, *args, cache=cache)
    fresh = fit(changed, *args)
    assert cached.kernels == fresh.kernels
    np.testing.assert_allclose(cached.diagnostics["cv_r2"], fresh.diagnostics["cv_r2"])


def test_cached_inputs_track_confound_column_names(planted, library):
    """Renaming nuisance columns must not return a previous run-input schema."""
    from experiments.hrf_simulations.fitting import DesignCache
    from experiments.hrf_simulations.selection_inputs import selection_data

    cache = DesignCache()
    selection_data(planted, library, "RTDur", "brief", cache)
    changed = [
        replace(r, confounds=r.confounds.rename(columns={"intercept": "baseline"}))
        for r in planted
    ]
    prepared, _ = selection_data(changed, library, "RTDur", "brief", cache)
    assert "baseline" in prepared.confounds[0]
    np.testing.assert_array_equal(prepared.confounds[0]["baseline"], 1.0)


def test_rtdur_rejects_unknown_duration_convention(planted, library):
    """An invalid convention must not be silently accepted for an RT-duration model."""
    from experiments.hrf_simulations.fitting import fit

    with pytest.raises(ValueError, match="convention"):
        fit(planted, library, "RTDur", "unknown")
