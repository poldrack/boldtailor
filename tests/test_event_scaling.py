"""Time-on-task event scaling: one scale per HRF, set by a reference duration."""

import numpy as np
import pandas as pd
import pytest
from nilearn.glm.first_level import compute_regressor

from boldtailor.data import from_arrays
from boldtailor.hrf_library import HrfLibrary
from boldtailor.model import ModelSpec, Modulator, TaskModel

TR = 1.6
TIMES = 0.775 + TR * np.arange(120)
LIBRARY = HrfLibrary.from_parameters(
    [[3, 10, 0.5, 0.5, 2, 0, 36], [6, 16, 1.5, 2.5, 8, 2, 36]]
)


def _reference_scale(kernel_fn, duration, tr=TR, oversampling=50):
    """Independent oracle: 1 / peak of a grid-aligned reference boxcar response."""
    kernel = kernel_fn(tr, oversampling)
    count = max(1, int(np.ceil(duration / (tr / oversampling) - 1e-9)))
    return 1 / np.convolve(np.ones(count), kernel).max()


def _unscaled(onsets, durations, amplitudes, kernel_fn):
    condition = np.array([onsets, durations, amplitudes], dtype=float)
    values, _ = compute_regressor(
        condition, kernel_fn, TIMES, oversampling=50, min_onset=-24.0
    )
    return values[:, 0]


@pytest.fixture
def rt_events():
    return pd.DataFrame(
        dict(
            onset=[8.0, 30.0, 55.0, 80.0, 105.0, 130.0, 160.0],
            duration=[3.0] * 7,
            trial_type=[0, 1, 0, 1, 1, 0, 1],
            response_time=[0.6, 1.9, 1.1, 2.7, 0.8, 1.5, 2.2],
        )
    )


# ---- model objects ------------------------------------------------------------


def test_task_model_defaults_to_time_on_task_and_records_it():
    """The default task model uses time-on-task scaling with an inferred reference."""
    model = TaskModel()
    assert model.event_scaling == "time_on_task"
    assert model.reference_duration is None
    assert model.to_dict() == {
        "regressors": ["task"],
        "modulators": [],
        "event_scaling": "time_on_task",
        "reference_duration": None,
    }


def test_scaling_settings_change_identity_and_fingerprint():
    """Scaling settings participate in equality, hashing and fingerprints."""
    base = TaskModel()
    peak = TaskModel(event_scaling="peak")
    explicit = TaskModel(reference_duration=1.0)
    assert len({base, peak, explicit}) == 3
    assert len({m.fingerprint for m in (base, peak, explicit)}) == 3
    assert base.replace(reference_duration=1.0) == explicit
    assert not base.is_subset_of(peak)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(event_scaling="area"), "event_scaling"),
        (dict(reference_duration=0.0), "reference_duration"),
        (dict(reference_duration=np.inf), "reference_duration"),
        (dict(reference_duration=True), "reference_duration"),
        (dict(event_scaling="peak", reference_duration=1.0), "time_on_task"),
        (
            dict(modulators=(Modulator("rt", kind="duration"),), event_scaling="peak"),
            "time_on_task",
        ),
    ],
)
def test_invalid_scaling_settings_are_rejected(kwargs, message):
    """Unknown modes, invalid references and peak-only conflicts are errors."""
    with pytest.raises(ValueError, match=message):
        TaskModel(**kwargs)


def test_duration_modulator_names_and_dict():
    """A duration modulator adds one column named after its events column."""
    model = TaskModel((Modulator("response_time", kind="duration"),))
    assert model.regressor_names == ("task", "response_time_duration")
    assert model.to_dict()["modulators"] == [
        {"column": "response_time", "missing": "error", "kind": "duration"}
    ]
    indicator = TaskModel((Modulator("response_time", "indicator", kind="duration"),))
    assert indicator.profiled_names == ("missing_response_time",)


def test_model_spec_inherits_or_sets_scaling_but_never_both():
    """ModelSpec resolves scaling from its task model, or holds its own without one."""
    contrasts = {"task": "task"}
    assert ModelSpec(contrasts).event_scaling == "time_on_task"
    assert ModelSpec(contrasts).reference_duration is None
    plain = ModelSpec(contrasts, event_scaling="peak")
    assert plain.event_scaling == "peak"
    task_model = TaskModel(reference_duration=2.0)
    inherited = ModelSpec(contrasts, hrf_model="spm", task_model=task_model)
    assert (inherited.event_scaling, inherited.reference_duration) == (
        "time_on_task",
        2.0,
    )
    with pytest.raises(ValueError, match="TaskModel"):
        ModelSpec(
            contrasts, hrf_model="spm", task_model=task_model, event_scaling="peak"
        )
    assert plain != ModelSpec(contrasts)
    assert plain.replace(event_scaling=None) == ModelSpec(contrasts)


# ---- reference resolution -------------------------------------------------------


def test_reference_is_the_common_duration_or_explicit():
    """Shared durations are inferred; explicit values win; peak needs none."""
    from boldtailor._task_design import resolve_reference_duration

    same = [pd.DataFrame(dict(onset=[1.0, 5.0], duration=[3.0, 3.0]))] * 2
    varying = [pd.DataFrame(dict(onset=[1.0, 5.0], duration=[0.5, 2.0]))]
    assert resolve_reference_duration(TaskModel(), same) == 3.0
    assert resolve_reference_duration(TaskModel(reference_duration=1.0), varying) == 1.0
    assert resolve_reference_duration(TaskModel(event_scaling="peak"), varying) is None
    with pytest.raises(ValueError, match="reference_duration"):
        resolve_reference_duration(TaskModel(), varying)


def test_reference_inference_spans_runs():
    """Runs with different common durations still need an explicit reference."""
    from boldtailor._task_design import resolve_reference_duration

    runs = [
        pd.DataFrame(dict(onset=[1.0], duration=[3.0])),
        pd.DataFrame(dict(onset=[1.0], duration=[2.0])),
    ]
    with pytest.raises(ValueError, match="reference_duration"):
        resolve_reference_duration(TaskModel(), runs)


# ---- columns --------------------------------------------------------------------


def test_time_on_task_columns_scale_every_event_by_one_reference_constant(rt_events):
    """Every event shares the candidate's reference scale; no per-event peaks."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor._task_design import expand_events, task_columns

    events = rt_events.assign(duration=rt_events.response_time)
    expanded = expand_events(events, TaskModel(reference_duration=1.0))
    for candidate in LIBRARY.candidates:
        kernel_fn = hrf_model(candidate)
        result = task_columns(expanded, TIMES, kernel_fn, reference_duration=1.0)
        expected = _unscaled(
            events.onset, events.duration, np.ones(len(events)), kernel_fn
        ) * _reference_scale(kernel_fn, 1.0)
        np.testing.assert_allclose(result["task"], expected, rtol=1e-12, atol=1e-14)


def test_longer_events_give_proportionally_larger_responses():
    """Under time-on-task a 2 s event outgrows a 0.5 s event; under peak it does not."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor._task_design import expand_events, task_columns

    fine = np.arange(0.0, 120.0, 0.1)
    events = pd.DataFrame(dict(onset=[5.0, 60.0], duration=[0.5, 2.0]))
    kernel_fn = hrf_model(LIBRARY.candidates[1])
    expanded = expand_events(events, TaskModel(reference_duration=0.5))
    time_on_task = task_columns(expanded, fine, kernel_fn, reference_duration=0.5)
    peak = task_columns(expanded, fine, kernel_fn, reference_duration=None)
    first, second = fine < 55, fine >= 55
    ratio = time_on_task["task"][second].max() / time_on_task["task"][first].max()
    assert ratio > 3.5
    assert time_on_task["task"][first].max() == pytest.approx(1.0, abs=2e-3)
    assert peak["task"][second].max() == pytest.approx(
        peak["task"][first].max(), abs=2e-3
    )


def test_fixed_duration_columns_match_peak_scaling_up_to_grid_discretization(
    rt_events,
):
    """With one shared duration the two scalings differ by at most one oversample."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor._task_design import expand_events, task_columns

    expanded = expand_events(rt_events, TaskModel())
    for candidate in LIBRARY.candidates:
        kernel_fn = hrf_model(candidate)
        new = task_columns(expanded, TIMES, kernel_fn, reference_duration=3.0)
        old = task_columns(expanded, TIMES, kernel_fn, reference_duration=None)
        scale = np.abs(old["task"]).max()
        assert np.abs(new["task"] - old["task"]).max() < 0.02 * scale


def test_duration_modulator_column_is_unit_height_rt_boxcars(rt_events):
    """The duration column convolves RT-length unit boxcars at the shared scale."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor._task_design import expand_events, task_columns

    model = TaskModel((Modulator("response_time", kind="duration"),))
    expanded = expand_events(rt_events, model)
    rows = expanded.loc[expanded.trial_type == "response_time_duration"]
    np.testing.assert_array_equal(rows.duration, rt_events.response_time)
    np.testing.assert_array_equal(rows.modulation, np.ones(len(rt_events)))
    kernel_fn = hrf_model(LIBRARY.candidates[0])
    result = task_columns(expanded, TIMES, kernel_fn, reference_duration=3.0)
    expected = _unscaled(
        rt_events.onset, rt_events.response_time, np.ones(len(rt_events)), kernel_fn
    ) * _reference_scale(kernel_fn, 3.0)
    np.testing.assert_allclose(
        result["response_time_duration"], expected, rtol=1e-12, atol=1e-14
    )


def test_duration_modulator_missing_values_follow_the_policy(rt_events):
    """Missing durations raise, or become zero-height events plus an indicator."""
    from boldtailor._task_design import expand_events

    missing = rt_events.assign(response_time=[0.6, np.nan, 1.1, 2.7, 0.8, 1.5, 2.2])
    with pytest.raises(ValueError, match="response_time"):
        expand_events(
            missing, TaskModel((Modulator("response_time", kind="duration"),))
        )
    model = TaskModel((Modulator("response_time", "indicator", kind="duration"),))
    expanded = expand_events(missing, model)
    rows = expanded.loc[expanded.trial_type == "response_time_duration"]
    np.testing.assert_array_equal(rows.modulation, [1, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(rows.duration, [0.6, 3.0, 1.1, 2.7, 0.8, 1.5, 2.2])
    indicator = expanded.loc[expanded.trial_type == "missing_response_time"]
    np.testing.assert_array_equal(indicator.modulation, [0, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(indicator.duration, missing.duration)
    negative = rt_events.assign(response_time=-rt_events.response_time)
    with pytest.raises(ValueError, match="nonnegative"):
        expand_events(
            negative, TaskModel((Modulator("response_time", kind="duration"),))
        )


# ---- consumers ------------------------------------------------------------------


def _runs(event_list, signal_fn):
    rng = np.random.default_rng(7)
    signals, confounds = [], []
    for r, events in enumerate(event_list):
        nuisance = pd.DataFrame(dict(motion=np.sin(np.arange(len(TIMES)) / 9 + r)))
        y = signal_fn(events) + 0.001 * rng.normal(size=len(TIMES))
        signals.append(np.column_stack([y + 100.0]))
        confounds.append(nuisance)
    return from_arrays(
        signals, event_list, frame_times=[TIMES] * len(event_list), confounds=confounds
    )


def _rt_runs(rt_events, shift):
    runs = []
    for r in range(4):
        events = rt_events.assign(
            onset=rt_events.onset + 2.3 * r,
            response_time=np.roll(rt_events.response_time, r) + shift * r,
        )
        runs.append(events.assign(duration=events.response_time))
    return runs


def test_selection_recovers_hrf_from_matched_time_on_task_rt_durations(rt_events):
    """Noise-free RT-duration data are matched exactly by time-on-task RTDur."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor.hrf_selection import select_hrfs

    truth = hrf_model(LIBRARY.candidates[2])

    def signal(events):
        return 2.0 * _unscaled(
            events.onset, events.duration, np.ones(len(events)), truth
        )

    data = _runs(_rt_runs(rt_events, 0.05), signal)
    result = select_hrfs(
        data,
        library=LIBRARY,
        task_model=TaskModel(reference_duration=3.0),
        method="cv",
    )
    np.testing.assert_array_equal(result.hrf_indices, [2])
    activity = result.provenance.latest_activity
    assert activity["hrf_normalization"] == "peak_one_reference_event"
    assert activity["event_scaling"] == "time_on_task"
    assert activity["reference_duration"] == 3.0


def test_selection_without_reference_rejects_varying_durations(rt_events):
    """Varying durations under the default scaling need an explicit reference."""
    from boldtailor.hrf_selection import select_hrfs

    data = _runs(_rt_runs(rt_events, 0.05), lambda e: np.zeros(len(TIMES)))
    with pytest.raises(ValueError, match="reference_duration"):
        select_hrfs(data, library=LIBRARY, method="cv")


def test_peak_scaling_keeps_the_previous_provenance(rt_events):
    """Opting into peak scaling records the per-event normalization."""
    from boldtailor.hrf_selection import select_hrfs

    data = _runs([rt_events] * 3, lambda e: np.sin(np.arange(len(TIMES)) / 5))
    result = select_hrfs(
        data, library=LIBRARY, task_model=TaskModel(event_scaling="peak"), method="cv"
    )
    activity = result.provenance.latest_activity
    assert activity["hrf_normalization"] == "peak_one_event_response"
    assert activity["event_scaling"] == "peak"
    assert activity["reference_duration"] is None


def test_compiled_glm_designs_use_one_cross_run_reference(rt_events):
    """compile_designs resolves the reference once and scales plain conditions."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor.design import compile_designs

    runs = _rt_runs(rt_events, 0.05)
    data = _runs(runs, lambda e: np.zeros(len(TIMES)))
    spec = ModelSpec({"c": "task"}, hrf_model="spm", task_model=TaskModel())
    with pytest.raises(ValueError, match="reference_duration"):
        compile_designs(data, spec)
    spec = spec.replace(task_model=TaskModel(reference_duration=1.0))
    designs = compile_designs(data, spec)
    kernel_fn = hrf_model("spm")
    for design, events in zip(designs, runs, strict=True):
        expected = _unscaled(
            events.onset, events.duration, np.ones(len(events)), kernel_fn
        ) * _reference_scale(kernel_fn, 1.0)
        np.testing.assert_allclose(design.matrix["task"], expected, rtol=1e-10)


def test_plain_condition_designs_honor_model_spec_scaling(rt_events):
    """Trial-type designs without a task model follow ModelSpec's own setting."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor.design import compile_designs

    runs = [
        e.assign(trial_type=np.where(e.trial_type == 1, "b", "a")).drop(
            columns="response_time"
        )
        for e in _rt_runs(rt_events, 0.05)
    ]
    data = _runs(runs, lambda e: np.zeros(len(TIMES)))
    spec = ModelSpec({"c": "a - b"}, hrf_model="spm", reference_duration=1.0)
    kernel_fn = hrf_model("spm")
    for design, events in zip(compile_designs(data, spec), runs, strict=True):
        rows = events.loc[events.trial_type == "a"]
        expected = _unscaled(
            rows.onset, rows.duration, np.ones(len(rows)), kernel_fn
        ) * _reference_scale(kernel_fn, 1.0)
        np.testing.assert_allclose(design.matrix["a"], expected, rtol=1e-10)


def test_reml_fixed_design_uses_the_scaled_task_columns(rt_events):
    """REML's reference mean spans the same time-on-task task columns as CV."""
    from boldtailor._hrf_reml import _reference_task_columns
    from boldtailor._run_design import prepare_runs

    model = TaskModel((Modulator("response_time", kind="duration"),))
    data = _runs([rt_events] * 2, lambda e: np.zeros(len(TIMES)))
    for run in prepare_runs(data, LIBRARY, model):
        columns = run.task_design(0)[list(model.regressor_names)].to_numpy()
        np.testing.assert_allclose(_reference_task_columns(run, 0), columns, atol=1e-12)


def test_workflow_selection_model_keeps_scaling():
    """Dropping RT for selection keeps the GLM model's scaling settings."""
    from boldtailor.workflow.inputs import selection_task_model

    model = TaskModel(
        (Modulator("response_time"), Modulator("trial_type")), reference_duration=2.0
    )
    selection = selection_task_model(model, include_rt=False)
    assert selection.reference_duration == 2.0
    assert selection.is_subset_of(model)


def test_single_trial_columns_keep_per_trial_peaks(rt_events):
    """Beta-series columns still peak at one per trial, whatever the duration."""
    from boldtailor._hrf_design import trial_regressors

    fine = np.arange(0.0, 200.0, 0.1)
    events = rt_events.assign(duration=rt_events.response_time)
    columns = trial_regressors(events, fine, LIBRARY.candidates[1])
    # Oversampled responses peak at exactly one; 0.1 s frames can miss the
    # peak by up to ~1e-3.
    np.testing.assert_allclose(columns.max(axis=0), 1.0, atol=1e-3)


def test_duration_modulator_with_missing_values_builds_columns_quietly(rt_events):
    """Missing durations compile without zero-duration events or warnings."""
    from boldtailor._hrf_design import hrf_model
    from boldtailor._task_design import expand_events, task_columns

    missing = rt_events.assign(response_time=[0.6, np.nan, 1.1, 2.7, 0.8, 1.5, 2.2])
    model = TaskModel((Modulator("response_time", "indicator", kind="duration"),))
    columns = task_columns(
        expand_events(missing, model),
        TIMES,
        hrf_model(LIBRARY.candidates[0]),
        reference_duration=3.0,
    )
    assert list(columns) == ["task", "response_time_duration", "missing_response_time"]
