"""Expand raw trials into Nilearn conditions and let Nilearn build the columns."""

from contextlib import redirect_stdout
import io

import numpy as np
import pandas as pd
from nilearn.glm.first_level import make_first_level_design_matrix

from boldtailor._hrf_design import resolve_hrf, scale_event_amplitudes
from boldtailor._constants import MIN_ONSET, OVERSAMPLING
from boldtailor.model import TaskModel, level_name


def _numeric(events, column, run):
    if column not in events:
        raise ValueError(f"run {run}: events lack modulator column {column!r}")
    try:
        return pd.to_numeric(events[column], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"run {run}: modulator {column!r} must be numeric") from error


def _numeric_amplitudes(events, modulator, run):
    values = _numeric(events, modulator.column, run)
    observed = np.isfinite(values)
    if not observed.any():
        raise ValueError(
            f"run {run}: modulator {modulator.column!r} has no observed values"
        )
    if modulator.missing == "error" and not observed.all():
        raise ValueError(f"run {run}: modulator {modulator.column!r} must be finite")
    amplitude = np.zeros(len(values))
    amplitude[observed] = values[observed]
    columns = {modulator.column: amplitude}
    if modulator.missing == "indicator" and not observed.all():
        columns[modulator.indicator_name] = (~observed).astype(float)
    return columns


def categorical_names(values, modulator):
    """Canonical level per trial (None when missing), checked against the declared levels."""
    names = [level_name(v) for v in values]
    unknown = sorted({n for n in names if n is not None and n not in modulator.levels})
    if unknown:
        raise ValueError(
            f"{modulator.column!r} values {unknown} are not levels {list(modulator.levels)}"
        )
    if modulator.missing == "error" and None in names:
        raise ValueError(
            f"{modulator.column!r} has {names.count(None)} missing value(s)"
        )
    absent = [lv for lv in modulator.levels if lv not in names]
    if absent:
        raise ValueError(f"no {modulator.column!r} trials at level(s) {absent}")
    return names


def _categorical_amplitudes(events, modulator, run):
    if modulator.column not in events:
        raise ValueError(
            f"run {run}: events lack modulator column {modulator.column!r}"
        )
    try:
        names = categorical_names(events[modulator.column], modulator)
    except ValueError as error:
        raise ValueError(f"run {run}: {error}") from error
    columns = {
        f"{modulator.column}[{lv}]": np.array([n == lv for n in names], dtype=float)
        for lv in modulator.levels
        if lv != modulator.reference
    }
    observed = np.array([n is not None for n in names])
    if modulator.missing == "indicator" and not observed.all():
        columns[modulator.indicator_name] = (~observed).astype(float)
    return columns


def _duration_columns(events, modulator, run):
    """Unit-height events lasting the column's value; missing rows get height 0."""
    values = _numeric(events, modulator.column, run)
    observed = np.isfinite(values)
    if not observed.any():
        raise ValueError(
            f"run {run}: modulator {modulator.column!r} has no observed values"
        )
    if modulator.missing == "error" and not observed.all():
        raise ValueError(f"run {run}: modulator {modulator.column!r} must be finite")
    if np.any(values[observed] < 0):
        raise ValueError(
            f"run {run}: duration modulator {modulator.column!r} must be nonnegative"
        )
    name = modulator.regressor_names[0]
    # Missing trials keep their own duration at zero height: Nilearn warns on
    # zero-duration events.
    lengths = np.where(observed, values, events["duration"].to_numpy(dtype=float))
    columns = {name: (observed.astype(float), lengths)}
    if modulator.missing == "indicator" and not observed.all():
        columns[modulator.indicator_name] = (~observed).astype(float)
    return columns


def _modulator_amplitudes(events, modulator, run):
    if modulator.kind == "categorical":
        return _categorical_amplitudes(events, modulator, run)
    if modulator.kind == "duration":
        return _duration_columns(events, modulator, run)
    return _numeric_amplitudes(events, modulator, run)


def resolve_reference_duration(settings, event_tables):
    """Reference duration for one call's runs; None means per-event peak scaling.

    ``settings`` is a TaskModel or ModelSpec. Time-on-task scaling uses its
    explicit reference, else the single duration shared by every event in every
    run, so that all runs (and CV folds) share one scale per HRF.
    """
    if settings.event_scaling == "peak":
        return None
    if settings.reference_duration is not None:
        return settings.reference_duration
    durations = np.concatenate(
        [np.asarray(events["duration"], dtype=float) for events in event_tables]
    )
    if not len(durations):
        raise ValueError("no events to define the time-on-task reference duration")
    common = durations[0]
    if not np.allclose(durations, common, rtol=1e-9, atol=1e-12):
        raise ValueError(
            "event durations vary; set reference_duration (the event length a "
            "beta describes) or event_scaling='peak'"
        )
    return float(common)


def expand_events(events, task_model, run=0):
    """One Nilearn condition per task-model regressor; amplitudes become modulation."""
    if not isinstance(task_model, TaskModel):
        raise ValueError("task_model must be a TaskModel")
    if not {"onset", "duration"}.issubset(events.columns):
        raise ValueError(f"run {run}: events require onset and duration columns")
    all_amplitudes = {}
    all_amplitudes["task"] = np.ones(len(events))
    for modulator in task_model.modulators:
        mods = _modulator_amplitudes(events, modulator, run)
        all_amplitudes.update(mods)
    for name, values in all_amplitudes.items():
        amplitude = values[0] if isinstance(values, tuple) else values
        if not np.any(amplitude != 0):
            raise ValueError(f"run {run}: regressor {name!r} has no nonzero amplitude")
    timing = events[["onset", "duration"]].reset_index(drop=True)
    regressor_order = list(task_model.regressor_names) + list(task_model.profiled_names)
    ordered_amplitudes = {
        name: all_amplitudes[name] for name in regressor_order if name in all_amplitudes
    }
    return pd.concat(
        [
            _condition_rows(timing, name, values)
            for name, values in ordered_amplitudes.items()
        ],
        ignore_index=True,
    )


def _condition_rows(timing, name, values):
    """Rows for one regressor; duration modulators carry their own durations."""
    if isinstance(values, tuple):
        amplitude, durations = values
        timing = timing.assign(duration=durations)
        return timing.assign(trial_type=name, modulation=amplitude)
    return timing.assign(trial_type=name, modulation=values)


def task_columns(
    expanded,
    frame_times,
    hrf,
    *,
    min_onset=MIN_ONSET,
    oversampling=OVERSAMPLING,
    reference_duration=None,
):
    """Nilearn task columns for one HRF: no drift, no constant, semantic names.

    Plain 'spm' and 'glover' become their peak-one kernels before Nilearn.
    Kernel amplitudes share one time-on-task scale, making a
    ``reference_duration`` event peak at one, or with ``reference_duration=None``
    are scaled so each event's own response peaks at one.
    """
    times = np.asarray(frame_times, dtype=float)
    hrf = resolve_hrf(hrf)
    if callable(hrf):
        expanded = scale_event_amplitudes(
            expanded, hrf, times, oversampling, min_onset, reference_duration
        )
    with redirect_stdout(io.StringIO()):
        matrix = make_first_level_design_matrix(
            times,
            events=expanded,
            hrf_model=hrf,
            drift_model=None,
            min_onset=min_onset,
            oversampling=oversampling,
        )
    matrix = matrix.drop(columns="constant")
    if callable(hrf):
        matrix.columns = [name.removesuffix("_kernel") for name in matrix.columns]
    return matrix.loc[:, list(dict.fromkeys(expanded.trial_type))]


def run_task_columns(
    events,
    task_model,
    frame_times,
    hrf,
    *,
    run,
    min_onset,
    oversampling,
    reference_duration=None,
):
    """Task columns for one run; data errors name the run exactly once."""
    try:
        expanded = expand_events(events, task_model, run)
        return task_columns(
            expanded,
            frame_times,
            hrf,
            min_onset=min_onset,
            oversampling=oversampling,
            reference_duration=reference_duration,
        )
    except ValueError as error:
        detail = str(error).removeprefix(f"run {run}: ")
        raise ValueError(f"run {run} design compilation failed: {detail}") from error
