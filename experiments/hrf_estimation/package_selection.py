"""Identify library HRFs with the package's ``select_hrfs``.

Only the mapping from the experiment's runs to package inputs lives here.
Valid trials form the task model; missing and incorrect trials stay in the
nuisance in a fixed canonical basis, as in ``experiments.hrf_simulations``.
"""

import numpy as np

from boldtailor.data import from_arrays
from boldtailor.hrf_options import RemlHrfOptions
from boldtailor.hrf_selection import select_hrfs
from boldtailor.model import Modulator, TaskModel
from boldtailor.provenance import identity_activity
from experiments.hrf_estimation.design import (
    build_design,
    check_rt_model,
    partition_events,
)
from experiments.hrf_estimation.estimators import HrfEstimate, validate_features

JUNK_COLUMNS = ("selection_missing", "selection_incorrect")


def task_model(rt_model, reference_duration=None):
    """The package task model for one Mumford RT model.

    Two conditions, plus an RT amplitude modulator (ConsDurRTMod) or an RT
    duration modulator (ConsDurRTDur). RTDur instead gives every valid trial
    its RT as the event duration; time-on-task scaling then needs
    ``reference_duration``, the event length a beta describes.
    """
    check_rt_model(rt_model)
    modulators = [Modulator("trial_type", kind="categorical", levels=(0, 1))]
    if rt_model == "ConsDurRTMod":
        modulators.append(Modulator("response_time"))
    elif rt_model == "ConsDurRTDur":
        modulators.append(Modulator("response_time", kind="duration"))
    return TaskModel(tuple(modulators), reference_duration=reference_duration)


def stimulus_duration(runs):
    """The one stimulus duration shared by every valid trial of these runs."""
    durations = {
        float(d)
        for run in runs
        for d in partition_events(run.events).query("category == 'valid'").duration
    }
    if len(durations) != 1:
        raise ValueError(
            f"RT-duration selection needs one stimulus duration, got {sorted(durations)}"
        )
    return durations.pop()


def _run_inputs(run, library, rt_model):
    events = partition_events(run.events)
    valid = events.loc[events.category == "valid"].copy()
    if rt_model == "RTDur":
        valid["duration"] = valid.response_time
    junk = build_design(run, library.candidates[0], "ConsDurNoRT").junk
    nuisance = run.confounds.drop(columns=["intercept"], errors="ignore").copy()
    for name, column in zip(JUNK_COLUMNS, junk.T, strict=True):
        nuisance[name] = column
    return valid, nuisance


def selection_data(runs, library, rt_model="ConsDurRTMod"):
    """The package data and task model for one set of training runs."""
    reference = stimulus_duration(runs) if rt_model == "RTDur" else None
    model = task_model(rt_model, reference)
    validate_features(runs, runs[0].feature_ids, runs[0].brain_axis)
    inputs = [_run_inputs(run, library, rt_model) for run in runs]
    data = from_arrays(
        [run.signals for run in runs],
        [events for events, _ in inputs],
        frame_times=[run.frame_times for run in runs],
        confounds=[nuisance for _, nuisance in inputs],
    )
    return data, model


def select(runs, library, rt_model, method, rho=None):
    """The package's selection result for these runs."""
    data, model = selection_data(runs, library, rt_model)
    return select_hrfs(
        data,
        library=library,
        task_model=model,
        method=method,
        reml_options=None if method == "cv" else RemlHrfOptions(rho=rho),
        run_labels=[run.run_id for run in runs],
    )


def estimate(runs, library, result, status, diagnostics, hrf_indices=None):
    """Wrap a package selection in the experiment's common result contract.

    ``hrf_indices`` overrides the package's winners, for a documented fallback.
    """
    ids = np.asarray(result.hrf_indices if hrf_indices is None else hrf_indices)
    kernels = tuple(library.candidates[i] if i >= 0 else None for i in ids)
    return HrfEstimate(
        runs[0].feature_ids.copy(),
        kernels,
        tuple(status),
        tuple(run.run_id for run in runs),
        dict(
            diagnostics,
            library_fingerprint=library.fingerprint,
            task_model=result.task_model.to_dict(),
            package_selection=identity_activity(result.provenance),
        ),
        runs[0].brain_axis,
    )
