"""Map simulation trials onto the package's four time-on-task selection models."""

import numpy as np

from boldtailor.data import from_arrays
from boldtailor.model import Modulator, TaskModel
from experiments.hrf_estimation.design import partition_events
from experiments.hrf_simulations.design import CONVENTIONS, durations, task_design

IDENTIFICATION_MODELS = ("ConsDurNoRT", "RTDur", "ConsDurRTMod", "ConsDurRTDur")
# The selection model that exactly matches each generating mechanism.
MATCHED_MODEL = dict(
    none="ConsDurNoRT",
    amplitude="ConsDurRTMod",
    duration="RTDur",
    additive_duration="ConsDurRTDur",
)


def reference_duration(runs, convention):
    """The convention's fixed event duration, shared by every valid trial."""
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown duration convention: {convention}")
    if convention == "brief":
        return 0.1
    values = np.concatenate(
        [
            durations(
                partition_events(r.events).query("category == 'valid'"), convention
            )
            for r in runs
        ]
    )
    if not len(values) or not np.allclose(values, values[0]):
        raise ValueError("stimulus durations vary; no shared reference duration")
    return float(values[0])


def selection_model(model, reference):
    """Reference-coded conditions plus the model's RT term, scaled by time on task.

    The shared reference keeps betas on one scale across the four models.
    """
    if model not in IDENTIFICATION_MODELS:
        raise ValueError(f"{model} is not supported by package HRF identification")
    mods = [Modulator("trial_type", kind="categorical", levels=(0, 1))]
    if model == "ConsDurRTMod":
        mods.append(Modulator("response_time"))
    if model == "ConsDurRTDur":
        mods.append(Modulator("response_time", kind="duration"))
    return TaskModel(tuple(mods), reference_duration=reference)


def _run_inputs(run, library, model, convention):
    events = partition_events(run.events)
    valid = events.loc[events.category == "valid"].copy()
    valid["duration"] = (
        valid.response_time if model == "RTDur" else durations(valid, convention)
    )
    # Junk remains in a fixed canonical basis for every selection model.
    junk = task_design(run, library.candidates[0], "ConsDurNoRT", "stimulus").junk
    nuisance = run.confounds.drop(columns=["intercept"], errors="ignore").copy()
    nuisance["selection_missing"] = junk[:, 0]
    nuisance["selection_incorrect"] = junk[:, 1]
    return valid, nuisance


def selection_data(runs, library, model, convention, cache):
    """Cache timing/nuisance only, then attach the current training signals."""
    task_model = selection_model(model, reference_duration(runs, convention))
    key = ("package_selection", library.fingerprint, model, convention)
    prepared = [
        cache.get(r, key, lambda r=r: _run_inputs(r, library, model, convention))
        for r in runs
    ]
    data = from_arrays(
        [r.signals for r in runs],
        [p[0] for p in prepared],
        frame_times=[r.frame_times for r in runs],
        confounds=[p[1] for p in prepared],
    )
    return data, task_model
