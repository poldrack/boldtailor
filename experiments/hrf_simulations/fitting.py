"""Simulation adapter onto the public CV HRF selector."""

from collections import OrderedDict
from hashlib import sha256

import json

from boldtailor.hrf_selection import select_hrfs
from boldtailor.provenance import identity_activity
from experiments.hrf_estimation.estimators import HrfEstimate
from experiments.hrf_simulations.selection_inputs import selection_data


class DesignCache:
    """Bounded, signal-independent cache; keys include actual timing/nuisance."""

    def __init__(self, max_entries=65536):
        self.entries = OrderedDict()
        self.max_entries = max_entries

    def get(self, run, key, builder):
        digest = sha256(run.events.to_csv(index=False).encode())
        digest.update(run.frame_times.tobytes())
        digest.update(run.confounds.to_numpy(float).tobytes())
        digest.update(json.dumps(list(run.confounds.columns)).encode())
        identity = (digest.hexdigest(), key)
        if identity not in self.entries:
            self.entries[identity] = builder()
            if len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
        self.entries.move_to_end(identity)
        return self.entries[identity]


def _check_inputs(runs, settings):
    if not runs or any(r.signals.shape[1] != 1 for r in runs):
        raise ValueError("fit requires one simulated vertex and at least one run")
    if settings.get("regressor_scaling", "native") != "native":
        raise ValueError("regressor_scaling must be native for package identification")


def _diagnostics(runs, library, model, convention, task_model, result):
    return dict(
        selection_method="cv",
        model=model,
        convention=convention,
        training_run_ids=[r.run_id for r in runs],
        library_fingerprint=library.fingerprint,
        task_model=task_model.to_dict(),
        package_selection=identity_activity(result.provenance),
        cv_r2=result.cv_r2.tolist(),
        canonical_cv_r2=result.canonical_cv_r2.tolist(),
        delta_cv_r2=result.delta_cv_r2.tolist(),
    )


def fit(runs, library, model, convention, cache=None, settings=None):
    """Identify one vertex's HRF by the package's leave-one-run-out CV.

    The selection model scales events by time on task, with the convention's
    fixed duration as reference, so it matches the physical-unit generator.
    """
    cache, settings = cache or DesignCache(), settings or {}
    _check_inputs(runs, settings)
    data, task_model = selection_data(runs, library, model, convention, cache)
    result = select_hrfs(
        data,
        library=library,
        task_model=task_model,
        method="cv",
        run_labels=[r.run_id for r in runs],
    )
    winner = int(result.hrf_indices[0])
    kernel = library.candidates[winner] if winner >= 0 else None
    return HrfEstimate(
        runs[0].feature_ids.copy(),
        (kernel,),
        ("ok" if winner >= 0 else "no_eligible_hrf",),
        tuple(r.run_id for r in runs),
        _diagnostics(runs, library, model, convention, task_model, result),
        runs[0].brain_axis,
    )
