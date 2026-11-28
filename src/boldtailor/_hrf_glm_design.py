"""Compile conventional designs without changing semantic regressor names."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from boldtailor._hrf_design import hrf_model
from boldtailor._task_design import run_task_columns
from boldtailor._conventional import preflight_contrasts, validate_designs
from boldtailor.design import (
    CompiledDesign,
    compile_designs,
    compile_nuisance_designs,
    kernel_task_columns,
    model_reference_duration,
    select_modeled_events,
    validate_design_matrix,
)


def compile_group_designs(data, model, selection):
    nuisance = compile_nuisance_designs(data, model)
    events = data.events
    groups = {}
    ids = np.unique(selection.hrf_indices[selection.hrf_indices >= 0])
    if not len(ids):
        # No signal will be fitted, but malformed models must still fail.
        reference = compile_designs(data, model.replace(hrf_model="spm"))
        matrices = tuple(compiled.matrix for compiled in reference)
        preflight_contrasts(matrices, model.contrasts)
        validate_designs(matrices)
    reference = selected_reference_duration(model, events)
    for cid in ids:
        candidate = selection.library.candidates[cid]
        for run, (e, t, n) in enumerate(
            zip(events, data.frame_times, nuisance, strict=True)
        ):
            groups[run, int(cid)] = compile_group_design(
                e, t, n, candidate, model, run, reference
            )
    return groups, nuisance


def selected_reference_duration(model, events):
    """Every selected candidate is a package kernel, so scaling always applies."""
    return model_reference_duration(model, events, hrf="spm")


def compile_group_design(events, times, nuisance, candidate, model, run, reference):
    """One run's design for one candidate HRF, with semantic column names."""
    if model.task_model is not None:
        return _task_model_design(
            events, times, nuisance, candidate, model, run, reference
        )
    return _custom_design(events, times, nuisance, candidate, model, run, reference)


@dataclass(frozen=True)
class GroupDesignRecipe:
    """Retained design inputs; contains no BOLD signals or precompiled group map."""

    events: tuple
    times: tuple
    nuisance: tuple
    candidates: tuple
    model: object
    fitted: frozenset

    def __call__(self, run, hrf_id):
        if (run, hrf_id) not in self.fitted:
            raise KeyError(f"no fitted design for run {run!r}, HRF {hrf_id!r}")
        compiled = compile_group_design(
            self.events[run],
            self.times[run],
            self.nuisance[run],
            self.candidates[hrf_id],
            self.model,
            run,
            selected_reference_duration(self.model, self.events),
        )
        return compiled.matrix


def group_design_builder(data, model, selection, nuisance, keys):
    """Create an explicit recipe for rebuilding fitted (run, HRF) designs."""
    return GroupDesignRecipe(
        data.events,
        data.frame_times,
        nuisance,
        selection.library.candidates,
        model,
        frozenset(keys),
    )


def _task_model_design(events, times, nuisance, candidate, model, run, reference):
    modeled, excluded, cutoff = select_modeled_events(
        events, times, model.min_onset, run
    )
    task = run_task_columns(
        modeled,
        model.task_model,
        times,
        hrf_model(candidate),
        run=run,
        min_onset=model.min_onset,
        oversampling=model.oversampling,
        reference_duration=reference,
    )
    matrix = pd.concat([task, nuisance.matrix], axis=1)
    validate_design_matrix(matrix, run)
    return CompiledDesign(matrix, excluded, cutoff)


def _custom_design(events, times, nuisance, candidate, model, run, reference):
    modeled, excluded, cutoff = select_modeled_events(
        events, times, model.min_onset, run
    )
    task = kernel_task_columns(
        times, modeled, hrf_model(candidate), model, run, reference
    )
    matrix = pd.concat([task, nuisance.matrix], axis=1)
    validate_design_matrix(matrix, run)
    return CompiledDesign(matrix, excluded, cutoff)


def design_identity(groups, nuisance, frame_times):
    digest = sha256()
    for key, compiled in sorted(groups.items()):
        digest.update(json.dumps(key).encode())
        _update_design_hash(digest, compiled.matrix)
    for compiled, times in zip(nuisance, frame_times, strict=True):
        _update_design_hash(digest, compiled.matrix)
        digest.update(np.asarray(times, dtype="<f8").tobytes())
    return digest.hexdigest()


def _update_design_hash(digest, matrix):
    """Update digest with matrix columns and values; leave matrix unchanged."""
    digest.update(json.dumps([matrix.shape, list(matrix.columns)]).encode())
    digest.update(np.asarray(matrix, dtype="<f8").tobytes())


def group_diagnostics(groups):
    output = {}
    for key, compiled in groups.items():
        matrix = compiled.matrix.to_numpy()
        rank = int(np.linalg.matrix_rank(matrix))
        output[key] = dict(
            excluded_event_count=compiled.excluded_event_count,
            min_onset_cutoff=compiled.min_onset_cutoff,
            design_rank=rank,
            residual_dof=matrix.shape[0] - rank,
        )
    return output
