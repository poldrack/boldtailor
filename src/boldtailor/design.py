from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
import io
import warnings

import numpy as np
import pandas as pd
from nilearn.glm.first_level import make_first_level_design_matrix

from boldtailor._hrf_design import (  # event_response_scales, hrf_model: public
    event_response_scales,
    hrf_model,
    resolve_hrf,
    scale_event_amplitudes,
)
from boldtailor._task_design import (  # expand_events, task_columns: public
    expand_events,
    resolve_reference_duration,
    run_task_columns,
    task_columns,
)
from boldtailor.data import AnalysisData
from boldtailor.model import ModelSpec


@dataclass(frozen=True, eq=False)
class CompiledDesign:
    matrix: pd.DataFrame
    excluded_event_count: int
    min_onset_cutoff: float


def compile_designs(data: AnalysisData, model: ModelSpec) -> tuple[CompiledDesign, ...]:
    events = data.events
    confounds = data.confounds
    reference = model_reference_duration(model, events)
    return tuple(
        _compile_run(
            data.frame_times[run], events[run], confounds[run], model, run, reference
        )
        for run in range(data.n_runs)
    )


def model_reference_duration(model: ModelSpec, events, hrf=None) -> float | None:
    """Cross-run time-on-task reference for kernels the package scales.

    Nilearn derivative and FIR bases are used unscaled, so need no reference.
    """
    if not callable(resolve_hrf(model.hrf_model if hrf is None else hrf)):
        return None
    return resolve_reference_duration(model, events)


def compile_nuisance_designs(
    data: AnalysisData, model: ModelSpec
) -> tuple[CompiledDesign, ...]:
    times, confounds = data.frame_times, data.confounds
    return tuple(
        _compile_nuisance_run(times[run], confounds[run], model, run)
        for run in range(data.n_runs)
    )


def _compile_run(
    frame_times: np.ndarray,
    events: pd.DataFrame,
    confounds: pd.DataFrame,
    model: ModelSpec,
    run: int,
    reference_duration: float | None = None,
) -> CompiledDesign:
    selected = _select_confounds(confounds, model.confounds, run)
    modeled_events, excluded_count, cutoff = select_modeled_events(
        events, frame_times, model.min_onset, run
    )
    if model.task_model is None:
        design = _make_design_matrix(
            frame_times, modeled_events, selected, model, run, reference_duration
        )
    else:
        design = _make_task_model_design(
            frame_times, modeled_events, selected, model, run, reference_duration
        )
    validate_design_matrix(design, run)
    return CompiledDesign(
        matrix=design,
        excluded_event_count=excluded_count,
        min_onset_cutoff=cutoff,
    )


def _make_task_model_design(
    frame_times: np.ndarray,
    events: pd.DataFrame,
    confounds: pd.DataFrame | None,
    model: ModelSpec,
    run: int,
    reference_duration: float | None,
) -> pd.DataFrame:
    task = run_task_columns(
        events,
        model.task_model,
        frame_times,
        model.hrf_model,
        run=run,
        min_onset=model.min_onset,
        oversampling=model.oversampling,
        reference_duration=reference_duration,
    )
    nuisance = _make_nuisance_matrix(frame_times, confounds, model, run)
    return pd.concat([task, nuisance], axis=1)


def _compile_nuisance_run(
    frame_times: np.ndarray,
    confounds: pd.DataFrame,
    model: ModelSpec,
    run: int,
) -> CompiledDesign:
    selected = _select_confounds(confounds, model.confounds, run)
    matrix = _make_nuisance_matrix(frame_times, selected, model, run)
    validate_design_matrix(matrix, run)
    return CompiledDesign(
        matrix=matrix,
        excluded_event_count=0,
        min_onset_cutoff=float(frame_times[0] + model.min_onset),
    )


def _make_design_matrix(
    frame_times: np.ndarray,
    events: pd.DataFrame,
    confounds: pd.DataFrame | None,
    model: ModelSpec,
    run: int,
    reference_duration: float | None,
) -> pd.DataFrame:
    hrf = resolve_hrf(model.hrf_model)
    if hrf is not model.hrf_model:
        task = kernel_task_columns(
            frame_times, events, hrf, model, run, reference_duration
        )
        nuisance = _make_nuisance_matrix(frame_times, confounds, model, run)
        return pd.concat([task, nuisance], axis=1)
    try:
        return make_first_level_design_matrix(
            frame_times,
            events=events,
            hrf_model=hrf,
            drift_model=model.drift_model,
            high_pass=model.high_pass,
            drift_order=model.drift_order,
            add_regs=confounds,
            min_onset=model.min_onset,
            oversampling=model.oversampling,
        )
    except (NotImplementedError, ValueError) as error:
        raise ValueError(f"run {run} design compilation failed: {error}") from error


def kernel_task_columns(
    frame_times, events, kernel, model, run, reference_duration=None
):
    """Nilearn condition columns for one peak-one kernel, in Nilearn's order.

    Event amplitudes share the time-on-task reference scale, or with
    ``reference_duration=None`` each event's response peaks at one. Task
    columns are built apart from nuisance columns: Nilearn appends the
    callable's name, which must neither rename contrasts nor hit a confound.
    """
    try:
        scaled = scale_event_amplitudes(
            events,
            kernel,
            frame_times,
            model.oversampling,
            model.min_onset,
            reference_duration,
        )
        with redirect_stdout(io.StringIO()):  # Nilearn's modulation notice
            task = make_first_level_design_matrix(
                frame_times,
                events=scaled,
                hrf_model=kernel,
                drift_model=None,
                min_onset=model.min_onset,
                oversampling=model.oversampling,
            ).drop(columns="constant")
    except (NotImplementedError, ValueError) as error:
        raise ValueError(f"run {run} design compilation failed: {error}") from error
    task.columns = [name.removesuffix("_kernel") for name in task.columns]
    return task


def _make_nuisance_matrix(
    frame_times: np.ndarray,
    confounds: pd.DataFrame | None,
    model: ModelSpec,
    run: int,
) -> pd.DataFrame:
    try:
        return make_first_level_design_matrix(
            frame_times,
            events=None,
            hrf_model=None,
            drift_model=model.drift_model,
            high_pass=model.high_pass,
            drift_order=model.drift_order,
            add_regs=confounds,
            min_onset=model.min_onset,
            oversampling=model.oversampling,
        )
    except (NotImplementedError, ValueError) as error:
        raise ValueError(
            f"run {run} nuisance design compilation failed: {error}"
        ) from error


def validate_design_matrix(design: pd.DataFrame, run: int) -> None:
    if design.columns.has_duplicates:
        duplicates = design.columns[design.columns.duplicated()].tolist()
        raise ValueError(f"run {run} design has duplicate columns: {duplicates}")
    if not np.isfinite(design.to_numpy()).all():
        raise ValueError(f"run {run} design must be finite")


def select_modeled_events(
    events: pd.DataFrame,
    frame_times: np.ndarray,
    min_onset: float,
    run: int,
) -> tuple[pd.DataFrame, int, float]:
    cutoff = float(frame_times[0] + min_onset)
    excluded = events["onset"].to_numpy(dtype=float) < cutoff
    count = int(excluded.sum())
    if count:
        label = "event" if count == 1 else "events"
        warnings.warn(
            f"run {run}: excluding {count} {label} earlier than "
            f"the min_onset cutoff {cutoff:g}",
            UserWarning,
            stacklevel=2,
        )
    modeled = events.loc[~excluded].reset_index(drop=True)
    return modeled, count, cutoff


def _select_confounds(
    confounds: pd.DataFrame, names: tuple[str, ...], run: int
) -> pd.DataFrame | None:
    if not names:
        return None
    missing = [name for name in names if name not in confounds]
    if missing:
        raise ValueError(f"run {run} missing confounds: {', '.join(missing)}")
    raw = confounds.loc[:, list(names)]
    selected = raw.apply(pd.to_numeric, errors="coerce")
    bad = [n for n in names if selected[n].isna().sum() > raw[n].isna().sum()]
    if bad:
        raise ValueError(f"run {run} non-numeric confound columns: {', '.join(bad)}")
    if not np.isfinite(selected.to_numpy()).all():
        raise ValueError(f"run {run} selected confounds must be finite")
    return selected
