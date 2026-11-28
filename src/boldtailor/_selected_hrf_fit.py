"""Apply an identified HRF assignment, fitting only its feature groups."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from boldtailor._run_design import TRIAL_DESIGN_MODEL, prepare_runs
from boldtailor.hrf_results import validate_selection
from boldtailor._hrf_design import HRF_NORMALIZATION
from boldtailor._constants import OVERSAMPLING
from boldtailor._single_trial_design import check_trial_ids, trial_table
from boldtailor._design_inputs import validate_events
from boldtailor._single_trial_fit import fit_trial_run
from boldtailor._fractional_ridge import (
    regularization,
    fit_fraction_run,
    fraction_metadata,
)
from boldtailor.single_trial_results import (
    SelectedTrialDesign,
    SingleTrialResult,
    assemble_trial_result,
)
from boldtailor.data import AnalysisData, run_labels_for
from boldtailor.hrf_results import HrfSelectionResult
from boldtailor.provenance import identity_activity
from boldtailor._fit_lifecycle import finish_fit, fit_operation


def _tables(data, labels):
    for events, times, label in zip(data.events, data.frame_times, labels, strict=True):
        validate_events(events, times, label)
    trials = trial_table(data.events, labels)
    for run, confounds in enumerate(data.confounds):
        check_trial_ids(trials.trial_id[trials.run_index == run], confounds)
    return trials


def _update_design_hash(digest, run_index, cid, x, nuisance):
    """Feed one (run, HRF) design into the digest without retaining it."""
    values = np.column_stack([x, nuisance])
    digest.update(json.dumps([run_index, cid]).encode())
    digest.update(str(values.shape).encode())
    digest.update(np.asarray(values, dtype="<f8").tobytes())


def _fit_group(run, x, y, alpha, fractions):
    if fractions is None:
        return fit_trial_run(x, run.nuisance, y, alpha=alpha)
    return fit_fraction_run(x, run.nuisance, y, fractions=fractions)


@dataclass(frozen=True, kw_only=True, eq=False)
class GroupRunFit:
    """One run's fits over every HRF group, assembled in feature order."""

    betas: np.ndarray
    full_sse: np.ndarray
    nuisance_sse: np.ndarray
    total_ss: np.ndarray
    diagnostics: list[dict]
    ridge_alphas: np.ndarray
    design_digest: str


def _fit_run(run, y, ids, alpha, run_index, fractions=None) -> GroupRunFit:
    """Fit every HRF group of one run; digest its designs in HRF-ascending order."""
    digest = sha256()
    n_features = y.shape[1]
    betas = np.full((len(run.events), n_features), np.nan)
    full, null, total = (np.zeros(n_features) for _ in range(3))
    diagnostics = []
    alphas = np.full(n_features, np.nan)
    for cid in np.unique(ids[ids >= 0]):
        features = np.flatnonzero(ids == cid)
        x = run.trial_matrix(int(cid))
        part = None if fractions is None else fractions[features]
        fit = _fit_group(run, x, y[:, features], alpha, part)
        if fractions is not None:
            alphas[features] = fit.ridge_alphas
        betas[:, features] = fit.betas
        full[features] = fit.full_sse
        null[features] = fit.nuisance_sse
        total[features] = fit.total_ss
        _update_design_hash(digest, run_index, int(cid), x, run.nuisance)
        diagnostics.append(
            dict(
                run_index=run_index,
                hrf_id=int(cid),
                n_features=len(features),
                **fit.diagnostics,
            )
        )
    return GroupRunFit(
        betas=betas,
        full_sse=full,
        nuisance_sse=null,
        total_ss=total,
        diagnostics=diagnostics,
        ridge_alphas=alphas,
        design_digest=digest.hexdigest(),
    )


def _design_fingerprint(data, labels, fits):
    """Combine the runs' design digests with their sampling times and nuisance names."""
    digest = sha256()
    for fit, times, confounds, label in zip(
        fits, data.frame_times, data.confounds, labels, strict=True
    ):
        digest.update(fit.design_digest.encode())
        digest.update(np.asarray(times, dtype="<f8").tobytes())
        digest.update(json.dumps([label, list(confounds)]).encode())
    return digest.hexdigest()


def _fit_activity(data, selection, labels, alpha, assignment, fits, fractions=None):
    """Describe the fit and identify its designs."""
    activity = dict(
        name="selected_hrf_single_trial",
        library_fingerprint=selection.library.fingerprint,
        design_fingerprint=_design_fingerprint(data, labels, fits),
        hrf_assignment_fingerprint=assignment,
        feature_signature=selection.feature_signature,
        run_labels=list(labels),
        ridge_alpha=alpha,
        beta_units="native_signal",
        normalization="unit_l2_after_nuisance_projection",
        hrf_normalization=HRF_NORMALIZATION,
        noise_model="ols",
        oversampling=OVERSAMPLING,
        selection=identity_activity(selection.provenance),
    )
    if fractions is not None:
        activity.update(fraction_metadata(fractions))
    return activity


@dataclass(frozen=True)
class TrialDesignRecipe:
    """Retained prepared designs and fitted HRFs, without a captured closure."""

    runs: tuple
    fitted: frozenset

    def __call__(self, run, hrf_id):
        valid_run = isinstance(run, (int, np.integer)) and 0 <= run < len(self.runs)
        if not valid_run or hrf_id not in self.fitted:
            raise KeyError(f"no fitted design for run {run!r}, HRF {hrf_id!r}")
        design = self.runs[run]
        return np.column_stack([design.trial_matrix(int(hrf_id)), design.nuisance])


def _rebuilder(runs, ids):
    return TrialDesignRecipe(
        tuple(runs), frozenset(int(cid) for cid in np.unique(ids[ids >= 0]))
    )


def fit_selected_hrf_trials(
    data: AnalysisData,
    *,
    selection: HrfSelectionResult,
    ridge_alpha: float,
    run_labels: Sequence[str] | None,
    feature_signature: str | None,
    ridge_fraction: float | np.ndarray | None = None,
) -> SingleTrialResult:
    """Validate, fit and record trial betas using the selected HRF per feature."""
    with fit_operation("selected_hrf_single_trial", data.provenance) as operation:
        alpha, fractions = regularization(ridge_alpha, ridge_fraction, data.n_features)
        assignment = validate_selection(data, selection, feature_signature)
        labels = run_labels_for(data, run_labels)
        trials = _tables(data, labels)
        runs = prepare_runs(data, selection.library, TRIAL_DESIGN_MODEL)
        fits = [
            _fit_run(run, y, selection.hrf_indices, alpha, r, fractions)
            for r, (run, y) in enumerate(zip(runs, data.signals, strict=True))
        ]
        activity = _fit_activity(
            data, selection, labels, alpha, assignment, fits, fractions
        )
        provenance = finish_fit(operation, activity)
        design = SelectedTrialDesign(
            hrf_indices=selection.hrf_indices,
            design_fingerprint=activity["design_fingerprint"],
            selection_provenance=selection.provenance,
            _rebuild=_rebuilder(runs, selection.hrf_indices),
        )
        return assemble_trial_result(
            fits,
            trial_table=trials,
            design=design,
            ridge_alpha=alpha,
            ridge_fraction=fractions,
            diagnostics=[d for f in fits for d in f.diagnostics],
            provenance=provenance,
        )
