"""Load compact per-session HRF and beta summaries in a common spatial order."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from boldtailor.hrf_library import HrfLibrary, legacy_fingerprint
from boldtailor.cifti import read_scalar
from boldtailor.diagnostics import ONE_SAMPLE_T_NAMES as ACTIVATION_NAMES
from boldtailor.reliability import library_indices
from boldtailor.workflow.files import bids_label
from boldtailor.workflow.export_cifti import R2_NAMES
from .session_hrf_cache import MAP_NAMES as HRF_NAMES

METRICS = ("mean_beta", "task_t", "task_delta_r2", "rt_r", "rt_abs_r")
GLM_UNITS = {
    "task": "native signal units",
    "response_time": "native signal units per second",
    "response_time_duration": "native signal units for an event of the reference duration",
}
RT_REGRESSORS = ("response_time", "response_time_duration")
ESTIMATORS = ("OLS", "FractionalCV", "RidgeCV", "Ridge")
TASK = "nsdcore"


def validate_sessions(subject, sessions, estimators):
    if not bids_label(subject, "sub"):
        raise ValueError("subject must be a BIDS subject label")
    if (
        len(sessions) < 2
        or len(set(sessions)) != len(sessions)
        or any(not bids_label(s, "ses") for s in sessions)
    ):
        raise ValueError("Provide at least two unique BIDS sessions")
    if (
        not estimators
        or len(set(estimators)) != len(estimators)
        or any(e not in ESTIMATORS for e in estimators)
    ):
        raise ValueError(f"estimators must be unique entries from {ESTIMATORS}")


def summary_paths(output, subject, session, estimators):
    base = Path(output) / f"{subject}/{session}/func/{subject}_{session}_task-{TASK}"
    paths = dict(
        metadata=Path(f"{base}_desc-boldtailor_metadata.json"),
        parameters=Path(f"{base}_desc-HRF_library.tsv"),
        curves=Path(f"{base}_desc-HRF_library.npz"),
    )
    descriptors = {
        "HRFAll": ("selection",),
        "CanonicalGLM": ("effects",),
        "OptimizedGLM": ("effects", "rsquared"),
    }
    descriptors.update(
        {
            prefix + "Trial" + e: ("activation", "rsquared", "rtcorrelation")
            for e in estimators
            for prefix in ("Canonical", "Optimized")
        }
    )
    for descriptor, stats in descriptors.items():
        for stat in stats:
            paths[descriptor, stat] = Path(
                f"{base}_space-fsLR_den-91k_desc-{descriptor}_stat-{stat}.dscalar.nii"
            )
    return paths


def _close(saved, rebuilt):
    """Equal up to cross-platform floating-point noise in the kernel functions."""
    return saved.shape == rebuilt.shape and np.allclose(
        saved, rebuilt, rtol=0, atol=1e-9
    )


def _library(paths, metadata):
    table = pd.read_csv(paths["parameters"], sep="\t", float_precision="round_trip")
    library = HrfLibrary.from_table(table)
    with np.load(paths["curves"], allow_pickle=False) as archive:
        curves, times = archive["curves"], archive["times"]
    same = _close(curves, library.curves) and _close(times, library.times)
    # Outputs written before parameter-based fingerprints store the curve-byte hash.
    accepted = {library.fingerprint, legacy_fingerprint(library, curves)}
    if not same or metadata["library_fingerprint"] not in accepted:
        raise ValueError(f"Saved HRF library is inconsistent: {paths['curves']}")
    return library


def _beta(paths, brain, descriptor):
    activation = read_scalar(paths[descriptor, "activation"], brain, ACTIVATION_NAMES)
    r2 = read_scalar(paths[descriptor, "rsquared"], brain, R2_NAMES)
    rt = read_scalar(
        paths[descriptor, "rtcorrelation"], brain, ["all_runs", "odd_runs", "even_runs"]
    )
    return np.stack([activation[0], activation[1], r2[2], rt[0], np.abs(rt[0])])


def glm_metrics(regressors):
    """Task and the one RT regressor the session's task model fitted.

    ConsDurRTMod saves the ``response_time`` slope and ConsDurRTDur the
    ``response_time_duration`` response; ConsDurNoRT has no RT effect to pair.
    """
    fitted = [name for name in RT_REGRESSORS if name in regressors]
    if "task" not in regressors or len(fitted) != 1:
        raise ValueError(
            "Saved GLM needs task and one response-time regressor "
            f"({' or '.join(RT_REGRESSORS)}), not {list(regressors)}"
        )
    return ("task", fitted[0])


def _glm_effects(path, brain, regressors, metrics):
    """Task and RT effect maps, read with the session's saved regressor names."""
    effects = read_scalar(path, brain, regressors)
    return effects[[regressors.index(name) for name in metrics]]


def load_one_session(output, subject, session, estimators):
    paths = summary_paths(output, subject, session, estimators)
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing result for {session}: {path}")
    metadata = json.loads(paths["metadata"].read_text())
    library = _library(paths, metadata)
    brain = nib.load(paths["HRFAll", "selection"]).header.get_axis(1)
    ids = read_scalar(paths["HRFAll", "selection"], brain, HRF_NAMES)[0]
    library_indices(ids, len(library.curves))
    regressors = list(metadata["regressors"])
    metrics = glm_metrics(regressors)
    return dict(
        session=session,
        brain=brain,
        library=library,
        metadata=metadata,
        hrf_indices=ids,
        sources=list(paths.values()),
        glm_metrics=metrics,
        task_delta_r2=read_scalar(
            paths["OptimizedGLM", "rsquared"], brain, R2_NAMES
        )[R2_NAMES.index("task_delta_r2")],
        glm={
            prefix: _glm_effects(
                paths[prefix + "GLM", "effects"], brain, regressors, metrics
            )
            for prefix in ("Canonical", "Optimized")
        },
        beta={
            e: {
                prefix: _beta(paths, brain, prefix + "Trial" + e)
                for prefix in ("Canonical", "Optimized")
            }
            for e in estimators
        },
    )


def _compatible(first, other, estimators):
    if other["brain"] != first["brain"]:
        raise ValueError("Sessions have different grayordinate axes")
    if other["library"].fingerprint != first["library"].fingerprint:
        raise ValueError("Sessions must use the same HRF library")
    if other["glm_metrics"] != first["glm_metrics"]:
        raise ValueError("Sessions use different GLM regressors")
    keys = (
        "noise_model",
        "trimming",
        "high_pass",
        "hrf_selection",
        "task_model_fingerprint",
        "hrf_normalization",
    )
    for key in keys:
        if other["metadata"].get(key) != first["metadata"].get(key):
            raise ValueError(f"Sessions use different {key}")
    if any(e != "OLS" for e in estimators):
        for key in (
            "ridge_mode",
            "ridge_fractions",
            "ridge_alphas",
            "ridge_alpha",
            "ridge_percentile",
            "encoding_mode",
        ):
            a, b = (r["metadata"]["settings"].get(key) for r in (first, other))
            if a != b:
                raise ValueError(f"Sessions use different {key}")


def load_sessions(output, subject, sessions, *, estimators=("OLS", "FractionalCV")):
    """Read existing summaries; no raw BOLD reads or model fitting occur here."""
    sessions, estimators = list(sessions), list(estimators)
    validate_sessions(subject, sessions, estimators)
    records = [load_one_session(output, subject, s, estimators) for s in sessions]
    for record in records[1:]:
        _compatible(records[0], record, estimators)
    return dict(
        subject=subject,
        sessions=sessions,
        estimators=estimators,
        brain=records[0]["brain"],
        library=records[0]["library"],
        records=records,
        metrics=METRICS,
        glm_metrics=records[0]["glm_metrics"],
    )
