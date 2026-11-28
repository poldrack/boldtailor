"""One identified HRF per convolution; bases are never orthogonalized.

Kernels are stored at unit peak. Nilearn's convolution does not multiply by
the sampling step, so every event amplitude is scaled to make betas
independent of TR and oversampling. Under time-on-task scaling (the default for
condition columns) one constant per HRF makes an event of the reference
duration peak at one, so longer events give larger responses and a beta is the
peak BOLD response to a reference-duration event. Under peak scaling (always
used for single-trial columns) each event's own response peaks at one.
"""

import hashlib
from functools import lru_cache
import numpy as np

# _sample_condition is private to Nilearn. We rely on it returning the
# oversampled boxcar and its time grid for an event table (onset, duration,
# amplitude rows) so each event's peak can be scaled exactly as compute_regressor
# convolves it. pyproject pins nilearn<0.15 until that contract is re-verified
# against the next release (see docs/development.md).
from nilearn.glm.first_level.hemodynamic_models import _sample_condition, glover_hrf

from boldtailor._constants import MIN_ONSET, OVERSAMPLING
from boldtailor._design_inputs import validate_events, validate_onsets
from boldtailor.hrf_library import CANONICAL_PARAMETERS, HrfCandidate, peak_normalized

HRF_NORMALIZATION = "peak_one_event_response"
TIME_ON_TASK_NORMALIZATION = "peak_one_reference_event"
_CANONICAL = HrfCandidate(0, "spm", CANONICAL_PARAMETERS)
_UNIDENTIFIED = "hrf must be 'spm', 'glover', or an identified HrfCandidate"


def _glover_kernel(tr, oversampling=OVERSAMPLING):
    return peak_normalized(glover_hrf(tr, oversampling))


# Nilearn names columns after the callable; every package kernel is "kernel".
_glover_kernel.__name__ = "kernel"


def hrf_model(candidate):
    """Peak-one kernel callable for 'spm', 'glover', or an HrfCandidate."""
    if isinstance(candidate, str):
        named = {"spm": _CANONICAL.kernel, "glover": _glover_kernel}
        if candidate not in named:
            raise ValueError(_UNIDENTIFIED)
        return named[candidate]
    if not isinstance(candidate, HrfCandidate):
        raise ValueError(_UNIDENTIFIED)
    return candidate.kernel


def hrf_kernel(model, tr, oversampling=OVERSAMPLING):
    """Read-only peak-one kernel for a basis name or candidate."""
    return hrf_model(model)(tr, oversampling)


def resolve_hrf(model):
    """Peak-one callable for plain 'spm'/'glover'; other bases pass to Nilearn."""
    return hrf_model(model) if model in ("spm", "glover") else model


def identified_candidate(candidate):
    """The identified candidate for 'spm' or an HrfCandidate; others are rejected."""
    if isinstance(candidate, str) and candidate == "spm":
        return _CANONICAL
    if not isinstance(candidate, HrfCandidate):
        raise ValueError("hrf must be 'spm' or an identified HrfCandidate")
    return candidate


def hrf_metadata(candidate):
    candidate = identified_candidate(candidate)
    return dict(
        id=candidate.id,
        kind=candidate.kind,
        parameters=list(candidate.parameters),
        kernel_fingerprint=hashlib.sha256(
            candidate.kernel(0.1, 1).tobytes()
        ).hexdigest(),
        normalization=HRF_NORMALIZATION,
    )


def boxcar_response_peak(kernel, count):
    """Exact peak of a ``count``-sample unit boxcar convolved with the kernel."""
    kernel = np.asarray(kernel, dtype=float)
    n = max(1, int(count))
    prefix = np.r_[0.0, np.cumsum(kernel)]
    j = np.arange(len(kernel) + n - 1)
    upper = np.minimum(j + 1, len(kernel))
    lower = np.maximum(0, j - n + 1)
    peak = float(np.max(prefix[upper] - prefix[lower]))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("event response must have a finite positive peak")
    return peak


def _count_scales(kernel, counts):
    unique, inverse = np.unique(np.maximum(1, counts), return_inverse=True)
    peaks = np.array([boxcar_response_peak(kernel, n) for n in unique])
    return 1 / peaks[inverse.reshape(-1)]


def _realized_counts(onsets, durations, frame_times, oversampling, min_onset):
    """Samples Nilearn's boxcar occupies for each event on its oversampled grid."""
    timing = np.column_stack(
        [np.asarray(onsets, dtype="<f8"), np.asarray(durations, dtype="<f8")]
    )
    starts, stops, *_ = _boxcar_sampling(
        timing.tobytes(),
        np.asarray(frame_times, dtype="<f8").tobytes(),
        int(oversampling),
        float(min_onset),
    )
    return stops - starts


def event_response_scales(
    kernel_fn,
    onsets,
    durations,
    frame_times,
    oversampling=OVERSAMPLING,
    min_onset=MIN_ONSET,
):
    """Amplitudes giving each event's realized oversampled response a unit peak."""
    kernel = kernel_fn(frame_tr(frame_times), oversampling)
    counts = _realized_counts(onsets, durations, frame_times, oversampling, min_onset)
    return _count_scales(kernel, counts)


def event_normalization(event_scaling):
    """Provenance name of the event normalization for a scaling mode."""
    if event_scaling == "peak":
        return HRF_NORMALIZATION
    return TIME_ON_TASK_NORMALIZATION


def reference_count(reference_duration, frame_times, oversampling=OVERSAMPLING):
    """Oversampled samples of a reference boxcar starting on Nilearn's grid."""
    step = frame_tr(frame_times) / oversampling
    return max(1, int(np.ceil(reference_duration / step - 1e-9)))


def reference_scale(kernel_fn, reference_duration, frame_times, oversampling):
    """One amplitude for every event: a reference-duration event peaks at one."""
    kernel = kernel_fn(frame_tr(frame_times), oversampling)
    count = reference_count(reference_duration, frame_times, oversampling)
    return 1 / boxcar_response_peak(kernel, count)


def frame_tr(frame_times):
    """Nilearn's kernel TR: the minimal frame spacing."""
    return float(np.min(np.diff(np.asarray(frame_times, dtype=float))))


def scale_event_amplitudes(
    events, kernel_fn, frame_times, oversampling, min_onset, reference_duration=None
):
    """Events with modulation scaled by the reference scale (time on task), or,
    when ``reference_duration`` is None, so each response peaks at one."""
    if reference_duration is not None:
        scales = reference_scale(
            kernel_fn, reference_duration, frame_times, oversampling
        )
    else:
        scales = event_response_scales(
            kernel_fn,
            events.onset,
            events.duration,
            frame_times,
            oversampling,
            min_onset,
        )
    modulation = events["modulation"] if "modulation" in events else 1.0
    return events.assign(modulation=modulation * scales)


@lru_cache(maxsize=64)
def _boxcar_sampling(timing_bytes, times_bytes, oversampling, min_onset):
    """Read-only event and acquisition positions on Nilearn's oversampled grid."""
    timing = np.frombuffer(timing_bytes, dtype="<f8").reshape(-1, 2)
    times = np.frombuffer(times_bytes, dtype="<f8")
    condition = np.vstack([timing.T, np.ones(len(timing))])
    # Pinned Nilearn 0.14: retain its precise event grid and impulse convention.
    _, grid = _sample_condition(condition, times, oversampling, min_onset)
    starts = np.minimum(np.searchsorted(grid, timing[:, 0]), len(grid) - 1)
    stops = np.minimum(np.searchsorted(grid, timing.sum(axis=1)), len(grid) - 1)
    stops = np.where((stops == starts) & (stops < len(grid) - 1), stops + 1, stops)
    upper = np.searchsorted(grid, times)
    lower = upper - 1
    fraction = (times - grid[lower]) / (grid[upper] - grid[lower])
    arrays = (starts, stops, lower, upper, fraction)
    for array in arrays:
        array.setflags(write=False)
    return arrays


def trial_regressors(events, frame_times, candidate):
    """Convolve unit-peak boxcars using kernel prefix sums on Nilearn's grid.

    A sampled boxcar [a,b) convolved with h equals H[j-a]-H[j-b], where H
    is the cumulative kernel. Evaluate only the two samples needed for each
    acquisition's linear interpolation. Every candidate, including canonical
    SPM, takes this path; it is pinned to Nilearn's compute_regressor.
    """
    times = np.asarray(frame_times, dtype=float)
    validate_events(events, times, "trials")
    validate_onsets(events.onset, times, "trial onset")
    timing = np.asarray(events[["onset", "duration"]], dtype="<f8").tobytes()
    starts, stops, lower, upper, fraction = _boxcar_sampling(
        timing,
        np.asarray(times, dtype="<f8").tobytes(),
        int(OVERSAMPLING),
        float(MIN_ONSET),
    )
    tr = frame_tr(times)
    kernel = hrf_kernel(candidate, tr, OVERSAMPLING)
    scales = _count_scales(kernel, stops - starts)
    prefix = np.r_[0.0, np.cumsum(kernel)]

    def sampled(indices):
        a = np.clip(indices[:, None] - starts + 1, 0, len(kernel))
        b = np.clip(indices[:, None] - stops + 1, 0, len(kernel))
        return prefix[a] - prefix[b]

    values = (1 - fraction[:, None]) * sampled(lower) + fraction[:, None] * sampled(
        upper
    )
    values = values * scales
    if not np.isfinite(values).all() or not np.all(np.any(values != 0, axis=0)):
        raise ValueError("trial has no supported sampled response")
    return values
