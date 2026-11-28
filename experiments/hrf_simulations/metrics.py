"""Scale-invariant HRF recovery metrics; failures remain explicit."""

import numpy as np

TIMES = np.arange(501) * 0.1
SHAPES = ("fwhm", "onset", "undershoot")


def curve(candidate):
    values = candidate.kernel(0.1, 1)
    values = np.interp(TIMES, np.arange(len(values)) * 0.1, values, right=0.0)
    return values / values.max()


def _crossing(i, j, values, level):
    """Interpolated time between samples i and j where values reach level."""
    a, b = values[i], values[j]
    return TIMES[i] + (level - a) / (b - a) * (TIMES[j] - TIMES[i])


def _before(values, peak, level):
    below = np.flatnonzero(values[:peak] < level)
    if not len(below):
        return TIMES[0]
    return _crossing(below[-1], below[-1] + 1, values, level)


def _after(values, peak, level):
    below = np.flatnonzero(values[peak:] < level)
    if not len(below):
        return TIMES[-1]
    j = peak + below[0]
    return _crossing(j - 1, j, values, level)


def shape_descriptors(values):
    """Peak time, main-lobe FWHM, 10%-of-peak onset and undershoot depth.

    ``values`` is a unit-peak curve on ``TIMES``; widths and onsets interpolate
    between samples, and the undershoot is the deepest dip after the peak.
    """
    values = np.asarray(values, dtype=float)
    peak = int(np.argmax(values))
    return dict(
        peak_time=float(TIMES[peak]),
        fwhm=float(_after(values, peak, 0.5) - _before(values, peak, 0.5)),
        onset=float(_before(values, peak, 0.1)),
        undershoot=float(max(0.0, -values[peak:].min())),
    )


def _candidate_id(candidate):
    return candidate.id


def recovery(candidate, truth):
    if candidate is None:
        return dict(
            failed=True,
            curve_rmse=np.nan,
            curve_correlation=np.nan,
            peak_bias_seconds=np.nan,
            peak_absolute_error=np.nan,
            **{f"{name}_bias": np.nan for name in SHAPES},
            candidate_id=-1,
        )
    a, b = curve(candidate), curve(truth)
    selected, true = shape_descriptors(a), shape_descriptors(b)
    bias = selected["peak_time"] - true["peak_time"]
    return dict(
        failed=False,
        curve_rmse=float(np.sqrt(np.mean((a - b) ** 2))),
        curve_correlation=float(np.corrcoef(a, b)[0, 1]),
        peak_bias_seconds=bias,
        peak_absolute_error=abs(bias),
        **{f"{name}_bias": selected[name] - true[name] for name in SHAPES},
        candidate_id=_candidate_id(candidate),
    )


def library_floor(truth, library):
    rows = [recovery(k, truth) for k in library.candidates]
    return dict(
        min_curve_rmse=min(r["curve_rmse"] for r in rows),
        max_curve_correlation=max(r["curve_correlation"] for r in rows),
        min_peak_absolute_error=min(r["peak_absolute_error"] for r in rows),
    )
