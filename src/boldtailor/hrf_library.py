"""Deterministic, peak-normalized HRFs; candidate 0 is Nilearn's SPM shape."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
from itertools import product
import json
from copy import deepcopy
from types import MappingProxyType

import numpy as np
import pandas as pd
from nilearn.glm.first_level.hemodynamic_models import spm_hrf
from scipy.stats import gamma, qmc

from boldtailor._arrays import readonly_array
from boldtailor._constants import OVERSAMPLING
from boldtailor._scalars import is_integer

_INTEGRAL_RATIO_TOLERANCE = 1e-12
GLMSINGLE_HRF_COUNT = 20  # columns of GLMsingle's getcanonicalhrflibrary.tsv
_GLMSINGLE_DT = 0.1  # the published library is sampled at 0.1 s from onset
_KINDS = ("spm", "double_gamma", "glmsingle")

PARAMETER_NAMES = (
    "response_delay",
    "undershoot_delay",
    "response_dispersion",
    "undershoot_dispersion",
    "response_undershoot_ratio",
    "onset_delay",
    "duration",
)
CANONICAL_PARAMETERS = (6.0, 16.0, 1.0, 1.0, 6.0, 0.0, 32.0)
TIMING_NAMES = (
    "response_peak",
    "response_sd",
    "undershoot_peak",
    "undershoot_sd",
    "undershoot_depth",
    "onset",
    "duration",
)
REALIZED_NAMES = (
    "peak_time",
    "response_fwhm",
    "trough_time",
    "undershoot_fwhm",
    "trough_depth",
    "onset",
    "duration",
)
TIMING_BOUNDS = MappingProxyType(
    {
        "peak_time": (2.5, 8.5),
        "response_fwhm": (2.0, 6.5),
        "trough_time": (8.0, 19.0),
        "undershoot_fwhm": (4.0, 10.0),
        "trough_depth": (0.01, 0.4),
    }
)
LOG_SCALED_TIMING = ("trough_depth",)  # sampled log-uniformly over their bounds
_REALIZED_DT = 0.01
_MIN_TROUGH = 1e-6  # relative to the unit peak; smaller dips are round-off
_MAX_DRAW_FACTOR = 64  # give up when this many Sobol points per sample are drawn


def _parameters(values):
    try:
        values = tuple(float(v) for v in values)
    except (TypeError, ValueError) as error:
        raise ValueError("HRF parameters must be seven finite numbers") from error
    if len(values) != 7 or not np.isfinite(values).all():
        raise ValueError("HRF parameters must be seven finite numbers")
    if min(values[:5]) <= 0 or not 0 <= values[5] < values[6]:
        raise ValueError("HRF delays, dispersions, ratio and duration must be positive")
    return values


def _rounded(parameters):
    """Parameters at 6 significant digits: the precision that defines a candidate.

    Sampled parameters differ across platforms at the 1e-12 level, and kernel
    curves at the 1e-14 level, so neither may enter a library's identity.
    """
    return [float(f"{p:.6g}") for p in parameters]


def _sampling(tr, oversampling):
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError("TR must be positive and finite")
    if not is_integer(oversampling) or oversampling < 1:
        raise ValueError("oversampling must be a positive integer")
    return float(tr) / int(oversampling)


def peak_normalized(values):
    """Scale a sampled kernel to unit peak so betas are peak BOLD responses."""
    if not np.isfinite(values).all() or np.max(values) <= 0:
        raise ValueError("HRF kernel must be finite with a positive peak")
    return readonly_array(values / np.max(values))


@lru_cache(maxsize=1)
def glmsingle_hrf_curves():
    """GLMsingle's 20 empirical HRFs, ``(20, 501)`` at 0.1 s, each at unit peak.

    Copied unchanged from ``glmsingle/hrf/getcanonicalhrflibrary.tsv``
    (cvnlab/GLMsingle, BSD-3; see ``_resources/glmsingle_hrf_library.md``)
    and rescaled here so every candidate shares the package's peak-one
    convention.
    """
    path = files("boldtailor._resources").joinpath("glmsingle_hrf_library.tsv")
    with path.open("rb") as handle:
        curves = np.loadtxt(handle).T
    return readonly_array(curves / curves.max(axis=1, keepdims=True))


def _glmsingle_index(values):
    try:
        (index,) = values
    except (TypeError, ValueError) as error:
        raise ValueError("GLMsingle candidates take one library index") from error
    if not is_integer(index) or not 1 <= index <= GLMSINGLE_HRF_COUNT:
        raise ValueError(f"GLMsingle library index must be 1..{GLMSINGLE_HRF_COUNT}")
    return (int(index),)


def _kernel_samples(duration, dt):
    """Number of samples covering ``duration`` at ``dt``; no extra tail sample
    when the ratio is numerically an integer (TR inferred from frame
    differences carries roundoff)."""
    ratio_samples = duration / dt
    nearest = round(ratio_samples)
    if abs(ratio_samples - nearest) <= _INTEGRAL_RATIO_TOLERANCE * max(
        1, ratio_samples
    ):
        ratio_samples = nearest
    return int(np.ceil(ratio_samples))


def _double_gamma_kernel(parameters, dt):
    a, b, c, d, ratio, onset, duration = parameters
    times = np.arange(_kernel_samples(duration, dt)) * dt - onset
    return gamma.pdf(times, a / c, scale=c) - gamma.pdf(times, b / d, scale=d) / ratio


def _glmsingle_kernel(index, dt):
    curve = glmsingle_hrf_curves()[index - 1]
    source = np.arange(len(curve)) * _GLMSINGLE_DT
    # every sample lies within the published 0..50 s record
    count = int(np.floor(source[-1] / dt + _INTEGRAL_RATIO_TOLERANCE)) + 1
    return np.interp(np.arange(count) * dt, source, curve)


class HrfCandidate:
    """Stable library index and identified kernel, sampled at TR/oversampling.

    ``parameters`` are the seven SPM double-gamma values for ``spm`` and
    ``double_gamma`` kinds and the one-based GLMsingle library index for
    ``glmsingle``. Every kernel is scaled to a peak of one.
    """

    __slots__ = ("_id", "_kind", "_parameters")

    def __init__(self, id: int, kind: str, parameters: tuple[float, ...]) -> None:
        if kind not in _KINDS:
            raise ValueError("unknown HRF kind")
        if kind == "glmsingle":
            resolved = _glmsingle_index(parameters)
        else:
            resolved = _parameters(parameters)
            if kind == "spm" and resolved != CANONICAL_PARAMETERS:
                raise ValueError(
                    "SPM candidate parameters must match the canonical kernel"
                )
        self._id = id
        self._kind = kind
        self._parameters = resolved

    @property
    def id(self) -> int:
        return self._id

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def parameters(self) -> tuple[float, ...]:
        return self._parameters

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HrfCandidate):
            return NotImplemented
        return (
            self._id == other._id
            and self._kind == other._kind
            and self._parameters == other._parameters
        )

    def __hash__(self) -> int:
        return hash((self._id, self._kind, self._parameters))

    def __repr__(self) -> str:
        return (
            f"HrfCandidate(id={self._id!r}, kind={self._kind!r}, "
            f"parameters={self._parameters!r})"
        )

    def kernel(self, tr, oversampling=OVERSAMPLING):
        dt = _sampling(tr, oversampling)
        if self._kind == "spm":
            return peak_normalized(spm_hrf(tr, oversampling))
        if self._kind == "glmsingle":
            return peak_normalized(_glmsingle_kernel(self._parameters[0], dt))
        return peak_normalized(_double_gamma_kernel(self._parameters, dt))


class HrfLibrary:
    """Owned candidate order and 0.1-second curves; table access returns a copy.

    ``fingerprint`` hashes candidate IDs, kinds, and parameters rounded to 6
    significant digits, so it is stable across platforms and through the
    parameter-table round trip; see :func:`legacy_fingerprint` for the older
    curve-byte hash stored in earlier outputs.
    """

    __slots__ = ("_candidates", "_curves", "_times", "_fingerprint", "_origin")

    def __init__(
        self,
        candidates: tuple[HrfCandidate, ...],
        origin: Mapping[str, object] | None = None,
    ) -> None:
        resolved = tuple(candidates)
        if (
            not resolved
            or resolved[0].kind != "spm"
            or any(c.id != i for i, c in enumerate(resolved))
        ):
            raise ValueError(
                "library requires canonical candidate 0 and ordered stable IDs"
            )
        kernels = [c.kernel(0.1, 1) for c in resolved]
        curves = np.zeros((len(kernels), max(map(len, kernels))))
        for row, values in zip(curves, kernels, strict=True):
            row[: len(values)] = values
        identity = [(c.id, c.kind, _rounded(c.parameters)) for c in resolved]
        digest = sha256(json.dumps(identity).encode()).hexdigest()
        self._candidates = resolved
        self._curves = readonly_array(curves)
        self._times = readonly_array(np.arange(curves.shape[1]) * 0.1)
        self._fingerprint = digest
        self._origin: dict[str, object] = deepcopy(dict(origin or {}))

    @property
    def candidates(self) -> tuple[HrfCandidate, ...]:
        return self._candidates

    @property
    def curves(self) -> np.ndarray:
        return self._curves

    @property
    def times(self) -> np.ndarray:
        return self._times

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def origin(self) -> Mapping[str, object]:
        """Read-only view of an owned copy; nested values are copies too."""
        return MappingProxyType(deepcopy(self._origin))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HrfLibrary):
            return NotImplemented
        return (
            self._candidates == other._candidates
            and self._fingerprint == other._fingerprint
        )

    def __hash__(self) -> int:
        return hash((self._candidates, self._fingerprint))

    def __repr__(self) -> str:
        return (
            f"HrfLibrary(candidates={self._candidates!r}, "
            f"fingerprint={self._fingerprint!r})"
        )

    @classmethod
    def from_parameters(cls, parameters, origin=None, *, include_glmsingle=False):
        """Canonical SPM, the sorted double-gamma rows, then (optionally) the
        20 GLMsingle kernels, with stable consecutive IDs."""
        rows = [_parameters(row) for row in parameters]
        if len(rows) != len(set(rows)):
            raise ValueError("duplicate HRF parameter rows")
        canonical = HrfCandidate(0, "spm", CANONICAL_PARAMETERS)
        custom = [
            HrfCandidate(i, "double_gamma", row)
            for i, row in enumerate(sorted(rows), 1)
        ]
        if include_glmsingle:
            custom.extend(_glmsingle_candidates(len(custom) + 1))
        origin = (
            origin
            if origin is not None
            else {"kind": "explicit", "n_candidates": len(custom)}
        )
        return cls((canonical, *custom), origin=origin)

    @classmethod
    def from_table(cls, table, origin=None):
        """Rebuild a library from its :attr:`parameter_table`."""
        table = pd.DataFrame(table)
        rows = table.loc[table.kind == "double_gamma", list(PARAMETER_NAMES)].to_numpy()
        empirical = table.loc[table.kind == "glmsingle", "source_index"].tolist()
        if empirical and empirical != list(range(1, GLMSINGLE_HRF_COUNT + 1)):
            raise ValueError("table must list every GLMsingle kernel in order or none")
        return cls.from_parameters(rows, origin, include_glmsingle=bool(empirical))

    @property
    def parameter_bounds(self):
        """Per-parameter ``low``/``high`` over the six sampled box parameters.

        Computed over custom candidates; canonical SPM is used only when there
        are none. A parameter shared by all candidates has zero width.
        """
        rows = self._custom_parameters()
        return pd.DataFrame(
            {"low": rows.min(axis=0), "high": rows.max(axis=0)},
            index=list(PARAMETER_NAMES[:6]),
        )

    def _custom_parameters(self):
        rows = [c.parameters[:6] for c in self.candidates if c.kind == "double_gamma"]
        return np.array(rows or [CANONICAL_PARAMETERS[:6]], dtype=float)

    @property
    def informative_parameters(self) -> tuple[str, ...]:
        """Sampled parameters with at least three distinct custom values.

        Constant and two-level grid parameters put every pick at an edge, so
        they are excluded from the scalar ``at_parameter_bound`` diagnostic.
        """
        rows = self._custom_parameters()
        return tuple(
            name
            for name, column in zip(PARAMETER_NAMES[:6], rows.T, strict=True)
            if len(np.unique(column)) >= 3 and np.ptp(column) > 0
        )

    def candidate_bound_flags(self, margin=0.02):
        """Per-candidate ``(n_candidates, 6, 2)`` flags for ``[low, high]`` edges.

        True where a custom candidate's parameter lies within ``margin`` of the
        box width of that edge; canonical SPM rows are False.
        """
        bounds = self.parameter_bounds
        low, high = bounds["low"].to_numpy(), bounds["high"].to_numpy()
        tol = margin * (high - low)
        params = np.array([_box_parameters(c)[:6] for c in self.candidates])
        flags = np.stack([params - low <= tol, high - params <= tol], axis=-1)
        flags[[c.kind != "double_gamma" for c in self.candidates]] = False
        return flags

    @property
    def parameter_table(self):
        """One row per candidate: SPM parameters (NaN for empirical kernels),
        the GLMsingle ``source_index`` (NaN otherwise), and the 0.1 s peak time."""
        rows = []
        for candidate, curve in zip(self.candidates, self.curves, strict=True):
            rows.append(
                dict(
                    hrf_id=candidate.id,
                    kind=candidate.kind,
                    **dict(
                        zip(PARAMETER_NAMES, _box_parameters(candidate), strict=True)
                    ),
                    source_index=_source_index(candidate),
                    peak_time=float(self.times[np.argmax(curve)]),
                )
            )
        return pd.DataFrame(rows)

    @property
    def timing_table(self):
        """Both parameterizations per candidate: SPM gamma values, lobe timing,
        and realized timing. Gamma columns are NaN for empirical kernels; the
        realized trough columns are NaN when a kernel has no undershoot."""
        return pd.DataFrame([_timing_row(c) for c in self.candidates])


def _box_parameters(candidate):
    if candidate.kind == "glmsingle":
        return (np.nan,) * len(PARAMETER_NAMES)
    return candidate.parameters


def _source_index(candidate):
    return float(candidate.parameters[0]) if candidate.kind == "glmsingle" else np.nan


def _timing_row(candidate):
    row = dict(hrf_id=candidate.id, kind=candidate.kind)
    row.update(zip(PARAMETER_NAMES, _box_parameters(candidate), strict=True))
    if candidate.kind == "glmsingle":
        row.update(dict.fromkeys(TIMING_NAMES[:6], np.nan))
        realized = _glmsingle_realized(candidate.parameters[0])
    else:
        row.update(
            zip(
                TIMING_NAMES[:6],
                timing_parameters(candidate.parameters)[:6],
                strict=True,
            )
        )
        realized = realized_timing(candidate.parameters)
    row.update(zip(REALIZED_NAMES[:5], realized, strict=True))
    return row


def _glmsingle_realized(index):
    """Realized timing of a GLMsingle kernel on the 0.01 s grid; the trough
    columns are NaN when the kernel has no undershoot."""
    curve = glmsingle_hrf_curves()[index - 1]
    source = np.arange(len(curve)) * _GLMSINGLE_DT
    times = np.arange(0.0, source[-1], _REALIZED_DT)
    dense = np.interp(times, source, curve)
    try:
        return _realized_from_curve(times, dense)
    except ValueError:
        peak = int(np.argmax(dense))
        peak_time, _ = _subgrid_extremum(times, dense, peak)
        return (peak_time, _width_at(times, dense, peak, 0.5), np.nan, np.nan, np.nan)


def _glmsingle_candidates(first_id):
    return [
        HrfCandidate(first_id + k, "glmsingle", (k + 1,))
        for k in range(GLMSINGLE_HRF_COUNT)
    ]


def _lobe_timing(delay, dispersion, onset):
    """Mode and standard deviation of a gamma lobe with shape delay/dispersion."""
    return onset + delay - dispersion, float(np.sqrt(delay * dispersion))


def _lobe_parameters(peak, sd, onset):
    """Invert :func:`_lobe_timing`: delay - dispersion = peak - onset, product = sd**2."""
    mode = peak - onset
    dispersion = (-mode + np.sqrt(mode * mode + 4.0 * sd * sd)) / 2.0
    return mode + dispersion, dispersion


def _lobe_height(delay, dispersion):
    return gamma.pdf(delay - dispersion, delay / dispersion, scale=dispersion)


def timing_parameters(parameters):
    """SPM gamma parameters to lobe timing: peak, SD, undershoot peak/SD, depth, onset.

    Peak and SD are the mode and standard deviation of each gamma lobe; depth is
    the undershoot lobe's height relative to the response lobe's height. The
    response peak predicts the sampled kernel's maximum to about 0.1 s; the
    undershoot values describe the lobe, not the trough of the combined curve.
    """
    a, b, c, d, ratio, onset, duration = _parameters(parameters)
    response_peak, response_sd = _lobe_timing(a, c, onset)
    undershoot_peak, undershoot_sd = _lobe_timing(b, d, onset)
    depth = (_lobe_height(b, d) / ratio) / _lobe_height(a, c)
    return (
        response_peak,
        response_sd,
        undershoot_peak,
        undershoot_sd,
        depth,
        onset,
        duration,
    )


def spm_parameters(timing):
    """Lobe timing (see :func:`timing_parameters`) back to SPM gamma parameters."""
    values = tuple(float(v) for v in timing)
    if len(values) != 7 or not np.isfinite(values).all():
        raise ValueError("timing parameters must be seven finite numbers")
    (
        response_peak,
        response_sd,
        undershoot_peak,
        undershoot_sd,
        depth,
        onset,
        duration,
    ) = values
    if (
        min(response_sd, undershoot_sd, depth) <= 0
        or min(response_peak, undershoot_peak) <= onset
    ):
        raise ValueError(
            "timing SDs and depth must be positive and peaks must follow the onset"
        )
    a, c = _lobe_parameters(response_peak, response_sd, onset)
    b, d = _lobe_parameters(undershoot_peak, undershoot_sd, onset)
    ratio = (_lobe_height(b, d) / _lobe_height(a, c)) / depth
    return _parameters((a, b, c, d, ratio, onset, duration))


def _dense_curve(parameters):
    a, b, c, d, ratio, onset, duration = parameters
    t = np.arange(0.0, duration, _REALIZED_DT) - onset
    curve = gamma.pdf(t, a / c, scale=c) - gamma.pdf(t, b / d, scale=d) / ratio
    peak = np.max(curve)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("double gamma has no finite positive response peak")
    return t + onset, curve / peak


def _subgrid_extremum(times, curve, index):
    """Parabolic refinement of a grid extremum: (time, value)."""
    if not 0 < index < len(curve) - 1:
        return float(times[index]), float(curve[index])
    y0, y1, y2 = curve[index - 1], curve[index], curve[index + 1]
    denominator = y0 - 2.0 * y1 + y2
    offset = 0.5 * (y0 - y2) / denominator if denominator != 0 else 0.0
    return float(times[index] + offset * _REALIZED_DT), float(
        y1 - 0.25 * (y0 - y2) * offset
    )


def _width_at(times, curve, index, level):
    """Width of the contiguous region around ``index`` where the curve is at least ``level``.

    ``level`` is compared with the same sign as the curve at ``index``; the
    crossing points are linearly interpolated between grid samples.
    """
    sign = 1.0 if curve[index] >= 0 else -1.0
    values, threshold = sign * curve, sign * level
    left = right = index
    while left > 0 and values[left - 1] >= threshold:
        left -= 1
    while right < len(values) - 1 and values[right + 1] >= threshold:
        right += 1
    start = times[left]
    if left > 0:
        start = times[left - 1] + _REALIZED_DT * (threshold - values[left - 1]) / (
            values[left] - values[left - 1]
        )
    stop = times[right]
    if right < len(values) - 1:
        stop = times[right] + _REALIZED_DT * (values[right] - threshold) / (
            values[right] - values[right + 1]
        )
    return float(stop - start)


def realized_timing(parameters):
    """Peak time, response FWHM, trough time, undershoot FWHM, and trough depth.

    All five are measured on the combined curve sampled at 0.01 s (extrema are
    refined parabolically, half-maximum crossings are interpolated). Depth is
    the trough amplitude relative to the unit peak and the undershoot FWHM is
    the width at half that depth. These are the quantities
    :func:`timing_hrf_library` samples; :func:`timing_parameters` describes the
    gamma lobes instead. Raises ``ValueError`` when the curve has no trough
    after its peak deeper than one part in a million of the peak.
    """
    times, curve = _dense_curve(_parameters(parameters))
    return _realized_from_curve(times, curve)


def _realized_from_curve(times, curve):
    peak, trough = int(np.argmax(curve)), int(np.argmin(curve))
    if trough <= peak or trough == len(curve) - 1 or curve[trough] > -_MIN_TROUGH:
        raise ValueError("double gamma has no trough after its peak")
    peak_time, _ = _subgrid_extremum(times, curve, peak)
    trough_time, minimum = _subgrid_extremum(times, curve, trough)
    return (
        peak_time,
        _width_at(times, curve, peak, 0.5),
        trough_time,
        _width_at(times, curve, trough, minimum / 2.0),
        -minimum,
    )


_REALIZED_TOLERANCES = (0.01, 0.02, 0.01, 0.02)  # seconds; depth is relative (1e-3)


def _realized_close(realized, target, depth_tolerance):
    times_close = all(
        abs(r - t) <= tol
        for r, t, tol in zip(
            realized[:4], target[:4], _REALIZED_TOLERANCES, strict=True
        )
    )
    return times_close and abs(realized[4] / target[4] - 1.0) <= depth_tolerance


def _corrected_lobe(lobe, realized, target, damping):
    peak, fwhm, trough, undershoot_fwhm, depth, onset, duration = target
    lobe[0] -= damping * (realized[0] - peak)
    lobe[1] *= (fwhm / realized[1]) ** damping
    lobe[2] -= damping * (realized[2] - trough)
    lobe[3] *= (undershoot_fwhm / realized[3]) ** damping
    lobe[4] *= (depth / realized[4]) ** damping
    lobe[0] = max(lobe[0], onset + 0.1)
    lobe[1] = min(max(lobe[1], 0.2), 6.0)
    lobe[2] = min(max(lobe[2], lobe[0] + 0.5), duration - 2.0)
    lobe[3] = min(max(lobe[3], 0.5), 12.0)
    return lobe


def _realized_error(realized, target, depth_tolerance):
    """Largest tolerance-scaled deviation between realized and target quantities."""
    scaled = [
        abs(r - t) / tol
        for r, t, tol in zip(
            realized[:4], target[:4], _REALIZED_TOLERANCES, strict=True
        )
    ]
    scaled.append(abs(realized[4] / target[4] - 1.0) / depth_tolerance)
    return max(scaled)


def spm_parameters_from_realized(
    timing, *, depth_tolerance=1e-3, max_iterations=200, stall_iterations=15
):
    """SPM gamma parameters whose combined curve realizes the requested timing.

    ``timing`` follows :data:`REALIZED_NAMES`: realized peak time, response
    FWHM, trough time, undershoot FWHM, trough depth, onset, duration. The
    gamma-lobe closed form (with SD = FWHM / 2.355) is the starting point and
    the lobe peak, SD, trough, undershoot SD, and depth are corrected by damped
    fixed-point iteration until the measured curve matches within 0.01 s
    (times), 0.02 s (widths), and ``depth_tolerance`` (relative). The five
    realized quantities are not independent for a double gamma; targets no
    double gamma can realize raise ``ValueError`` once the iteration stalls for
    ``stall_iterations`` steps or exhausts ``max_iterations``.
    """
    target = tuple(float(v) for v in timing)
    if len(target) != 7 or not np.isfinite(target).all():
        raise ValueError("realized timing parameters must be seven finite numbers")
    peak, fwhm, trough, undershoot_fwhm, depth, onset, duration = target
    lobe = [peak, fwhm / 2.355, trough, undershoot_fwhm / 2.355, depth, onset, duration]
    best, stalled = np.inf, 0
    for _ in range(max_iterations):
        try:
            candidate = spm_parameters(lobe)
            realized = realized_timing(candidate)
        except ValueError:
            lobe[4] = min(lobe[4] * 2.0, 5.0)
            lobe[2] = min(lobe[2] + 0.5, duration - 2.0)
            continue
        error = _realized_error(realized, target, depth_tolerance)
        if error <= 1.0:
            return candidate
        stalled = 0 if error < 0.99 * best else stalled + 1
        best = min(best, error)
        if stalled >= stall_iterations:
            break
        lobe = _corrected_lobe(lobe, realized, target, 0.6)
    raise ValueError(f"no feasible double gamma for realized timing {target[:5]}")


def expanded_hrf_library():
    """The original 648 double-gamma grid plus peak-scaled canonical SPM."""
    return HrfLibrary.from_parameters(
        product(
            (3, 4.5, 6),
            (10, 16),
            (0.5, 1, 1.5),
            (0.5, 1.5, 2.5),
            (2, 4, 6, 8),
            (0, 1, 2),
            (36,),
        ),
        origin={"kind": "expanded_grid"},
    )


def sobol_hrf_library(n_samples=512, *, seed=0):
    """Sample continuous HRF parameters, plus peak-scaled canonical SPM at ID zero.

    ``n_samples`` must be a positive power of two; ``seed`` must be a
    nonnegative integer. Scrambled Sobol points cover the six-dimensional
    parameter box of :func:`expanded_hrf_library`, with duration fixed at
    36 seconds. This balances parameter coverage, not waveform distances.
    Custom candidates are sorted by parameters, not Sobol sequence order.
    """
    points = _sobol_points(n_samples, seed, dimensions=6)
    parameters = qmc.scale(points, [3, 10, 0.5, 0.5, 2, 0], [6, 16, 1.5, 2.5, 8, 2])
    rows = np.column_stack([parameters, np.full(int(n_samples), 36.0)])
    origin = {"kind": "sobol", "n_samples": int(n_samples), "seed": int(seed)}
    return HrfLibrary.from_parameters(rows, origin={**origin, "duration": 36.0})


def _sobol_points(n_samples, seed, *, dimensions):
    """The first ``n_samples`` scrambled Sobol points (``n_samples`` a power of two)."""
    return next(_sobol_batches(n_samples, seed, dimensions=dimensions))


def _sobol_batches(n_samples, seed, *, dimensions):
    """Scrambled Sobol batches of ``n_samples``, ``n_samples``, ``2 n``, ``4 n``, ...

    The batch sizes keep the total drawn a power of two, so every prefix is a
    balanced Sobol set and the first batch equals :func:`_sobol_points`.
    """
    if (
        not is_integer(n_samples)
        or n_samples < 1
        or int(n_samples) & (int(n_samples) - 1)
    ):
        raise ValueError("n_samples must be a positive integer power of two")
    if not is_integer(seed) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    sampler = qmc.Sobol(d=dimensions, scramble=True, rng=int(seed))
    return _doubling_batches(sampler, int(n_samples))


def _doubling_batches(sampler, size):
    yield sampler.random_base2(size.bit_length() - 1)
    while True:
        yield sampler.random_base2(size.bit_length() - 1)
        size *= 2


def _timing_bounds(bounds):
    merged = dict(TIMING_BOUNDS)
    for name, values in dict(bounds or {}).items():
        if name not in merged:
            raise ValueError(f"bounds names must be timing parameters, not {name!r}")
        low, high = (float(v) for v in values)
        if not np.isfinite((low, high)).all() or low >= high:
            raise ValueError(f"bounds for {name!r} must be finite with low < high")
        if name in LOG_SCALED_TIMING and low <= 0:
            raise ValueError(f"bounds for {name!r} must be positive (log scale)")
        merged[name] = (low, high)
    return merged


def _scaled_timing(unit_points, limits):
    """Map unit-cube Sobol points onto the timing box, log-uniformly where listed."""
    columns = []
    for name, column in zip(REALIZED_NAMES[:5], unit_points.T, strict=True):
        low, high = limits[name]
        if name in LOG_SCALED_TIMING:
            columns.append(low * (high / low) ** column)
        else:
            columns.append(low + (high - low) * column)
    return np.column_stack(columns)


def _feasible_timing_rows(n_samples, seed, limits, onset, duration):
    """Accept the first ``n_samples`` realizable Sobol points; count the rest."""
    rows, rejected = [], 0
    for batch in _sobol_batches(n_samples, seed, dimensions=5):
        for row in _scaled_timing(batch, limits):
            try:
                rows.append(spm_parameters_from_realized((*row, onset, duration)))
            except ValueError:
                rejected += 1
            if len(rows) == int(n_samples):
                return rows, rejected
        if rejected > _MAX_DRAW_FACTOR * int(n_samples):
            raise ValueError("too few feasible timing samples; widen the bounds")


def timing_hrf_library(n_samples=512, *, seed=0, bounds=None, onset=0.0, duration=36.0):
    """Sample realized HRF timing with scrambled Sobol, plus canonical SPM at ID zero.

    The five sampled quantities follow :data:`REALIZED_NAMES` and are all
    measured on the combined curve: peak time, response FWHM, trough time,
    undershoot FWHM (width at half the trough depth), and trough depth relative
    to the peak. Each point is
    converted to SPM gamma parameters by :func:`spm_parameters_from_realized`;
    points no double gamma can realize are skipped deterministically, and the
    count skipped is recorded in ``origin["rejected"]``. ``onset`` is fixed
    because onset and response delay trade off into the same peak time, which
    is what makes the gamma-parameter box oversample near-identical waveforms.
    ``bounds`` overrides entries of :data:`TIMING_BOUNDS`. Quantities listed in
    :data:`LOG_SCALED_TIMING` (trough depth) are sampled log-uniformly over
    their bounds, the rest uniformly; ``origin["scales"]`` records which.
    Candidates are stored with their SPM parameters, so downstream modeling is
    unchanged.
    """
    limits = _timing_bounds(bounds)
    names = REALIZED_NAMES[:5]
    rows, rejected = _feasible_timing_rows(n_samples, seed, limits, onset, duration)
    origin = dict(
        kind="timing_sobol",
        n_samples=int(n_samples),
        seed=int(seed),
        onset=float(onset),
        duration=float(duration),
        bounds={name: list(limits[name]) for name in names},
        scales={name: "log" for name in names if name in LOG_SCALED_TIMING},
        rejected=rejected,
    )
    return HrfLibrary.from_parameters(rows, origin=origin)


def legacy_fingerprint(library, curves):
    """The pre-parameter-based fingerprint: exact parameters plus curve bytes.

    Outputs written before fingerprints became parameter-based store this hash.
    Recomputing it from the *saved* curves lets loaders accept those outputs on
    any platform; new code never writes it.
    """
    identity = [(c.id, c.kind, c.parameters) for c in library.candidates]
    payload = np.ascontiguousarray(curves, dtype=float).tobytes()
    return sha256(json.dumps(identity).encode() + payload).hexdigest()


def glmsingle_hrf_library():
    """Canonical SPM plus the 20 GLMsingle empirical HRFs."""
    return HrfLibrary.from_parameters(
        [],
        origin={"kind": "glmsingle", "n_candidates": GLMSINGLE_HRF_COUNT},
        include_glmsingle=True,
    )


def default_hrf_library(n_samples=512, *, seed=0):
    """The library HRF selection uses when none is given: canonical SPM,
    ``n_samples`` timing-space candidates, then the 20 GLMsingle HRFs.

    Built once per ``(n_samples, seed)`` and cached; libraries are immutable.
    """
    if not is_integer(n_samples) or not is_integer(seed):
        raise ValueError("n_samples and seed must be integers")
    return _default_hrf_library(int(n_samples), int(seed))


@lru_cache(maxsize=4)
def _default_hrf_library(n_samples, seed):
    timing = timing_hrf_library(n_samples, seed=seed)
    rows = [c.parameters for c in timing.candidates[1:]]
    origin = {
        "kind": "default",
        "timing": dict(timing.origin),
        "glmsingle": GLMSINGLE_HRF_COUNT,
    }
    return HrfLibrary.from_parameters(rows, origin, include_glmsingle=True)
