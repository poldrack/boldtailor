"""Guard library coverage, notebook reproduction and owned numerical values."""

from dataclasses import FrozenInstanceError
from math import gamma

import numpy as np
import pytest
from nilearn.glm.first_level.hemodynamic_models import spm_hrf


def library_api():
    from boldtailor.hrf_library import HrfLibrary, expanded_hrf_library

    return HrfLibrary, expanded_hrf_library


def test_every_candidate_kernel_peaks_at_one(two_candidate_library):
    """Verify every candidate kernel peaks at one."""
    for candidate in two_candidate_library.candidates:
        kernel = candidate.kernel(1.6, 50)
        assert kernel.max() == pytest.approx(1.0)
        assert not kernel.flags.writeable


def test_canonical_kernel_is_peak_scaled_nilearn_spm():
    """Verify canonical kernel is peak scaled Nilearn spm."""
    from boldtailor.hrf_library import CANONICAL_PARAMETERS, HrfCandidate

    canonical = HrfCandidate(0, "spm", CANONICAL_PARAMETERS).kernel(1.6, 50)
    reference = spm_hrf(1.6, 50)
    np.testing.assert_allclose(canonical, reference / reference.max())


def test_expanded_library_includes_legacy_anchor():
    """Verify expanded library includes legacy anchor."""
    _, expanded = library_api()
    library = expanded()
    assert len(library.candidates) == 649
    assert tuple(c.id for c in library.candidates) == tuple(range(649))
    assert library.candidates[0].kind == "spm"
    assert library.candidates[1].parameters == (3.0, 10.0, 0.5, 0.5, 2.0, 0.0, 36.0)
    assert library.candidates[-1].parameters == (6.0, 16.0, 1.5, 2.5, 8.0, 2.0, 36.0)
    reference = spm_hrf(1.6, 50)
    np.testing.assert_allclose(
        library.candidates[0].kernel(1.6, 50), reference / reference.max()
    )
    curves = library.curves
    assert curves.shape == (649, 360)
    assert np.isfinite(curves).all()
    np.testing.assert_allclose(curves.max(axis=1), 1, atol=1e-14)
    assert len(np.unique(curves, axis=0)) == 649


@pytest.mark.parametrize(
    "parameters, reference",
    [
        (
            [3, 10, 0.5, 0.5, 2, 0, 36],
            [
                0.01443576360494855,
                0.06251737272184145,
                0.014386877454852731,
                -0.017745077913319016,
                -1.9199764534157618e-05,
                -8.772840212315701e-11,
            ],
        ),
        (
            [6, 16, 1.5, 2.5, 8, 2, 36],
            [
                0,
                0,
                0.01370810664336449,
                0.00877025021299874,
                -0.0006191775737963713,
                -0.00014941184380342322,
            ],
        ),
    ],
)
def test_custom_kernel_matches_notebook_and_independent_density(parameters, reference):
    """Verify custom kernel matches notebook and independent density."""
    cls, _ = library_api()
    kernel = cls.from_parameters([parameters]).candidates[1].kernel(0.1, 1)
    # Literal reference values from the supplied notebook's spm_hrf function,
    # which sum-normalizes; the library kernel shares its shape at unit peak.
    np.testing.assert_allclose(
        (kernel / kernel.sum())[[10, 20, 50, 100, 200, 300]], reference, atol=1e-15
    )
    t = np.arange(360) * 0.1 - parameters[5]
    density = lambda a, scale: np.where(
        t > 0,
        np.maximum(t, 0) ** (a - 1)
        * np.exp(-np.maximum(t, 0) / scale)
        / (gamma(a) * scale**a),
        0,
    )
    expected = (
        density(parameters[0] / parameters[2], parameters[2])
        - density(parameters[1] / parameters[3], parameters[3]) / parameters[4]
    )
    np.testing.assert_allclose(kernel, expected / expected.max(), atol=1e-14)


def test_library_owns_parameters_tables_and_curves():
    """Verify library owns parameters tables and curves."""
    cls, _ = library_api()
    parameters = [[6, 16, 1, 1, 6, 0, 36]]
    library = cls.from_parameters(parameters)
    fingerprint = library.fingerprint
    parameters[0][0] = 9
    table = library.parameter_table
    table.loc[1, "response_delay"] = 9
    assert library.parameter_table.loc[1, "response_delay"] == 6
    assert library.fingerprint == fingerprint
    assert fingerprint == cls.from_parameters([[6, 16, 1, 1, 6, 0, 36]]).fingerprint
    assert fingerprint != cls.from_parameters(parameters).fingerprint
    with pytest.raises(ValueError):
        library.curves[1, 20] = 0
    assert type(library.curves) is np.ndarray
    assert not library.curves.flags.writeable
    with pytest.raises(ValueError):
        library.curves.flat[0] = 0
    with pytest.raises((FrozenInstanceError, AttributeError)):
        library.candidates = ()


@pytest.mark.parametrize(
    "rows",
    [
        [[6, 16, 1, 1, 6, 0]],
        [[6, 16, 0, 1, 6, 0, 36]],
        [[6, 16, 1, 1, 0, 0, 36]],
        [[6, 16, 1, 1, 6, -1, 36]],
        [[6, 16, 1, 1, 6, 36, 36]],
        [[float("nan"), 16, 1, 1, 6, 0, 36]],
        [[6, 16, 1, 1, 6, 0, 0]],
        [[6, 16, 1, 1, 6, 0, 36]] * 2,
        [[6, 6, 1, 1, 1, 0, 36]],
    ],
)
def test_invalid_or_duplicate_parameters_are_rejected(rows):
    """Verify invalid or duplicate parameters are rejected."""
    cls, _ = library_api()
    with pytest.raises(ValueError):
        cls.from_parameters(rows)


def test_parameter_order_is_stable_and_empty_grid_is_canonical():
    """Verify parameter order is stable and empty grid is canonical."""
    cls, _ = library_api()
    a, b = [6, 16, 1, 1, 6, 0, 36], [3, 10, 0.5, 0.5, 2, 0, 36]
    assert (
        cls.from_parameters([a, b]).fingerprint
        == cls.from_parameters([b, a]).fingerprint
    )
    assert len(cls.from_parameters([]).candidates) == 1


@pytest.mark.parametrize(
    "tr,oversampling", [(0, 50), (np.nan, 50), (1.6, 0), (1.6, 1.5), (1.6, True)]
)
def test_invalid_sampling_rejected(tr, oversampling):
    """Verify invalid sampling rejected."""
    cls, _ = library_api()
    with pytest.raises(ValueError):
        cls.from_parameters([]).candidates[0].kernel(tr, oversampling)


@pytest.mark.parametrize(
    "parameters", [(3, 16, 1, 1, 6, 0, 32), (6, 16, 1, 1, 6, 0, 36)]
)
def test_direct_spm_candidate_cannot_mislabel_fixed_kernel(parameters):
    """Verify direct spm candidate cannot mislabel fixed kernel."""
    from boldtailor.hrf_library import HrfCandidate

    with pytest.raises(ValueError, match="canonical|SPM|spm"):
        HrfCandidate(0, "spm", parameters)


def test_parameter_bounds_cover_custom_candidates(two_candidate_library):
    """Verify parameter bounds cover custom candidates."""
    from boldtailor.hrf_library import PARAMETER_NAMES

    bounds = two_candidate_library.parameter_bounds
    assert list(bounds.index) == list(PARAMETER_NAMES[:6])
    assert list(bounds.columns) == ["low", "high"]
    assert bounds.loc["response_delay", "low"] == 3
    assert bounds.loc["response_delay", "high"] == 6


def test_informative_parameters_need_three_levels_and_nonzero_width():
    """Verify informative parameters need three levels and nonzero width."""
    from boldtailor.hrf_library import PARAMETER_NAMES, expanded_hrf_library

    informative = expanded_hrf_library().informative_parameters
    assert informative == tuple(
        name for name in PARAMETER_NAMES[:6] if name != "undershoot_delay"
    )
    assert "duration" not in informative


def test_two_level_library_has_no_informative_parameters(two_candidate_library):
    """Verify two level library has no informative parameters."""
    assert two_candidate_library.informative_parameters == ()


def test_fingerprint_depends_on_parameters_rounded_to_six_significant_digits():
    """Ignore sub-rounding parameter noise and curve bytes; change with a real parameter change."""
    cls, _ = library_api()
    base = cls.from_parameters([[3.0, 10.0, 0.5, 0.5, 2.0, 0, 36]])
    noisy = cls.from_parameters(
        [[3.0 * (1 + 1e-9), 10.0, 0.5 * (1 - 2e-12), 0.5, 2.0, 0, 36]]
    )
    changed = cls.from_parameters([[3.001, 10.0, 0.5, 0.5, 2.0, 0, 36]])
    assert len(base.fingerprint) == 64
    assert noisy.fingerprint == base.fingerprint
    assert changed.fingerprint != base.fingerprint
    assert not np.array_equal(noisy.curves, base.curves)


def test_legacy_fingerprint_reproduces_the_curve_byte_hash():
    """Recompute the pre-change curve-byte fingerprint from supplied curves."""
    from hashlib import sha256
    import json

    from boldtailor.hrf_library import legacy_fingerprint

    cls, _ = library_api()
    library = cls.from_parameters([[3.0, 10.0, 0.5, 0.5, 2.0, 0, 36]])
    identity = [(c.id, c.kind, c.parameters) for c in library.candidates]
    expected = sha256(
        json.dumps(identity).encode() + library.curves.tobytes()
    ).hexdigest()
    assert legacy_fingerprint(library, library.curves) == expected
    assert legacy_fingerprint(library, library.curves + 1e-13) != expected
    assert legacy_fingerprint(library, library.curves) != library.fingerprint
