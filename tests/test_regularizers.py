"""One regularizer strategy describes each penalty family to every caller."""

from dataclasses import fields

import numpy as np

from boldtailor._fractional_ridge import PreparedFractionBetas, prepare_fraction_betas


def test_prepared_fraction_betas_drop_signal_arrays():
    """A prepared path keeps the factorization, not copies of the run's signals."""
    rng = np.random.default_rng(5)
    x, nuisance = rng.normal(size=(40, 6)), np.ones((40, 1))
    signals = rng.normal(size=(40, 9))
    prepared = prepare_fraction_betas(x, nuisance, signals)
    assert isinstance(prepared, PreparedFractionBetas)
    held = [getattr(prepared, f.name) for f in fields(prepared)]
    assert not any(getattr(value, "shape", None) == signals.shape for value in held)
    assert prepared.betas_at(0.5).shape == (6, 9)
