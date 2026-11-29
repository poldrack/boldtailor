"""The process-wide run-design cache size is configurable."""

import pytest

from boldtailor import _run_design
from boldtailor.hrf_selection import design_cache_size, set_design_cache_size
from tests.oracles import PEAK
from tests.test_hrf_selection import cv_fixture  # noqa: F401  (fixture)


@pytest.fixture
def restore_cache_size():
    original = design_cache_size()
    yield
    set_design_cache_size(original)


def test_default_cache_holds_thirty_two_designs():
    """The default size is unchanged."""
    assert _run_design.DEFAULT_DESIGN_CACHE_SIZE == 32


def test_resized_cache_is_used_by_prepare_runs(restore_cache_size, cv_fixture):
    """prepare_runs fills and reuses the resized cache."""
    data, library = cv_fixture
    set_design_cache_size(64)
    assert design_cache_size() == 64
    first = _run_design.prepare_runs(data, library, PEAK)
    again = _run_design.prepare_runs(data, library, PEAK)
    assert all(a is b for a, b in zip(first, again, strict=True))
    info = _run_design._cached_design.cache_info()
    assert (info.maxsize, info.currsize, info.hits) == (64, data.n_runs, data.n_runs)


def test_resizing_starts_an_empty_cache(restore_cache_size, cv_fixture):
    """A new size discards previously cached designs."""
    data, library = cv_fixture
    _run_design.prepare_runs(data, library, PEAK)
    set_design_cache_size(8)
    assert _run_design._cached_design.cache_info().currsize == 0


@pytest.mark.parametrize("size", [0, -1, 2.5, True, None])
def test_invalid_cache_sizes_are_rejected(size, restore_cache_size):
    """Only positive integers are accepted."""
    with pytest.raises(ValueError, match="positive integer"):
        set_design_cache_size(size)
