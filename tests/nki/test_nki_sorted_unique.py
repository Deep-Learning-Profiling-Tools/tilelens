import numpy as np
import pytest

from triton_viz.tools.nki_trace_dump import _byte_ranges, _sorted_unique

pytestmark = pytest.mark.nki

_RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "offsets",
    [
        np.asarray([], dtype=np.int64),
        np.asarray([12]),
        np.arange(4096) * 4,
        (np.arange(128)[:, None] * 16384 + np.arange(64)[None, :] * 4),
        (np.arange(128)[:, None] * 4 + np.arange(64)[None, :] * 512),
        np.arange(4096)[::-1] * 4,
        np.repeat(np.arange(256) * 4, 16),
        _RNG.integers(0, 1 << 16, 8192),
        _RNG.integers(0, 1 << 16, 8192).astype(np.int32),
    ],
)
def test_sorted_unique_is_np_unique(offsets):
    expected = np.unique(offsets.astype(np.int64))
    actual = _sorted_unique(offsets)
    assert actual.dtype == np.int64
    assert np.array_equal(actual, expected)


def test_sorted_unique_does_not_alias_the_input():
    offsets = np.arange(16, dtype=np.int64)
    _sorted_unique(offsets)[0] = 99
    assert offsets[0] == 0


def test_byte_ranges_coalesce_unsorted_offsets():
    offsets = np.asarray([8, 0, 4, 32, 36, 4])
    assert _byte_ranges(offsets, 24, item_bytes=4) == [[0, 12], [32, 40]]
