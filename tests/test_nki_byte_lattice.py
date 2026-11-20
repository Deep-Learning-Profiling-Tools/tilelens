import numpy as np

from triton_viz.core.simulation.nki import affine_byte_lattice, array_byte_lattice, array_byte_runs
from triton_viz.tools.nki_trace_dump import MAX_EXACT_BYTE_RANGES, _byte_lattice, _byte_ranges



def _footprint(lattice):
    starts = [lattice["origin"]]
    for count, stride in lattice["dims"]:
        starts = [s + i * stride for s in starts for i in range(count)]
    return {x for s in starts for x in range(s, s + lattice["run"])}


def _bytes(view, root):
    base = view.ctypes.data - root.ctypes.data
    marks = np.zeros(root.shape, dtype=bool)
    # mark through a writable alias of the same footprint
    alias = np.lib.stride_tricks.as_strided(marks.reshape(-1)[base // root.dtype.itemsize:], shape=view.shape,
                                            strides=tuple(s // root.dtype.itemsize for s in view.strides))
    alias[...] = True
    item = root.dtype.itemsize
    return {int(i) * item + k for i in np.flatnonzero(marks.reshape(-1)) for k in range(item)}


def test_interleaved_columns_become_one_comb():
    root = np.zeros((128, 2048), dtype=np.float32)
    even, odd = root[:, 0:2048:2], root[:, 1:2048:2]
    assert array_byte_runs(even, 0) is None  # more runs than the exact-run limit
    assert array_byte_lattice(even, 0) == {"origin": 0, "run": 4, "dims": [[131072, 8]]}
    assert array_byte_lattice(odd, 4) == {"origin": 4, "run": 4, "dims": [[131072, 8]]}


def test_lattice_matches_the_view_footprint():
    root = np.zeros((8, 6, 4), dtype=np.float32)
    for view in (root[:, ::2, :], root[:, :, 1::2], root[::2, ::3, ::2], root[:, ::-1, ::2][:, 1:, :], root.reshape(8, 3, 2, 4)[:, :, 1, :]):
        positive = view[tuple(slice(None, None, -1) if s < 0 else slice(None) for s in view.strides)]
        lattice = array_byte_lattice(view, view.ctypes.data - root.ctypes.data)
        assert lattice is not None
        assert _footprint(lattice) == _bytes(positive, root)


def test_transfer_offsets_give_a_lattice_only_beyond_the_range_limit_and_only_when_affine():
    cols = np.arange(0, 4096, 2, dtype=np.int64) * 4
    offsets = (np.arange(128, dtype=np.int64)[:, None] * 16384) + cols[None, :]
    nbytes = offsets.size * 4
    assert offsets.size > MAX_EXACT_BYTE_RANGES and _byte_ranges(offsets, nbytes) == []
    assert _byte_lattice(offsets, nbytes) == {"origin": 0, "run": 4, "dims": [[262144, 8]]}
    gathered = offsets.copy()
    gathered[3, 5] += 4
    assert _byte_lattice(gathered, nbytes) is None


def test_overlapping_levels_are_rejected():
    assert affine_byte_lattice(0, 4, [(4, 8), (4, 12)]) is None
