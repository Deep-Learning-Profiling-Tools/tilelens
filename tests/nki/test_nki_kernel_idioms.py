"""Kernels written in the style of the official NKI samples, run by TileLens and by
NKI's own CPU simulator (``nki.simulate_kernel``); both must give the same outputs."""

import math

import numpy as np
import pytest

try:
    from neuronxcc import nki
    import neuronxcc.nki.language as nl
except ModuleNotFoundError:
    pytest.skip(
        "NeuronX dependencies are missing. Install tilelens[nki] to run these tests.",
        allow_module_level=True,
    )

import tilelens
from tilelens.clients import Tracer

pytestmark = pytest.mark.nki  # only run at "pytest -m nki"


def softmax_kernel(a_tensor):
    # The output is allocated in shared HBM and returned; rows are tiled by 128 and
    # the tail is masked with a [128, 1] mask that broadcasts over the tile.
    out_tensor = nl.ndarray(a_tensor.shape, dtype=a_tensor.dtype, buffer=nl.shared_hbm)
    ix = nl.arange(128)[:, None]
    iy = nl.arange(a_tensor.shape[1])[None, :]
    num_rows = a_tensor.shape[0]
    for i in nl.affine_range(math.ceil(num_rows / 128)):
        row_mask = i * 128 + ix < num_rows
        a_tile = nl.load(a_tensor[i * 128 + ix, iy], mask=row_mask)
        max_vals = nl.max(a_tile, axis=[1], keepdims=True, mask=row_mask)
        shifted = nl.subtract(a_tile, max_vals, mask=row_mask)
        numerator = nl.exp(shifted)
        denominator = nl.sum(numerator, axis=[1])  # [128, 1], as in NKI
        nl.store(
            out_tensor[i * 128 + ix, iy], value=numerator / denominator, mask=row_mask
        )
    return out_tensor


def copy_kernel(in_tensor):
    # Whole-tensor load and store, and a load nested in a store.
    out_tensor = nl.ndarray(
        in_tensor.shape, dtype=in_tensor.dtype, buffer=nl.shared_hbm
    )
    tmp = nl.ndarray(in_tensor.shape, dtype=in_tensor.dtype, buffer=nl.shared_hbm)
    nl.store(tmp, value=nl.load(in_tensor))
    ix = nl.arange(in_tensor.shape[0])[:, None]
    iy = nl.arange(in_tensor.shape[1])[None, :]
    nl.store(out_tensor[ix, iy], value=nl.copy(nl.load(tmp[ix, iy])))
    return out_tensor


def spmd_add_kernel(a_input, b_input):
    # One [128, 256] tile per program on a 2-D grid.
    c_output = nl.ndarray(a_input.shape, dtype=a_input.dtype, buffer=nl.shared_hbm)
    ix = nl.program_id(0) * 128 + nl.arange(128)[:, None]
    iy = nl.program_id(1) * 256 + nl.arange(256)[None, :]
    nl.store(
        c_output[ix, iy],
        value=nl.add(nl.load(a_input[ix, iy]), nl.load(b_input[ix, iy])),
    )
    return c_output


def loops_and_casts_kernel(x):
    # static_range / sequential_range loops, par_dim in a shape, static_cast,
    # maximum / minimum / divide, and a reduction over two free axes.
    out = nl.ndarray((x.shape[0], 1), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.zeros((nl.par_dim(x.shape[0]), 1), dtype=nl.float32)
    for k in nl.static_range(2):
        t = nl.load(x[:, k])
        clipped = nl.minimum(nl.maximum(t, -1.0), 1.0)
        acc[...] = nl.add(acc, nl.sum(clipped, axis=[1, 2]))
    for _ in nl.sequential_range(1):
        acc[...] = nl.divide(acc, 2.0)
    nl.store(out, value=nl.static_cast(acc, nl.float32))
    return out


def positional_store_kernel(x):
    # `nl.store(dst, value)` with the value passed positionally, as in NKI's docs,
    # including a scalar memset of a whole tensor.
    out_tensor = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    fill = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nl.store(fill, 3)
    nl.store(out_tensor, nl.add(nl.load(x), nl.load(fill)))
    return out_tensor


def keyword_access_kernel(x):
    # `src=` and `dst=` passed by keyword, with arange keys.
    out_tensor = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    ix = nl.arange(x.shape[0])[:, None]
    iy = nl.arange(x.shape[1])[None, :]
    nl.store(dst=out_tensor[ix, iy], value=nl.exp(nl.load(src=x[ix, iy])))
    return out_tensor


def masked_slice_tail_kernel(a_tensor):
    # 128-row slices over fewer rows: the last tile runs past the end of the tensor,
    # and a full-tile mask (load) or a [128, 1] row mask (store) keeps it in bounds.
    out_tensor = nl.ndarray(a_tensor.shape, dtype=a_tensor.dtype, buffer=nl.shared_hbm)
    ix = nl.arange(128)[:, None]
    iy = nl.arange(a_tensor.shape[1])[None, :]
    num_rows = a_tensor.shape[0]
    for i in nl.affine_range(math.ceil(num_rows / 128)):
        tile = nl.load(
            a_tensor[i * 128 : (i + 1) * 128, :],
            mask=(i * 128 + ix < num_rows) & (iy < a_tensor.shape[1]),
        )
        nl.store(
            out_tensor[i * 128 : (i + 1) * 128, :],
            value=nl.multiply(tile, 2.0),
            mask=(i * 128 + ix < num_rows),
        )
    return out_tensor


def row_per_program_kernel(a_tensor):
    # One row per program, on a grid with more programs than rows: the last program's
    # row index is out of bounds, and its mask is all false.
    out_tensor = nl.ndarray(a_tensor.shape, dtype=a_tensor.dtype, buffer=nl.shared_hbm)
    row = nl.program_id(0)
    iy = nl.arange(a_tensor.shape[1])[None, :]
    in_bounds = row * a_tensor.shape[1] + iy < a_tensor.shape[0] * a_tensor.shape[1]
    tile = nl.load(a_tensor[row, iy], mask=in_bounds)
    nl.store(out_tensor[row, iy], value=nl.multiply(tile, 3.0), mask=in_bounds)
    return out_tensor


def reductions_kernel(x):
    # max / min / mean over one or several free axes of a [P, F, G] tile.
    out_tensor = nl.ndarray(x.shape[:2], dtype=x.dtype, buffer=nl.shared_hbm)
    tile = nl.load(x)
    row_max = nl.max(tile, axis=2)  # [P, F]
    tile_min = nl.min(tile, axis=[1, 2])  # [P, 1]
    tile_mean = nl.mean(tile, axis=[1, 2], keepdims=True)  # [P, 1, 1]
    centered = nl.subtract(row_max, tile_min)
    nl.store(out_tensor, value=nl.add(centered, nl.sum(tile_mean, axis=[2])))
    return out_tensor


def _load_rows(tensor, i):
    return nl.load(tensor[i * 4 : (i + 1) * 4, :])


def _store_tile(tensor, ix, iy, tile):
    nl.store(dst=tensor[ix, iy], value=tile)


def helper_functions_kernel(x):
    # Loads and stores in helper functions, as in AWS's attention kernels: they are not
    # rewritten like the kernel's own code, so they work on the NDArray made by `x[...]`.
    out_tensor = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    ix = nl.arange(4)[:, None]
    iy = nl.arange(x.shape[1])[None, :]
    for i in nl.affine_range(x.shape[0] // 4):
        _store_tile(out_tensor, i * 4 + ix, iy, nl.exp(_load_rows(x, i)))
    return out_tensor


def list_and_kwargs_kernel(x, y):
    # Tensors indexed from a Python list, and a store whose arguments are all in **kwargs.
    out_tensor = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    tensors = [x, y]
    total = nl.add(nl.load(tensors[0]), nl.load(src=tensors[1]))
    kwargs = dict(dst=out_tensor, value=total)
    nl.store(**kwargs)
    return out_tensor


def vector_kernel(v):
    # A 1-D tile [P] is a [P, 1] tile: [P, 1] masks apply to it, and its free axis is 1.
    out_tensor = nl.ndarray(v.shape, dtype=v.dtype, buffer=nl.shared_hbm)
    nl.store(out_tensor, 0.0)
    ix = nl.arange(v.shape[0])[:, None]
    tile = nl.load(v[0 : v.shape[0]], mask=ix < 6)
    row_max = nl.max(tile, axis=-1, mask=ix < 6)
    row_sum = nl.sum(tile, axis=[1], keepdims=True, mask=ix < 6)
    nl.store(out_tensor[0 : v.shape[0]], value=nl.add(row_max, row_sum), mask=ix < 6)
    return out_tensor


def _tilelens(kernel, grid, *args):
    return tilelens.trace(client=Tracer(), frontend="nki")(kernel)[grid](*args)


def _reference(kernel, grid, *args):
    jitted = nki.jit(kernel)
    return nki.simulate_kernel(jitted[grid] if grid != (1,) else jitted, *args)


rng = np.random.default_rng(0)


@pytest.mark.parametrize(
    "kernel, grid, args",
    [
        (softmax_kernel, (1,), (rng.standard_normal((200, 64)).astype(np.float32),)),
        (copy_kernel, (1,), (rng.standard_normal((16, 32)).astype(np.float32),)),
        (
            spmd_add_kernel,
            (2, 2),
            (
                rng.standard_normal((256, 512)).astype(np.float32),
                rng.standard_normal((256, 512)).astype(np.float32),
            ),
        ),
        (
            loops_and_casts_kernel,
            (1,),
            (rng.standard_normal((8, 2, 4, 3)).astype(np.float32),),
        ),
        (
            positional_store_kernel,
            (1,),
            (rng.standard_normal((16, 32)).astype(np.float32),),
        ),
        (
            keyword_access_kernel,
            (1,),
            (rng.standard_normal((16, 32)).astype(np.float32),),
        ),
        (
            masked_slice_tail_kernel,
            (1,),
            (rng.standard_normal((200, 4)).astype(np.float32),),
        ),
        (
            row_per_program_kernel,
            (4,),
            (rng.standard_normal((3, 8)).astype(np.float32),),
        ),
        (reductions_kernel, (1,), (rng.standard_normal((8, 4, 3)).astype(np.float32),)),
        (
            helper_functions_kernel,
            (1,),
            (rng.standard_normal((8, 4)).astype(np.float32),),
        ),
        (
            list_and_kwargs_kernel,
            (1,),
            (
                rng.standard_normal((8, 4)).astype(np.float32),
                rng.standard_normal((8, 4)).astype(np.float32),
            ),
        ),
        (vector_kernel, (1,), (rng.standard_normal((8,)).astype(np.float32),)),
    ],
    ids=[
        "softmax",
        "copy",
        "spmd_add",
        "loops_and_casts",
        "positional_store",
        "keyword_access",
        "masked_slice_tail",
        "row_per_program",
        "reductions",
        "helper_functions",
        "list_and_kwargs",
        "vector",
    ],
)
def test_kernel_idioms_match_nki_simulator(kernel, grid, args):
    tilelens.clear()
    got = _tilelens(kernel, grid, *args)
    want = _reference(kernel, grid, *args)
    assert isinstance(got, np.ndarray)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


class _StopAfterFirstProgram(Tracer):
    def post_run_callback(self, fn):
        return False


def test_outputs_are_returned_when_a_client_stops_the_grid_early():
    tilelens.clear()
    a = rng.standard_normal((256, 512)).astype(np.float32)
    b = rng.standard_normal((256, 512)).astype(np.float32)
    traced = tilelens.trace(client=_StopAfterFirstProgram(), frontend="nki")(
        spmd_add_kernel
    )
    got = traced[(2, 2)](a, b)
    assert isinstance(got, np.ndarray)
    # Only program (0, 0) ran; its tile holds the sum.
    np.testing.assert_allclose(got[:128, :256], a[:128, :256] + b[:128, :256])


def store_shapes_kernel(value_tensor, out_template):
    # Stores a tile of value_tensor's shape into a whole tensor of out_template's shape.
    out_tensor = nl.ndarray(
        out_template.shape, dtype=out_template.dtype, buffer=nl.shared_hbm
    )
    nl.store(out_tensor, value=nl.load(value_tensor))
    return out_tensor


@pytest.mark.parametrize(
    "value_shape, dst_shape, accepted",
    [
        ((8, 1), (8,), True),  # a [P, 1] reduction into a 1-D [P] slice
        ((8,), (8, 1), True),
        ((8, 1), (8, 4), True),  # broadcast along the free axis
        ((1, 4), (8, 4), True),  # broadcast across partitions
        ((8,), (8, 4), True),  # a 1-D tile is [P, 1]
        ((4, 8), (8, 4), False),  # e.g. a forgotten transpose: not reshaped
        ((2, 16), (4, 8), False),
        ((1, 8), (8,), False),
        ((8, 4, 1), (8, 4), False),
    ],
)
def test_store_broadcasts_values_like_nki(value_shape, dst_shape, accepted):
    tilelens.clear()
    value = rng.standard_normal(value_shape).astype(np.float32)
    out_template = np.zeros(dst_shape, dtype=np.float32)
    if not accepted:
        with pytest.raises(Exception):
            _reference(store_shapes_kernel, (1,), value, out_template)
        with pytest.raises(ValueError, match="does not broadcast"):
            _tilelens(store_shapes_kernel, (1,), value, out_template)
        return
    got = _tilelens(store_shapes_kernel, (1,), value, out_template)
    want = _reference(store_shapes_kernel, (1,), value, out_template)
    np.testing.assert_allclose(got, want)


def reduce_partition_axis_kernel(x):
    out_tensor = nl.ndarray((1, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    nl.store(out_tensor, value=nl.sum(nl.load(x), axis=0))
    return out_tensor


def reduce_keep_dims_kernel(x):
    out_tensor = nl.ndarray((x.shape[0], 1), dtype=x.dtype, buffer=nl.shared_hbm)
    nl.store(out_tensor, value=nl.max(nl.load(x), axis=1, keep_dims=True))
    return out_tensor


def unmasked_out_of_bounds_kernel(x):
    out_tensor = nl.ndarray((16, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    ix = nl.arange(16)[:, None]
    iy = nl.arange(x.shape[1])[None, :]
    nl.store(out_tensor[ix, iy], value=nl.load(x[ix, iy]))
    return out_tensor


@pytest.mark.parametrize(
    "kernel, error, match",
    [
        (reduce_partition_axis_kernel, ValueError, "partition axis"),
        (reduce_keep_dims_kernel, TypeError, "keep_dims"),
        (unmasked_out_of_bounds_kernel, IndexError, "out of bounds"),
    ],
    ids=["partition_axis", "keep_dims", "unmasked_out_of_bounds"],
)
def test_kernels_nki_rejects_are_rejected(kernel, error, match):
    tilelens.clear()
    x = rng.standard_normal((8, 4)).astype(np.float32)
    with pytest.raises(Exception):
        _reference(kernel, (1,), x)
    with pytest.raises(error, match=match):
        _tilelens(kernel, (1,), x)
