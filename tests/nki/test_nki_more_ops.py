"""Selection, statistics, loop and partition reductions, predicated copies, HBM DMA, and
dropout in the NKI interpreter, checked against NKI's own CPU simulator
(``nki.simulate_kernel``) on small kernels."""

import numpy as np
import pytest

try:
    from neuronxcc import nki
    import neuronxcc.nki.isa as nisa
    import neuronxcc.nki.language as nl
except ModuleNotFoundError:
    pytest.skip(
        "NeuronX dependencies are missing. Install tilelens[nki] to run these tests.",
        allow_module_level=True,
    )

import tilelens
from tilelens.clients import Tracer

pytestmark = pytest.mark.nki  # only run at "pytest -m nki"


def selection_kernel(x, y, pred):
    # nl.where, nl.equal, nisa.select_reduce with the accumulator carried from one call to
    # the next, and nisa.tensor_copy_predicated.
    sel = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    eq = nl.ndarray(x.shape, dtype=nl.float32, buffer=nl.shared_hbm)
    picked = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    maxes = nl.ndarray((x.shape[0], 2), dtype=x.dtype, buffer=nl.shared_hbm)
    copied = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    a = nl.load(x)
    b = nl.load(y)
    p = nl.load(pred)
    nl.store(sel, value=nl.where(a > b, a, -5.0))
    nl.store(eq, value=nl.equal(a, b))
    dst = nl.ndarray(x.shape, dtype=x.dtype)
    res = nl.ndarray((x.shape[0], 2), dtype=x.dtype)
    i_p = nl.arange(x.shape[0])[:, None]
    nisa.select_reduce(
        dst=dst,
        predicate=p,
        on_true=a,
        on_false=-9.0,
        reduce_cmd=nisa.reduce_cmd.reset_reduce,
        reduce_res=res[:, 0],
        reduce_op=np.max,
    )
    nisa.select_reduce(
        dst=dst,
        predicate=p,
        on_true=b,
        on_false=-9.0,
        reverse_pred=True,
        reduce_cmd=nisa.reduce_cmd.reduce,
        reduce_res=res[i_p, 1],  # an indexed slice: a copy in numpy, written through
        reduce_op=np.max,
    )
    nl.store(picked, value=dst)
    nl.store(maxes, value=res)
    c = nl.full(x.shape, 7.0, dtype=x.dtype)
    nisa.tensor_copy_predicated(src=a, dst=c, predicate=p)
    nl.store(copied, value=c)
    return sel, eq, picked, maxes, copied


def stats_kernel(x):
    # nisa.bn_stats over two chunks (the second masked), nisa.bn_aggr, and
    # nisa.tensor_partition_reduce.
    stats = nl.ndarray((x.shape[0], 12), dtype=nl.float32, buffer=nl.shared_hbm)
    mean_var = nl.ndarray((x.shape[0], 2), dtype=nl.float32, buffer=nl.shared_hbm)
    col_sum = nl.ndarray((1, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    col_max = nl.ndarray((1, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    a = nl.load(x)
    s = nl.ndarray((x.shape[0], 12), dtype=nl.float32)
    i_p = nl.arange(x.shape[0])[:, None]
    i_s = nl.arange(6)[None, :]
    i_f = nl.arange(64)[None, :]
    s[i_p, i_s] = nisa.bn_stats(a[i_p, i_f], dtype=nl.float32)
    s[i_p, 6 + i_s] = nisa.bn_stats(a[i_p, 64 + i_f], mask=(i_f < 37), dtype=nl.float32)
    nl.store(stats, value=s)
    nl.store(mean_var, value=nisa.bn_aggr(s))
    nl.store(col_sum, value=nisa.tensor_partition_reduce(np.add, a))
    nl.store(col_max, value=nisa.tensor_partition_reduce(np.max, a))
    return stats, mean_var, col_sum, col_max


def loop_reduce_kernel(x):
    # nl.loop_reduce into a subscripted destination: dst = op(dst, x), also into one slice
    # of a larger tile per outer iteration.
    total = nl.ndarray((128, x.shape[2]), dtype=nl.float32, buffer=nl.shared_hbm)
    per_j = nl.ndarray((2, 128, x.shape[2]), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.full((128, x.shape[2]), 1.0, dtype=nl.float32, buffer=nl.sbuf)
    for i in nl.affine_range(x.shape[0]):
        acc[:, :] = nl.loop_reduce(nl.load(x[i]), op=np.add, loop_indices=[i])
    nl.store(total, value=acc)
    for j in nl.affine_range(2):
        tile = nl.zeros((128, 2 * x.shape[2]), dtype=nl.float32, buffer=nl.sbuf)
        for i in nl.affine_range(x.shape[0]):
            tile[:, j * x.shape[2] : (j + 1) * x.shape[2]] = nl.loop_reduce(
                nl.load(x[i]), op=np.add, loop_indices=[i], dtype=nl.float32
            )
        nl.store(per_j[j], value=tile[:, j * x.shape[2] : (j + 1) * x.shape[2]])
    return total, per_j


def hbm_dma_kernel(x):
    # nisa._tiled_offloaded_memcpy and nisa._tiled_offloaded_fma between HBM slices.
    copy = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    fma = nl.ndarray((x.shape[0], x.shape[1] // 2), dtype=x.dtype, buffer=nl.shared_hbm)
    h = x.shape[1] // 2
    nisa._tiled_offloaded_memcpy(dst=copy[:, 0:h], src=x[:, 0:h])
    nisa._tiled_offloaded_memcpy(dst=copy[:, h : 2 * h], src=x[:, h : 2 * h])
    nisa._tiled_offloaded_fma(x[:, 0:h], x[:, h : 2 * h], dst=fma, scales=[1.0, 2.0])
    return copy, fma


rng = np.random.default_rng(0)
_x = rng.standard_normal((128, 64)).astype(np.float32)
_y = np.where(rng.random((128, 64)) < 0.5, _x, rng.standard_normal((128, 64))).astype(
    np.float32
)


@pytest.mark.parametrize(
    "kernel, args",
    [
        (selection_kernel, (_x, _y, (rng.random((128, 64)) < 0.5).astype(np.uint8))),
        (stats_kernel, (rng.standard_normal((128, 128)).astype(np.float32),)),
        (loop_reduce_kernel, (rng.standard_normal((4, 128, 64)).astype(np.float32),)),
        (hbm_dma_kernel, (rng.standard_normal((128, 64)).astype(np.float32),)),
    ],
    ids=["selection", "stats", "loop_reduce", "hbm_dma"],
)
def test_kernels_match_nki_simulator(kernel, args):
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(kernel)[(1,)](*args)
    want = nki.simulate_kernel(nki.jit(kernel)[(1,)], *args)
    got = got if isinstance(got, tuple) else (got,)
    want = want if isinstance(want, tuple) else (want,)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_allclose(
            g.astype(np.float32), w.astype(np.float32), rtol=1e-4, atol=1e-4
        )


def test_hbm_dma_is_traced_as_loads_and_stores():
    tilelens.clear()
    from tilelens.core.data import Load, Store
    from tilelens.core.trace import launches

    x = rng.standard_normal((128, 64)).astype(np.float32)
    tilelens.trace(client=Tracer(), frontend="nki")(hbm_dma_kernel)[(1,)](x)
    records = launches[-1].records
    # Two memcpys (a load and a store each) and an fma of two sources (two loads, a store).
    assert len([r for r in records if isinstance(r, Load)]) == 4
    assert len([r for r in records if isinstance(r, Store)]) == 3


def dropout_kernel(x, rate):
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nl.random_seed(seed=nl.full((1, 1), 3, dtype=nl.int32))
    nl.store(out, value=nl.dropout(nl.load(x), rate=rate))
    return out


def test_dropout_zeroes_without_rescaling():
    # NKI's random numbers differ between its simulator and the hardware; only the
    # distribution is checked.
    x = rng.random((128, 512)).astype(np.float32) + 1.0
    tilelens.clear()
    kept = tilelens.trace(client=Tracer(), frontend="nki")(dropout_kernel)[(1,)](x, 0.0)
    np.testing.assert_array_equal(kept, x)
    tilelens.clear()
    half = tilelens.trace(client=Tracer(), frontend="nki")(dropout_kernel)[(1,)](x, 0.5)
    assert 0.45 < (half == 0).mean() < 0.55
    np.testing.assert_array_equal(half[half != 0], x[half != 0])
    tilelens.clear()
    again = tilelens.trace(client=Tracer(), frontend="nki")(dropout_kernel)[(1,)](
        x, 0.5
    )
    np.testing.assert_array_equal(again, half)  # same seed, same zeros


def all_reduce_kernel(x):
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    shard_id = nl.program_id(0)
    nl.store(out, value=nl.all_reduce(nl.load(x), op=np.add, program_axes=[shard_id]))
    return out


def test_all_reduce_across_programs_is_reported_unsupported():
    tilelens.clear()
    x = rng.standard_normal((128, 64)).astype(np.float32)
    with pytest.raises(NotImplementedError, match="all_reduce"):
        tilelens.trace(client=Tracer(), frontend="nki")(all_reduce_kernel)[(2,)](x)


def gather_kernel(x):
    # `a = t[idx, j]` then `nl.load(a, mask=m)`: an HBM access pattern with computed indices,
    # out of range on lanes the mask turns off.
    out = nl.ndarray((256, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    for t in nl.affine_range(2):
        i_p = nl.arange(128)[:, None]
        i_f = nl.arange(x.shape[1])[None, :]
        pos = t * 128 + i_p
        src = nisa.iota(pos, dtype=nl.int32)
        valid = pos < x.shape[0]
        rows = x[src, i_f]
        nl.store(out[pos, i_f], value=nl.load(rows, mask=valid), mask=valid)
    return out


def test_masked_gather_through_an_access_pattern():
    x = rng.standard_normal((200, 64)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(gather_kernel)[(1,)](x)
    want = nki.simulate_kernel(nki.jit(gather_kernel)[(1,)], x)
    np.testing.assert_array_equal(got[:200], want[:200])  # rows 200.. are never written


@nki.jit(mode="trace")
def _scaled_rows(t_hbm, rows, scale):
    # a helper kernel, called by name: TileLens rewrites it as it rewrites the kernel
    return nl.multiply(nl.load(t_hbm[rows, :]), scale)


@nki.jit
def kernel_with_helper(x):
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    for t in nl.affine_range(x.shape[0] // 128):
        rows = nl.ds(t * 128, 128)
        nl.store(out[rows, :], value=_scaled_rows(x, rows, 3.0))
    return out


def test_jit_kernel_and_its_helper_kernels_run_as_written():
    x = rng.standard_normal((256, 32)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(kernel_with_helper)[(1,)](x)
    want = nki.simulate_kernel(kernel_with_helper[(1,)], x)
    np.testing.assert_allclose(got, want, rtol=1e-6)


import neuronxcc.nki.compiler as ncc  # noqa: E402


def tile_idioms_kernel(x, *, scale):
    # a tensor passed by keyword; `t.reshape(shape=...)` of an HBM tensor; a [P] vector
    # indexed as `v[:, 0]`; an activation of a [P] vector with a [P, 1] bias; a predicate
    # subscript `t[mask]`; a range directive; and a bit view of a tile.
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    col = nl.ndarray((x.shape[0], 1), dtype=x.dtype, buffer=nl.shared_hbm)
    bits = nl.ndarray((x.shape[0], 1), dtype=nl.int32, buffer=nl.shared_hbm)
    flat = x.reshape(shape=(x.shape[0], x.shape[1] * x.shape[2]))
    t = nl.load(flat)
    s = nl.load(scale)  # [P, 1]
    rows = nl.ndarray((x.shape[0], 2), dtype=nl.float32)
    v = rows[:, 0]  # a [P] vector
    v[:, 0] = nisa.tensor_reduce(np.add, t, axis=[1])
    e = nisa.activation(op=nl.copy, data=v, bias=s, scale=2.0)
    i_f = nl.arange(t.shape[1])[None, :]
    keep = (
        i_f < t.shape[1]
    )  # every lane on: the predicate only must not change the tile
    for k in nl.sequential_range(2, directives=ncc.multi_buffer(2)):
        nl.store(out.reshape(shape=flat.shape), value=nl.multiply(t[keep], 2.0))
    nl.store(col, value=e)
    nl.store(bits, value=nl.copy(s).view(nl.int32))
    return out, col, bits


def test_tile_idioms_match_nki_simulator():
    x = rng.standard_normal((128, 4, 8)).astype(np.float32)
    scale = rng.standard_normal((128, 1)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(tile_idioms_kernel)[(1,)](
        x, scale=scale
    )
    want = nki.simulate_kernel(nki.jit(tile_idioms_kernel)[(1,)], x, scale=scale)
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-5)


def abs_kernel(x):
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    amax = nl.ndarray((x.shape[0], 1), dtype=x.dtype, buffer=nl.shared_hbm)
    acc = nl.ndarray((x.shape[0], 1), dtype=x.dtype)
    t = nisa.tensor_scalar_reduce(
        data=nl.load(x), op0=nl.abs, operand0=0.0, reduce_op=nl.max, reduce_res=acc
    )
    nl.store(out, value=t)
    nl.store(amax, value=acc)
    return out, amax


def test_trn2_target_abs_operator_and_nc_version(monkeypatch):
    from tilelens.core.simulation.nki import nki_builder

    assert nki_builder.get_nc_version() == nisa.nc_version.gen2
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    assert nki_builder.get_nc_version() == nisa.nc_version.gen3
    x = rng.standard_normal((128, 64)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(abs_kernel)[(1,)](x)
    want = nki.simulate_kernel(nki.jit(abs_kernel)[(1,)], x)
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w)


def rows_kernel(x):
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    rows = nl.ds(nl.program_id(0) * 128, 128)
    nl.store(out[rows, :], value=nl.load(x[rows, :]))
    return out


def test_a_program_a_client_skips_does_not_stop_the_grid():
    # The profiler samples programs: a skipped program must not end the grid.
    class SkipFirstProgram(Tracer):
        def grid_idx_callback(self, grid_idx):
            super().grid_idx_callback(grid_idx)
            self.current = grid_idx

        def pre_run_callback(self, fn):
            return self.current != (0, 0, 0)

    x = rng.standard_normal((384, 16)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=SkipFirstProgram(), frontend="nki")(rows_kernel)[(3,)](
        x
    )
    np.testing.assert_array_equal(got[128:], x[128:])


def double_row_kernel(lhsT, rhs):
    # nc_matmul with perf_mode="double_row_gen3" (Trn2): [K, 2, M] x [K, 2, N] -> [M, N]
    out = nl.ndarray(
        (lhsT.shape[2], rhs.shape[2]), dtype=nl.float32, buffer=nl.shared_hbm
    )
    res = nl.zeros((lhsT.shape[2], rhs.shape[2]), dtype=nl.float32, buffer=nl.psum)
    res[...] += nisa.nc_matmul(nl.load(lhsT), nl.load(rhs), perf_mode="double_row_gen3")
    nl.store(out, value=res)
    return out


def test_double_row_matmul_matches_nki_simulator(monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    lhsT = rng.random((128, 2, 128)).astype(nl.float8_e4m3)
    rhs = rng.random((128, 2, 512)).astype(nl.float8_e4m3)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(double_row_kernel)[(1,)](
        lhsT, rhs
    )
    want = nki.simulate_kernel(nki.jit(double_row_kernel)[(1,)], lhsT, rhs)
    np.testing.assert_allclose(got, want, rtol=1e-5)


def double_buffered_kernel(x):
    # Four logical tiles on two physical tiles (ncc.sbuf.mod_alloc), and a tile declared in
    # the loop at a fixed address: as NKI's simulator and the device compute it.
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    bufs = nl.ndarray(
        (4, nl.par_dim(128), x.shape[1]),
        dtype=x.dtype,
        buffer=ncc.sbuf.mod_alloc(base_addr=0, num_free_tiles=(2,)),
    )
    for i in nl.affine_range(4):
        rows = nl.ds(i * 128, 128)
        bufs[i] = nl.load(x[rows, :])
        res = nl.ndarray(
            (nl.par_dim(128), x.shape[1]),
            dtype=x.dtype,
            buffer=ncc.sbuf.mod_alloc(base_addr=2 * x.shape[1] * 4),
        )
        res[...] = nl.exp(bufs[i])
        nl.store(out[rows, :], value=res)
    return out


def test_address_placed_tiles_match_nki_simulator():
    x = rng.standard_normal((512, 64)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(double_buffered_kernel)[(1,)](
        x
    )
    want = nki.simulate_kernel(nki.jit(double_buffered_kernel)[(1,)], x)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def shared_address_kernel(x):
    out = nl.ndarray((2, 128, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    t = nl.ndarray(
        (2, nl.par_dim(128), x.shape[1]),
        dtype=x.dtype,
        buffer=ncc.sbuf.mod_alloc(base_addr=0, num_free_tiles=(1,)),
    )
    u = nl.ndarray(
        (nl.par_dim(128), x.shape[1]),
        dtype=x.dtype,
        buffer=ncc.sbuf.mod_alloc(base_addr=0),
    )
    t[0] = nl.load(x)
    nl.store(out[0], value=nl.multiply(t[1], 2.0))  # logical tile 1 is tile 0's memory
    nl.store(out[1], value=nl.multiply(u, 3.0))  # so is another tensor at address 0
    return out


def test_tiles_at_one_address_share_their_values():
    # The device semantics of direct allocation (NKI's simulator gives each tensor its own
    # storage, so it is not the reference here).
    from tilelens.core.simulation.nki import AddressedTiles

    x = rng.standard_normal((128, 64)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(shared_address_kernel)[(1,)](
        x
    )
    np.testing.assert_allclose(got[0], 2 * x, rtol=1e-6)
    np.testing.assert_allclose(got[1], 3 * x, rtol=1e-6)
    from tilelens.core.simulation.nki import nki_builder

    t = nki_builder.ndarray(
        (4, nl.par_dim(128), 8),
        np.float32,
        buffer=ncc.sbuf.mod_alloc(base_addr=0, num_free_tiles=(2,)),
    )
    assert (
        isinstance(t, AddressedTiles)
        and t.shape == (4, 128, 8)
        and t.data.shape == (2, 128, 8)
    )


def psum_reuse_kernel(a, b):
    out = nl.ndarray((2, 128, b.shape[1]), dtype=nl.float32, buffer=nl.shared_hbm)
    x = nl.load(a)
    y = nl.load(b)
    for i in nl.affine_range(2):
        p = nl.ndarray(
            (128, b.shape[1]), dtype=nl.float32, buffer=ncc.psum.mod_alloc(base_bank=3)
        )
        p[...] += nisa.nc_matmul(x, y)  # starts from zero, though the bank was used
        nl.store(out[i], value=nl.copy(p))
    return out


def test_psum_tensors_start_from_zero():
    a = rng.standard_normal((128, 128)).astype(np.float32)
    b = rng.standard_normal((128, 512)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(psum_reuse_kernel)[(1,)](a, b)
    want = nki.simulate_kernel(nki.jit(psum_reuse_kernel)[(1,)], a, b)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


from neuronxcc.nki.isa.constants import oob_mode  # noqa: E402
from neuronxcc.nki.typing import scalar  # noqa: E402 - kernels import it by name


@nki.jit(mode="trace")
def _scale_rows(t, factor):
    return nl.multiply(t, factor)


def _plain_helper(x_hbm, rows):
    # not an NKI kernel: calls one through this module's globals, and stores positionally
    return _scale_rows(nl.load(x_hbm[rows, :]), 2.0)


def skip_and_helper_kernel(x, blocks, idx):
    # loads with oob_mode.skip at a loaded index, one past the tensor (the tile keeps its
    # values there); a helper that is not an NKI kernel, calling one through this module's
    # globals, whose result is stored positionally
    out = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    picked = nl.ndarray(
        (2, 128, blocks.shape[2]), dtype=blocks.dtype, buffer=nl.shared_hbm
    )
    nl.store(out, _plain_helper(x, nl.ds(128, 128)))
    i = nl.load(idx)
    tile = nl.full((128, blocks.shape[2]), -1.0, dtype=blocks.dtype)
    tile[...] = nl.load(blocks[i[0, 0]], mode=oob_mode.skip)  # in bounds: copied
    nl.store(picked[0], value=tile)
    tile[...] = nl.load(blocks[i[0, 1]], mode=oob_mode.skip)  # past the end: kept
    nl.store(picked[1], value=tile)
    return out, picked


def test_skip_mode_and_plain_helpers_match_nki_simulator():
    x = rng.standard_normal((256, 32)).astype(np.float32)
    blocks = rng.standard_normal((4, 128, 16)).astype(np.float32)
    idx = np.array([[2, 9]], dtype=np.int32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(skip_and_helper_kernel)[(1,)](
        x, blocks, idx
    )
    want = nki.simulate_kernel(nki.jit(skip_and_helper_kernel)[(1,)], x, blocks, idx)
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(got[1][0], blocks[2])
    np.testing.assert_array_equal(got[1][1], blocks[2])


def dynamic_loop_kernel(x, steps):
    # range(scalar(t)): a trip count loaded from HBM (a dynamic loop; NKI's CPU simulator
    # does not run these, so the expected values are written out)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    acc = nl.zeros(x.shape, dtype=nl.float32, buffer=nl.sbuf)
    for _ in range(scalar(nl.load(steps))):
        acc[...] = nl.add(acc, nl.load(x))
    nl.store(out, value=acc)
    return out


def test_dynamic_trip_count():
    x = rng.standard_normal((128, 32)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(dynamic_loop_kernel)[(1,)](
        x, np.array([[3]], dtype=np.int32)
    )
    np.testing.assert_allclose(got, 3 * x, rtol=1e-6)


def left_aligned_kernel(x, pred):
    # a [P, 1] bias of a [P, A, B] activation, and a [P, A] predicate of a [P, A, B] copy
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    t = nl.load(x)
    bias = nl.full((x.shape[0], 1), 0.5, dtype=nl.float32)
    a = nisa.activation(op=nl.copy, data=t, bias=bias, scale=1.0)
    dst = nl.full(x.shape, -1.0, dtype=x.dtype)
    nisa.tensor_copy_predicated(src=a, dst=dst, predicate=nl.load(pred))
    nl.store(out, value=dst)
    return out


def test_lower_rank_operands_align_from_the_partition_dimension():
    x = rng.standard_normal((128, 4, 8)).astype(np.float32)
    pred = (rng.random((128, 4)) < 0.5).astype(np.uint8)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(left_aligned_kernel)[(1,)](
        x, pred
    )
    want = np.where(pred[:, :, None].astype(bool), x + 0.5, -1.0)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_scalar_index_tiles_keep_slices_as_views():
    # A 0-d index (a loaded value, or a loop index the sanitizer tracks) must slice like an
    # int: a write through the slice reaches the tile.
    from tilelens.core.masked_load_store import tile_shape
    from tilelens.core.simulation.nki import NDArray

    t = NDArray(value=np.zeros((4, 3), dtype=np.float32))
    row = t[NDArray(value=np.array(2))]
    row[...] = 5.0
    assert np.all(t.data[2] == 5.0) and np.all(t.data[[0, 1, 3]] == 0.0)
    assert tile_shape(np.zeros((4, 3)), (7, slice(None))) == (
        3,
    )  # out-of-bounds int key


def dma_skip_kernel(x, idx):
    # nisa.dma_copy with oob_mode.skip from rows loaded at run time, two of them past the
    # tensor: those lanes are not moved, so the tile keeps its values there
    out = nl.ndarray((idx.shape[0], x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    t = nl.full((idx.shape[0], x.shape[1]), -1.0, dtype=x.dtype)
    i = nl.load(idx)
    j = nl.arange(x.shape[1])[None, :]
    nisa.dma_copy(dst=t, src=x[i, j], oob_mode=oob_mode.skip)
    nl.store(out, value=t)
    return out


def test_a_skipping_dma_copy_does_not_write_the_lanes_it_skips():
    from tilelens.core.simulation.nki import NDArray, nki_builder

    x = rng.standard_normal((2, 4)).astype(np.float32)
    idx = np.arange(4, dtype=np.int32).reshape(4, 1)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(dma_skip_kernel)[(1,)](x, idx)
    want = nki.simulate_kernel(nki.jit(dma_skip_kernel)[(1,)], x, idx)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got[2:], -1.0)
    # also through a read-modify-write (called directly: NKI's tracer rejects dst_rmw_op
    # with an indirect source)
    dst = NDArray(value=np.full((4, 4), -1.0, dtype=np.float32))
    nki_builder.dma_copy(
        dst=dst,
        src=NDArray(value=x, buffer=nl.hbm),
        src_keys=(np.arange(4)[:, None], np.arange(4)[None, :]),
        dst_rmw_op=np.add,
        oob_mode=oob_mode.skip,
    )
    np.testing.assert_array_equal(dst.data[:2], x - 1.0)
    np.testing.assert_array_equal(dst.data[2:], -1.0)


def psum_zeros_kernel(a, b):
    out = nl.ndarray((128, b.shape[1]), dtype=nl.float32, buffer=nl.shared_hbm)
    p = nl.zeros(
        (128, b.shape[1]), dtype=nl.float32, buffer=ncc.psum.mod_alloc(base_bank=0)
    )
    p[...] += nisa.nc_matmul(nl.load(a), nl.load(b))
    nl.store(out, value=nl.copy(p))
    return out


def test_tensors_placed_by_address_take_no_init_value():
    # NKI rejects nl.zeros / nl.full of a tensor placed by address (SBUF or PSUM); so does
    # the interpreter, rather than placing a PSUM tensor in the modeled SBUF
    from tilelens.core.simulation.nki import nki_builder

    a = rng.standard_normal((128, 128)).astype(np.float32)
    b = rng.standard_normal((128, 512)).astype(np.float32)
    message = "init value is not supported in allocated kernels"
    with pytest.raises(Exception, match=message):
        nki.simulate_kernel(nki.jit(psum_zeros_kernel)[(1,)], a, b)
    tilelens.clear()
    with pytest.raises(ValueError, match=message):
        tilelens.trace(client=Tracer(), frontend="nki")(psum_zeros_kernel)[(1,)](a, b)
    with pytest.raises(ValueError, match=message):
        nki_builder.full(
            (128, 8), 1.0, np.float32, buffer=ncc.sbuf.mod_alloc(base_addr=0)
        )


def test_direct_allocations_stay_inside_the_modeled_sbuf():
    import mmap
    import os

    from tilelens.core.simulation.nki import _SBUF_BYTES, nki_builder

    nki_builder.memory = {}
    last = nki_builder.ndarray(
        (128, 8), np.float32, buffer=ncc.sbuf.mod_alloc(base_addr=_SBUF_BYTES - 32)
    )
    assert last.data.shape == (128, 8)
    with pytest.raises(ValueError, match="outside the SBUF"):  # would reach partition 1
        nki_builder.ndarray(
            (128, 8), np.float32, buffer=ncc.sbuf.mod_alloc(base_addr=_SBUF_BYTES - 16)
        )
    if hasattr(
        os, "memfd_create"
    ):  # pages charged only when touched, not 2 GiB up front
        owner = nki_builder.memory["sbuf"]
        while isinstance(owner, np.ndarray):
            owner = owner.base
        assert isinstance(
            getattr(owner, "obj", owner), mmap.mmap
        )  # (a memoryview of it)


def select_reduce_kernel(x, on_false, pred):
    # nisa.select_reduce on a [P, A, B] tile with a [P, 1, 1] on_false
    sel = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    maxes = nl.ndarray((x.shape[0], 1), dtype=nl.float32, buffer=nl.shared_hbm)
    dst = nl.ndarray(x.shape, dtype=x.dtype)
    res = nl.ndarray((x.shape[0], 1), dtype=nl.float32)
    nisa.select_reduce(
        dst=dst,
        predicate=nl.load(pred),
        on_true=nl.load(x),
        on_false=nl.load(on_false),
        reduce_cmd=nisa.reduce_cmd.reset_reduce,
        reduce_res=res,
        reduce_op=np.max,
    )
    nl.store(sel, value=dst)
    nl.store(maxes, value=res)
    return sel, maxes


def test_select_reduce_takes_its_operands_as_nki_does():
    from tilelens.core.simulation.nki import NDArray, nki_builder

    x = rng.standard_normal((128, 4, 8)).astype(np.float32)
    on_false = rng.standard_normal((128, 1, 1)).astype(np.float32)
    pred = (rng.random((128, 4, 8)) < 0.5).astype(np.uint8)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(select_reduce_kernel)[(1,)](
        x, on_false, pred
    )
    want = nki.simulate_kernel(nki.jit(select_reduce_kernel)[(1,)], x, on_false, pred)
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-6)
    # NKI rejects other reductions, and an on_false of more than one value per partition
    t, p = NDArray(value=x), NDArray(value=pred)
    dst = NDArray(value=np.zeros_like(x))
    with pytest.raises(ValueError, match="reduce_op=add"):
        nki_builder.select_reduce(
            dst=dst,
            predicate=p,
            on_true=t,
            on_false=0.0,
            reduce_cmd=nisa.reduce_cmd.reset_reduce,
            reduce_op=np.add,
        )
    with pytest.raises(ValueError, match="on_false's free dimension"):
        nki_builder.select_reduce(dst=dst, predicate=p, on_true=t, on_false=t)


def test_a_partition_vector_has_only_column_0():
    # NKI treats a [P] tile as [P, 1]: other columns are out of bounds, not column 0
    from tilelens.core.simulation.nki import NDArray

    v = NDArray(value=np.arange(4, dtype=np.float32))
    for key in (0, slice(None), slice(0, 1)):
        np.testing.assert_array_equal(v[:, key].data, np.arange(4))
    for key in (3, slice(1, 4)):
        with pytest.raises(IndexError, match="out of bounds"):
            v[:, key]
        with pytest.raises(IndexError, match="out of bounds"):
            v[:, key] = 1.0


def test_a_kernel_compiles_once_when_also_called_by_name():
    # A module-level kernel is both the launched function and the global its callers (and
    # recursive calls) use: one rewrite, so clients see one version of it.
    from tilelens.utils.traceback_utils import CODE_KEYS

    x = rng.standard_normal((256, 32)).astype(np.float32)
    before = set(CODE_KEYS)
    tilelens.clear()
    tilelens.trace(client=Tracer(), frontend="nki")(kernel_with_helper)[(1,)](x)
    rewrites = [key for key in CODE_KEYS - before if key[0] != __file__]
    assert sorted(name for _, name in rewrites) == [
        "_scaled_rows",
        "kernel_with_helper",
    ]


def test_a_kernel_that_cannot_be_rewritten_fails_only_a_launch_that_calls_it(
    tmp_path, monkeypatch
):
    # A user module's NKI kernel whose source is gone (generated code, its source dropped
    # from linecache after nki.jit read it): launching another kernel must not rewrite it.
    import linecache
    import sys
    import types

    source = (
        "def generated_kernel(x):\n"
        "    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)\n"
        "    nl.store(out, value=nl.load(x))\n"
        "    return out\n"
    )
    filename = str(tmp_path / "generated_kernels.py")  # (never written to disk)
    module = types.ModuleType("generated_kernels")
    module.__file__ = filename
    module.nl = nl
    monkeypatch.setitem(sys.modules, "generated_kernels", module)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, "exec"), module.__dict__)
    module.generated = nki.jit(module.generated_kernel)
    del linecache.cache[filename]

    x = rng.standard_normal((128, 16)).astype(np.float32)
    tilelens.clear()
    got = tilelens.trace(client=Tracer(), frontend="nki")(rows_kernel)[(1,)](x)
    np.testing.assert_array_equal(got, x)
    with pytest.raises(OSError) as raised:
        tilelens.trace(client=Tracer(), frontend="nki")(module.generated)[(1,)](x)
    assert any(
        "could not rewrite the NKI kernel generated_kernels.generated_kernel" in note
        for note in getattr(raised.value, "__notes__", [])
    )


def test_module_scans_follow_a_module_replaced_at_the_same_count(monkeypatch):
    import sys
    import types

    from tilelens.core.simulation.nki import _modules_with

    def marked(module, globals_):
        return globals_.get("_scan_marker", False)

    monkeypatch.setitem(sys.modules, "scan_probe_a", types.ModuleType("scan_probe_a"))
    assert _modules_with("scan-probe", marked) == []
    monkeypatch.delitem(sys.modules, "scan_probe_a")
    module = types.ModuleType("scan_probe_b")
    module._scan_marker = True
    monkeypatch.setitem(
        sys.modules, "scan_probe_b", module
    )  # as many modules as before
    found = _modules_with("scan-probe", marked)
    assert len(found) == 1 and found[0] is module.__dict__
