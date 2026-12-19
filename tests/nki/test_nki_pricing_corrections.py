"""Opt-in pricing corrections from the Trn2 audit of BM-S13-trn2 v1: off by default, exact when on."""
import json

import pytest

from triton_viz.tools import nki_cost_model as m

ROWS = {('vector', 'float32', 1): (100.0, 0.5), ('vector', 'float32', 2): (150.0, 1.0),
        ('vector', 'bfloat16', 1): (80.0, 0.25), ('vector', 'bfloat16', 2): (90.0, 0.5),
        ('scalar', 'float32', 1): (400.0, 0.8)}


def model(**kw):
    return m.CostModel(compute_calibration=m.ComputeCalibration(dict(ROWS)), **kw)


def tensor_scalar(operand_shape=(128, 1), operand_runs=((0, 512),), dtype='float32'):
    """tensor_scalar of a [128, 1024] tile with a tile operand (a [P,1] per-partition scalar by default)."""
    return {'op': 'compute', 'engine': 'vector', 'api_op': 'subtract', 'output_shape': [128, 1024], 'input_shape': [128, 1024],
            'output_dtype': dtype, 'input_dtypes': [dtype, dtype], 'input_ptrs': [1, 2],
            'input_allocations': [{'storage': 1, 'shape': [128, 1024], 'dtype': dtype},
                                  {'storage': 2, 'shape': list(operand_shape), 'dtype': dtype}],
            'input_range_lists': [{'storage': 1, 'runs': [[0, 128 * 1024 * 4]]},
                                  {'storage': 2, 'runs': [list(r) for r in operand_runs]}]}


def activation_with_tile_bias():
    event = tensor_scalar()
    event.update(engine='scalar', api_op='copy')
    return event


def reduce(dtype='float32', **extra):
    return {'op': 'reduce_sum', 'engine': 'vector_or_scalar', 'api_op': 'max', 'input_shape': [128, 1024], 'output_shape': [128, 1],
            'output_dtype': 'float32', 'input_dtypes': [dtype], 'input_ptrs': [1],
            'input_allocations': [{'storage': 1, 'shape': [128, 1024], 'dtype': dtype}],
            'input_range_lists': [{'storage': 1, 'runs': [[0, 128 * 1024 * 4]]}], **extra}


def copy(src='float32', dst='float32', mem=('sbuf', 'sbuf'), free=1024):
    """As the tracer records it: bytes and free bytes per partition are those written (destination dtype)."""
    item = {'float32': 4, 'uint32': 4, 'bfloat16': 2}
    return {'op': 'transfer', 'engine': 'vector', 'mem_src': mem[0], 'mem_dst': mem[1], 'bytes': 128 * free * item[dst],
            'partition_count': 128, 'free_bytes_per_partition': free * item[dst],
            'input_allocations': [{'storage': 1, 'shape': [128, 4096], 'dtype': src, 'memory': mem[0]}],
            'output_allocations': [{'storage': 2, 'shape': [128, 4096], 'dtype': dst, 'memory': mem[1]}]}


def law(path, device='trn2', reduce_ns=1215.0, dtypes=('float32', 'bfloat16')):
    points = [{'dtype': d, 'free': n, 'reduce_op': 'maximum', 'reduce_ns': reduce_ns * n / 1024, 'tensor_tensor_ns': 1217.5 * n / 1024}
              for d in dtypes for n in (256, 1024, 4096)]
    path.write_text(json.dumps({'device': device, 'law': 'vector_reduce_two_input_rate', 'evidence': {'points': points}}))
    return path


def test_defaults_price_as_before():
    plain = model()
    for event in (tensor_scalar(), activation_with_tile_bias(), reduce()):
        assert plain.compute_price_key(event)[1] == m._input_stream_count(event)
    assert plain.compute_price_key(tensor_scalar())[1] == 2   # the audited error: a [P,1] operand counted as a stream


@pytest.mark.parametrize('event, streams', [
    (tensor_scalar(), 1),                                                   # [P,1] operand
    (activation_with_tile_bias(), 1),                                       # [P,1] bias of a copy activation
    (tensor_scalar(operand_shape=(128, 1024), operand_runs=((0, 128 * 4),)), 1),   # [P,1] view of a wider tile
    (tensor_scalar(operand_shape=(128, 1024), operand_runs=((0, 128 * 1024 * 4),)), 2),  # a full second tile is a stream
])
def test_per_partition_operands_are_not_streams(event, streams):
    assert model(per_partition_operands_not_streams=True).compute_price_key(event)[1] == streams


def test_per_partition_rule_keeps_calibrated_lowerings_and_explicit_counts():
    corrected = model(per_partition_operands_not_streams=True)
    assert corrected.compute_price_key({**tensor_scalar(), 'lowering_expansion': 2.0})[1] == 2
    assert corrected.compute_price_key({**tensor_scalar(), 'input_stream_count': 2})[1] == 2


def test_per_partition_rule_prices_one_input_row():
    event = tensor_scalar()
    assert model(per_partition_operands_not_streams=True).cost_ns(event) == pytest.approx(100.0 + 0.5 * 1024)
    assert model().cost_ns(event) == pytest.approx(150.0 + 1.0 * 1024)


@pytest.mark.parametrize('src, dst, row', [('float32', 'float32', 'float32'), ('float32', 'uint32', 'float32'),
                                           ('float32', 'bfloat16', 'float32'), ('bfloat16', 'uint32', 'float32'),
                                           ('bfloat16', 'bfloat16', 'bfloat16')])
def test_sbuf_copy_runs_at_the_one_input_rate_of_its_wider_side(src, dst, row):
    startup, per = ROWS[('vector', row, 1)]
    assert model(sbuf_copy_compute_rate=True).cost_ns(copy(src, dst)) == pytest.approx(startup + per * 1024)


def test_sbuf_copy_rule_leaves_other_transfers():
    corrected, plain = model(sbuf_copy_compute_rate=True), model()
    for event in (copy(mem=('psum', 'sbuf')), {**copy(), 'lowering_expansion': 1.0}):
        assert corrected.cost_ns(event) == plain.cost_ns(event)
    assert model().cost_ns(copy()) != model(sbuf_copy_compute_rate=True).cost_ns(copy())


def test_vector_reduce_law(monkeypatch, tmp_path):
    monkeypatch.setenv('NKI_SIM_TARGET', 'trn2')
    lawful = model(vector_reduce_law=m.VectorReduceLaw.from_json(law(tmp_path / 'law.json')))
    for dtype in ('float32', 'bfloat16'):
        assert lawful.compute_price_key(reduce(dtype)) == ('float32', 2)
        assert lawful.cost_ns(reduce(dtype)) == pytest.approx(150.0 + 1.0 * 1024)
    assert lawful.compute_price_key(reduce(lowering_expansion=3.0))[1] == 1
    assert lawful.compute_price_key({**reduce(), 'engine': 'scalar'})[1] == 1
    assert model().compute_price_key(reduce())[1] == 1


@pytest.mark.parametrize('kw, target', [({'device': 'trn2'}, 'trn1'), ({'device': 'inf2-trn1'}, 'trn2'),
                                        ({'reduce_ns': 1300.0}, 'trn2'), ({'dtypes': ('float32',)}, 'trn2')])
def test_vector_reduce_law_is_refused(monkeypatch, tmp_path, kw, target):
    monkeypatch.setenv('NKI_SIM_TARGET', target)
    with pytest.raises(ValueError):
        m.VectorReduceLaw.from_json(law(tmp_path / 'law.json', **kw))


def binary(dtypes=('bfloat16', 'bfloat16', 'bfloat16')):
    """tensor_tensor as the tracer records it: op "binary", no dtype fields."""
    *ins, out = dtypes
    return {'op': 'binary', 'engine': 'vector', 'binary_op': 'add', 'output_shape': [128, 1024], 'input_shape': [128, 1024],
            'other_shape': [128, 1024], 'input_ptrs': [1, 2],
            'input_allocations': [{'storage': i + 1, 'shape': [128, 1024], 'dtype': d} for i, d in enumerate(ins)],
            'output_allocations': [{'storage': 9, 'shape': [128, 1024], 'dtype': out}]}


@pytest.mark.parametrize('dtypes, row', [(('bfloat16',) * 3, 'bfloat16'), (('bfloat16', 'bfloat16', 'float32'), 'float32'),
                                         (('float32',) * 3, 'float32'), (('int32',) * 3, 'float32')])
def test_binary_dtype_from_allocations(dtypes, row):
    corrected = model(binary_dtype_from_allocations=True)
    assert corrected.compute_price_key(binary(dtypes)) == (row, 2)
    assert model().compute_price_key(binary(dtypes)) == ('float32', 2)
    startup, per = ROWS[('vector', row, 2)]
    assert corrected.cost_ns(binary(dtypes)) == pytest.approx(startup + per * 1024)
    assert corrected.compute_price_key({**binary(dtypes), 'output_dtype': 'float32'})[0] == 'float32'
