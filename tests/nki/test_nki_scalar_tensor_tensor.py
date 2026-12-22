import numpy as np
import pytest

pytestmark = pytest.mark.nki
sim = pytest.importorskip("triton_viz.core.simulation.nki_beta2")


def op(name):
    return sim.SubOp({"add": np.add, "subtract": np.subtract, "multiply": np.multiply}[name], False, False, name=name)


def tile(value):
    return sim.NDArray(value=np.asarray(value, dtype=np.float32), buffer="sbuf")


X = np.arange(12, dtype=np.float32).reshape(3, 4)
Y = X[::-1] + 0.5


@pytest.mark.parametrize(
    "op0, operand0, reverse0, op1, reverse1, expected",
    [
        ("multiply", 1.5, False, "add", False, X * 1.5 + Y),
        ("subtract", 2.0, True, "subtract", True, Y - (2.0 - X)),
        ("subtract", np.asarray([[1.0], [2.0], [3.0]]), False, "multiply", False, (X - np.asarray([[1.0], [2.0], [3.0]])) * Y),
    ],
)
def test_two_operations_in_one_vector_instruction(op0, operand0, reverse0, op1, reverse1, expected):
    out = tile(np.zeros_like(X))
    operand0 = tile(operand0) if isinstance(operand0, np.ndarray) else operand0
    tagged = sim.scalar_tensor_tensor(out, tile(X), op(op0), operand0, op(op1), tile(Y), reverse0=reverse0, reverse1=reverse1)
    assert np.array_equal(sim._array(out), np.asarray(expected, dtype=np.float32))
    assert (tagged._nki_engine, tagged._nki_api) == ("vector", f"{op0}_{op1}")
    assert len(tagged._nki_inputs) == 2 + isinstance(operand0, sim.NDArray)


def test_shapes_and_operands_are_checked():
    out = tile(np.zeros_like(X))
    with pytest.raises(ValueError):
        sim.scalar_tensor_tensor(out, tile(X), op("add"), 1.0, op("add"), 2.0)
    with pytest.raises(ValueError):
        sim.scalar_tensor_tensor(out, tile(X), op("add"), 1.0, op("add"), tile(Y[:, :2]))
    with pytest.raises(ValueError):
        sim.scalar_tensor_tensor(out, tile(X), op("add"), tile(Y), op("add"), tile(Y))


@pytest.mark.parametrize("target, generation", [("trn1", "gen2"), ("trn2", "gen3")])
def test_the_interpreted_part_follows_the_simulated_one(monkeypatch, target, generation):
    monkeypatch.setenv("NKI_SIM_TARGET", target)
    assert sim.Builder().nc_version == getattr(sim.nisa.nc_version, generation)
