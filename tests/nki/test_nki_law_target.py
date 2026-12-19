"""Observed-instruction laws are accepted only for the part named by NKI_SIM_TARGET (unset or trn1: Inf2)."""
import json

import pytest

from triton_viz.tools import nki_cost_model as m


def memset(path, device):
    path.write_text(json.dumps({
        'schema': 'nki-observed-memset-law-v1', 'device': device, 'engine': 'vector',
        'law': {'base_ns': 90.0, 'per_element_ns': 1.04},
        'admitted': {'dtypes_in_isa': ['fp32'], 'free_min': 32, 'free_max': 1024, 'max_channels': 128},
        'evidence': {'memset_instructions': 5000, 'engines': {'Vector': 5000}, 'max_rel_residual': 0.015}}))
    return path


def readout(path, device):
    path.write_text(json.dumps({
        'schema': 'nki-observed-fused-reduction-readout-v1', 'device': device, 'engine': 'scalar', 'readout_ns': 279.0,
        'evidence': {'readout_instructions': 5000, 'engines': {'Scalar': 5000}}}))
    return path


@pytest.mark.parametrize('target, accepted', [(None, 'inf2-trn1'), ('trn1', 'inf2-trn1'), ('trn2', 'trn2')])
def test_laws_follow_the_simulated_part(monkeypatch, tmp_path, target, accepted):
    if target is None:
        monkeypatch.delenv('NKI_SIM_TARGET', raising=False)
    else:
        monkeypatch.setenv('NKI_SIM_TARGET', target)
    for device in ('inf2-trn1', 'trn2'):
        for cls, write in ((m.ObservedMemsetLaw, memset), (m.FusedReductionReadout, readout)):
            path = write(tmp_path / f'{cls.__name__}_{device}.json', device)
            if device == accepted:
                cls.from_json(path)
            else:
                with pytest.raises(ValueError):
                    cls.from_json(path)


def test_unknown_target_is_refused(monkeypatch):
    monkeypatch.setenv('NKI_SIM_TARGET', 'trn3')
    with pytest.raises(ValueError, match='unsupported NKI_SIM_TARGET'):
        m.law_device()


def test_simulation_result_serializes_non_numeric_components():
    result = m.SimulationResult(
        predicted_latency_ns=1.23456,
        components_ns={"final": 1.23456, "dma_surface_ood_geometries": [{"bytes": 64}]},
    )
    assert result.as_dict()["components_ns"] == {
        "final": 1.235, "dma_surface_ood_geometries": [{"bytes": 64}]
    }


def memset_one_element(path, one, free_min=1):
    value = json.loads(memset(path, 'trn2').read_text())
    value['admitted']['free_min'] = free_min
    value['evidence']['line_fit_sizes'] = [32, 1024]
    if one is not None:
        value['evidence']['one_element_modes'] = one
    path.write_text(json.dumps(value))
    return path


@pytest.mark.parametrize('one, free_min, ok', [
    ({'max_overestimate_ns': 13.9, 'max_underestimate_ns': 3.1}, 1, True),
    (None, 1, False),
    ({'max_overestimate_ns': 25.0, 'max_underestimate_ns': 3.1}, 1, False),
    ({'max_overestimate_ns': 13.9, 'max_underestimate_ns': 6.0}, 1, False),
    ({'max_overestimate_ns': 13.9}, 1, False),
    ({'max_overestimate_ns': 13.9, 'max_underestimate_ns': 3.1}, 2, False),
])
def test_trn2_one_element_memset_needs_bounded_evidence(monkeypatch, tmp_path, one, free_min, ok):
    monkeypatch.setenv('NKI_SIM_TARGET', 'trn2')
    path = memset_one_element(tmp_path / 'law.json', one, free_min)
    if ok:
        law = m.ObservedMemsetLaw.from_json(path)
        assert law.free_min == 1
    else:
        with pytest.raises(ValueError):
            m.ObservedMemsetLaw.from_json(path)


def test_trn2_law_without_one_element_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv('NKI_SIM_TARGET', 'trn2')
    assert m.ObservedMemsetLaw.from_json(memset(tmp_path / 'law.json', 'trn2')).free_min == 32
