"""Opt-in plateau extrapolation of the DMA bandwidth surface above its largest measured free size."""

from triton_viz.tools.nki_cost_model import DmaCalibrationSurface


def surface(top_ratio, tolerance):
    points = {}
    for p in (8, 128):
        for f, bw in ((1024, 10.0 * p), (8192, 20.0 * p), (16384, 20.0 * p), (32768, 20.0 * p * top_ratio)):
            points[(p, f)] = bw
    return DmaCalibrationSurface(points, plateau_tolerance=tolerance)


def test_flat_top_is_extrapolated_only_when_enabled():
    assert surface(1.01, None).lookup(128, 65536).match == "ood_clamped"
    flat = surface(1.01, 0.04).lookup(128, 65536)
    assert flat.match == "plateau_extrapolated" and flat.lookup_free_bytes == 32768
    assert surface(1.01, 0.04).lookup(32, 65536).match == "plateau_extrapolated"   # between measured partition counts


def test_rising_top_and_other_directions_stay_out_of_domain():
    assert surface(1.10, 0.04).lookup(128, 65536).match == "ood_clamped"
    assert surface(1.01, 0.04).lookup(128, 64).match == "ood_clamped"          # below the smallest measured size
    assert surface(1.01, 0.04).lookup(256, 65536).match == "ood_clamped"       # more partitions than measured
    assert surface(1.01, 0.04).lookup(128, 16384).match == "exact"
