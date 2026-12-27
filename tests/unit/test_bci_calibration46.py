"""Check the actual checkout bytes against the circular per-reporter photon model."""

import numpy as np
import pytest

from scripts.bci_duplex import candidate39 as sim


def inferred_population(header, per_emitter):
    if not np.all(np.isfinite(header)) or np.any(header <= 0):
        raise ValueError("Bad calibration")
    counts = header / per_emitter
    if not np.isclose(counts[0], counts[1], rtol=1e-10, atol=0):
        raise ValueError("Inconsistent port population")
    return counts.mean()


def test_fixture_population_and_read_gain():
    b, t, _ = sim.r.sim.tr.design()
    z = sim.r.m.optics(b, t)
    beam, collection = sim.g.pp.patch_optics(
        b.scope, t, sim.c.PATCH_DIAMETER_M / 2, gaussian_read=True
    )
    per_emitter = (
        z["absorptions_per_reporter_s"]
        * t.exposure_s
        * z["rest_yield"]
        * (1 - t.memory_fraction)
        * z["detection_fraction"]
        * collection
    )
    root = sim.r.m.ROOT
    header = np.fromfile(root / "checkout41/fixture.bin", dtype="<f8", count=7)
    assert header.size == 7
    inventory = sim.c.r.audit(root / "inventory45.json")
    count = inferred_population(header[:2], per_emitter)
    assert count == pytest.approx(inventory["optical_equivalent"]["reporters"], rel=1e-10)
    assert count == pytest.approx(t.units * t.reporters_per_unit, rel=1e-10)
    assert header[2] == pytest.approx(sim.c.READ_MULT * beam[0], rel=1e-10)
    assert header[5] == sim.c.r.audit(root / "candidate39.json")["threshold_v"]
    assert header[6] == t.well_e
    with pytest.raises(ValueError, match="Inconsistent"):
        inferred_population(header[:2] * [1, 1.01], per_emitter)
    with pytest.raises(ValueError, match="Bad calibration"):
        inferred_population(np.array([np.nan, 1]), per_emitter)
