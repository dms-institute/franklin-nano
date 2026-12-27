"""Independent disk moment, beam and archival checks."""

import numpy as np
import pytest

from scripts.bci_duplex import geometry38 as g


def test_disk_moments():
    x, y, w = g.pp.disk(2.0, 16)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(x * x + y * y < 4)
    assert x @ w == pytest.approx(0.0, abs=1e-14)
    assert y @ w == pytest.approx(0.0, abs=1e-14)
    assert x**2 @ w == pytest.approx(1.0)
    assert y**2 @ w == pytest.approx(1.0)
    with pytest.raises(ValueError):
        g.pp.disk(-1.0, 16)


def test_gaussian_average_and_capture():
    b, t, _ = g.r.sim.tr.design()
    radius = g.c.PATCH_DIAMETER_M / 2
    u = radius**2 / (2 * t.command_sigma_m**2)
    for weighted in (False, True):
        beam, capture = g.pp.patch_optics(b.scope, t, radius, gaussian_read=weighted)
        assert beam[0] == pytest.approx(-np.expm1(-u) / u, rel=1e-10)
        assert 0 < capture[1] < capture[0] < 1
        assert capture.sum() <= 1
    with pytest.raises(ValueError):
        g.pp.patch_optics(b.scope, t, t.spacing_m)


def test_geometry_audit():
    result = g.r.c.r.audit(g.r.m.ROOT / "geometry38.json")
    assert not result["physical_validation"] and not result["physical_test_ready"]
    assert not result["integrated_replay_validated"]
    assert result["centers_outside"] == 4 and result["spherical_units_crossing_boundary"] == 12
    assert result["capture_error"] < 5e-4
    old, new = (result["summary"][k] for k in ("disk_legacy", "disk_matched"))
    assert sum(x["rejected"] for x in old.values()) > 0
    assert sum(x["rejected"] for x in new.values()) == 0
    assert sum(x["n"] for x in new.values()) == 128
    assert new["close"]["clean"] < new["close"]["n"]
