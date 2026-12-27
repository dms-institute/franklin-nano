import pytest

from scripts.bci_duplex import inventory45 as inv


def test_population_ledger():
    d = inv.sim.c.r.audit(inv.sim.r.m.ROOT / "inventory45.json")
    assert d["optical_equivalent"]["reporters"] == 512000
    assert d["reporter_difference"] == 288000
    assert d["nominal_edge_gap_m"] == pytest.approx(0.62e-6, abs=1e-15)
    assert d["memory_area_m2"] is None and d["actual_reporter_count"] is None
    assert not any(
        d[k]
        for k in (
            "population_consistent",
            "physical_test_ready",
            "physical_validation",
            "verified_parts_list",
        )
    )


def test_budget_reconstruction():
    b, t, _ = inv.sim.r.sim.tr.design()
    z = inv.sim.r.m.optics(b, t)
    result = inv.reconcile(t, z)
    assert result["reporters_inferred_from_photons"] == pytest.approx(512000)
    with pytest.raises(ValueError, match="population"):
        inv.reconcile(t, dict(z, emitted_per_bin=z["emitted_per_bin"] * 800 / 512))
    with pytest.raises(ValueError, match="split"):
        inv.reconcile(t, dict(z, memory_input_per_bin=0))
