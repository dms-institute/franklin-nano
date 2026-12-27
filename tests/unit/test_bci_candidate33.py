"""Check the archived end-to-end run and receiver failure controls."""

import numpy as np
import pytest

from scripts.bci_duplex import candidate33 as sim


def test_order_requires_exact_site_count_and_gap():
    assert sim.ordered([[0.00105], [0.001]], [1, 0])
    assert not sim.ordered([[0.00105], [0.001]], [0, 1])
    assert not sim.ordered([[0.001], [0.0011]], [0, 1])
    assert not sim.ordered([[0.001, 0.002], []], [0])
    assert not sim.ordered([[], []], [0])


def test_photon_ledger_and_dark_input():
    x = np.zeros((2, 50, 2))
    x[0, 10:20] = 200
    result = sim.memory(x, 1e-5)
    assert result["max_abs_photon_residual"] < 1e-8
    assert result["paired_photons_by_record"][0] > 0
    assert result["paired_photons_by_record"][1] == 0
    assert result["task_accuracy"] is None


def test_shared_signal_and_clipping():
    b, t, _ = sim.tr.design()
    z = sim.m.optics(b, t)
    _, _, cmd = next(sim.tr.commands(t))
    rest = np.full_like(cmd, -0.065)
    flat, read, bleach = sim.emission(b, t, z, cmd, rest)
    rest[0, 300:350] = 0.025
    sig, _, _ = sim.emission(b, t, z, cmd, rest)
    np.testing.assert_array_equal(sig[:, :300], flat[:, :300])
    assert sig[0, 320] > flat[0, 320]
    np.testing.assert_allclose(
        sig * z["emitted_per_bin"], sig * z["memory_input_per_bin"] + sig * z["direct_per_bin"]
    )
    calls, n = sim.detect(sig * 1e6, read, bleach, t, np.eye(2), 4.9, 0.0, [123])
    assert n and calls == [[], []]


def test_provenance_and_event_accounting():
    data = sim.c.r.audit(sim.tr.SOURCE)
    result = sim.c.r.audit(sim.m.ROOT / "candidate33.json")
    assert not result["physical_validation"] and not result["physical_test_ready"]
    assert len(data["rows"]) == 21
    assert len(result["records"]) == 84
    assert result["totals"]["expected"] == 120
    for record in result["records"]:
        row = data["rows"][record["index"]]
        assert row["ports"] == record["ports"]
        assert record["actual"] == record["on_time"] + record["late"] + record["missed"]
        assert (
            sum(map(len, record["calls_s"])) == record["on_time"] + record["late"] + record["extra"]
        )
    assert result["memory"]["max_abs_photon_residual"] < 1e-5
    assert result["memory_fraction"] == pytest.approx(0.2)
