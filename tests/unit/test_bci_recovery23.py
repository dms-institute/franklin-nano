"""Independent checks for optical timing and repeated virtual requests."""

import itertools

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import exposure_matrix as em

from scripts.bci_duplex import recovery23 as r


def test_rolling_observer_and_blind_symbols():
    np.testing.assert_allclose(em.overlap([-0.5, 0.5], [0.5, 2], 2, 1), [[0.5, 0], [0.5, 1]])
    np.testing.assert_allclose(em.rolling(1, 0, 1, 1, 6, 1), np.eye(6))
    # Previous and current rolling frames together collect every source bin per row.
    a = em.rolling(64, 3.5312e-6, 0.0005, 0.0005, 80, 1e-5)
    np.testing.assert_allclose(a.sum(0), 64)
    np.testing.assert_allclose(a[:, 24], a[:, 25], atol=1e-12)
    assert em.diagnostics(a)["rank"] == 48
    with pytest.raises(ValueError):
        em.rolling(1, 0, 1, 2, 6, 1)
    assert r.audit(r.m.ROOT / "camera23.json")["planned"] == em.diagnostics(a)


def test_queue_preserves_order_and_causal_timing():
    for seq in itertools.product([0, 1], repeat=5):
        for gap in [1, 2, 3]:
            slots = r.schedule(seq, gap)
            assert [p for p in slots if p >= 0] == list(seq)
            for side in (0, 1):
                assert (np.diff(np.flatnonzero(np.array(slots) == side)) >= gap).all()
    assert r.schedule([1, 0, 0, 1, 0], 3) == [1, 0, -1, -1, 0, 1, -1, 0]
    with pytest.raises(ValueError):
        r.schedule([0, -1, 0], 1)


def test_readout_requires_confirmation_and_rearm():
    x = np.array(
        [[0.01, -0.06, 0.01, 0.02, -0.05, 0.01, 0.01, -0.06, -0.06, 0.02, 0.01], [-0.06] * 11]
    )
    left, right = r.crossings(x, 2)
    np.testing.assert_allclose(left, np.array([4, 11]) * 50e-6)
    assert right == []
    assert r.score([0, -1], [0, r.PERIOD], [[0, r.PERIOD], []]) == ([1], 1)
    assert r.score([0], [0], [[0], [0]]) == ([0], 1)


def test_simulation_series():
    data = r.audit(r.m.ROOT / "recovery23.json")
    assert not data["physical_test_ready"] and not data["physical_validation"]
    for gap, hits in [(1, 82), (2, 102), (3, 160)]:
        subset = [row for row in data["rows"] if row["gap"] == gap and row["gain"] == 1]
        assert len(set(tuple(a["sequence"]) for a in subset)) == 32
        assert sum(sum(a["hits"]) for a in subset) == hits
        for a in subset:
            assert len(a["confirmed"]) == 3
            assert a["slots"] == r.schedule(a["sequence"], gap)
            assert r.score(a["slots"], data["starts_s"], a["spikes_s"]) == (a["hits"], a["extra"])
    control = [a for a in data["rows"] if a["gain"] == 0]
    assert len(control) == 1 and not any(control[0]["hits"])


def test_pickup_envelope_and_instrument_hold():
    from scripts.bci_duplex.pickup23 import extrema

    data = r.audit(r.m.ROOT / "pickup23.json")
    plan = r.audit(r.m.ROOT / "preflight23.json")
    assert not data["physical_test_ready"] and not plan["physical_test_ready"]
    assert data["measured_read_responsivity_a_w"] is None
    assert len(plan["unmeasured_fixture_fields"]) == 24
    assert len(plan["fixture_overrides"]) == 7
    assert data["sufficient_abs_responsivity_below_a_w"] * data[
        "absolute_charge_bound_per_a_w"
    ] + data["neighbor_charge_c"] == pytest.approx(data["quiet_limit_c"], abs=1e-24)
    dt = 1e-5
    tau = data["tau_s"]
    lo, hi = extrema(dt, tau, 5)
    # Independent integration by superposing exponentials from each switching edge.
    for pair in itertools.product([0, 1], repeat=5):
        light = [v for p in pair for v in (p, 1 - p)]
        changes = np.diff([0, *light, 0])
        times = np.arange(len(changes)) * dt

        def accumulated(t, changes=changes, times=times):
            return np.dot(changes, -tau * np.expm1(-np.maximum(t - times, 0) / tau))

        for i in range(12):
            value = accumulated((i + 5) * dt) - accumulated(i * dt)
            assert lo - 1e-16 <= value <= hi + 1e-16


def test_confirmed_readback_on_new_draws():
    data = r.audit(r.m.ROOT / "recovery23.json")
    for row in data["rows"]:
        if row["gain"] != 1:
            continue
        for draw in row["confirmed"][1:]:
            assert draw["observed"] == row["hits"]
            assert draw["extra"] == 0 and draw["clipped"] == 0
            assert draw["latencies_s"] is not None
