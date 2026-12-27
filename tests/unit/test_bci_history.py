"""Controls for temporal inference, actuator routing and delayed photon accounting."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.afterglow import Afterglow
from franklin_nano.simulation.optical_link.ring import OpticalRing

from scripts.bci_duplex import closed_loop, history, storage, trial


def test_balanced_goals_and_no_current_bit_shortcut():
    bits = history.histories(42, 1024)
    assert len(np.unique(bits, axis=0)) == 64
    for subset in [bits[bits[:, -1]], bits[~bits[:, -1]]]:
        y = history.tasks(subset)
        assert (y.mean(0) == 0.5).all()
        assert np.unique(y[:, :2], axis=0, return_counts=True)[1].tolist() == [128] * 4
    with pytest.raises(ValueError):
        history.histories(42, 65)


def test_ring_requires_history():
    bits = history.histories(1, 512)
    result, report = history.compare(bits, bits, 100)
    assert (result == history.tasks(bits)).mean() > 0.98
    for mode in ("reset", "shuffled_history"):
        assert report[mode]["scores"]["both_actions"]["rate"] < 0.35
    with pytest.raises(ValueError):
        history.features(bits, 2, retention=1.5)
    with pytest.raises(ValueError):
        OpticalRing(nodes=0)
    with pytest.raises(ValueError, match="clipped"):
        ring = OpticalRing(device=replace(history.RING.device, well_e=1))
        history.features(bits, 2, ring)


def test_feedback_is_causal_and_ignores_ambiguous_observations():
    cmd = np.tile([True, False], (5, 1))
    pred = np.tile([0.1, np.nan], (5, 1))
    clip = np.array([False, True, False, False, False])
    fault = np.ones(5, dtype=bool)
    route, changes = closed_loop.rewire(cmd, pred, clip, fault, adapt=True)
    assert changes == [3]
    assert route.tolist() == [True, True, True, False, False]
    pred[-1] = np.nan
    assert np.array_equal(closed_loop.rewire(cmd, pred, clip, fault, adapt=True)[0], route)
    with pytest.raises(ValueError):
        trial.schedule(None, "single", 2, 1, testing=True, first_site=[0, 2])


def test_no_credit_for_ambiguity_swapped_site_or_bad_gap():
    predictions = np.tile([0.1, np.nan], (12, 1))
    predictions[0] = np.nan
    clipped = np.zeros(12, bool)
    assert closed_loop.flags(predictions, clipped)[1].tolist() == [False, True]
    goal = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    actual = np.array([[np.nan, np.nan], [0.01, np.nan], [np.nan, 0.01], [0.01, 0.01005]])
    decoded = actual.copy()
    decoded[3] += [20e-6, -20e-6]
    results = closed_loop.evaluate(
        goal,
        goal,
        np.zeros(4, int),
        actual,
        decoded,
        np.zeros(4, bool),
        np.array([False, True, True, True]),
        np.array([False, True, False, False]),
    )
    assert results["joint"]["count"] == 1
    assert results["unintended_site_records"] == 1
    assert results["by_goal"]["pair"]["count"] == 0


def test_delayed_light_photon_ledger_and_limits():
    m = Afterglow(800, 0.0004, 0.25, 0.6)
    inputs = np.array([[0.0, 0.0], [2.0, 4.0], [200.0, 300.0], [1e9, 1e9]])
    p = m.occupation(inputs, 1e-5)
    assert p[0] == 0 and np.all(np.diff(p) > 0) and p[-1] <= 1
    assert np.all(m.centers * p <= inputs.sum(1) * m.capture_fraction)
    emitted = m.delayed(p, 0, 1e-5, 0.8) + m.delayed(p, 1e-5, 1.0, 0.8)
    np.testing.assert_allclose(emitted, p * 0.6 * 0.8)
    np.testing.assert_allclose(m.occupation(np.repeat(inputs / 2, 2, axis=1), 5e-6), p)
    assert m.delayed(1.0, 0.1, 0.001, 1.0) < 1e-100
    with pytest.raises(ValueError):
        m.occupation(-inputs, 1e-5)
    with pytest.raises(ValueError):
        m.delayed(1.0, -1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        replace(m, capture_fraction=1.01)


def test_storage_controls():
    root = Path(__file__).resolve().parents[2] / "runs/bci_duplex"
    prev = json.loads((root / "photonic.json").read_bytes())
    profiles = np.loadtxt(root / "bench_reference/profiles.csv", delimiter=",", skiprows=1)
    m = replace(storage.MODEL, capture_fraction=0.4)
    for reset in (True, False):
        r = storage.four_way(
            m, profiles, prev["budget"], prev["tile"], 20e-6, 12, n=1024, reset=reset
        )
        assert r["joint"]["rate"] == 0.25 if reset else r["joint"]["rate"] > 0.95
    latch = storage.hysteresis(4301)
    assert not latch["midpoint_switch"] and latch["ideal_near_threshold_count_upper"] < 0.51


def test_collective_score_does_not_hide_complement_error():
    from scripts.bci_duplex.array_check import assess

    truth = np.array([[0, 1, 1, 0], [1, 1, 0, 1]], bool)
    report = assess(truth, ~truth, np.array([False, True]))
    assert report["all_flags"]["count"] == 0
    assert report["all_neighbor_xors"]["count"] == 1


def test_compensation_observation_has_no_influence():
    root = Path(__file__).resolve().parents[2] / "runs/bci_duplex"
    prev = json.loads((root / "photonic.json").read_bytes())
    profiles = np.loadtxt(root / "bench_reference/profiles.csv", delimiter=",", skiprows=1)

    def scramble(y, p, c):
        y[:] = False
        p[:] = True
        c[:] = True

    args = (
        replace(storage.MODEL, capture_fraction=0.4),
        profiles,
        prev["budget"],
        prev["tile"],
        20e-6,
        22,
    )
    r = storage.four_way(*args, n=512, drift=0.02, compensate=True, observe_results=scramble)
    assert r == storage.four_way(*args, n=512, drift=0.02, compensate=True)
    assert r["joint"]["rate"] > 0.98


def test_routing_monitor_rejects_dead_saturated_or_short_circuited_ports():
    from scripts.bci_duplex.route_check import identify

    x = np.array(
        [
            [[300, 100], [100, 300]],
            [[100, 300], [300, 100]],
            [[60, 60], [60, 60]],
            [[300, 100], [300, 100]],
            [[6000, 100], [100, 300]],
        ]
    )
    valid, reverse = identify(x, 60, 240, 5000)
    assert valid.tolist() == [True, True, False, False, False]
    assert reverse[:2].tolist() == [False, True]
    with pytest.raises(ValueError):
        identify(x[:, :1], 60, 240, 5000)
