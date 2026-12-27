"""Candidate 04 receiver controls and branch accounting."""

from dataclasses import replace

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.duplex import brightness, contrast
from franklin_nano.simulation.optical_link.timing import calibrate_reference, capture

from physical_agent.hardware.nano_microscope import Bench
from scripts.bci_duplex import shared, validation


@pytest.fixture(scope="module")
def model():
    b = Bench()
    return b, brightness(b.device, b.scope, b.values["particle_diameter_m"], shared.TILE)


def test_reporter_proxy(model):
    b, budget = model
    assert budget["rest_yield"] == 0.13
    change = contrast([-0.065, 0.035], b.device, replace(shared.TILE, response_s=0.0))
    np.testing.assert_allclose(change, [0.0, 0.49], atol=1e-12)


def test_tap_budget(model):
    _, budget = model
    source = np.array([[[1.0, 0.0, 0.1], [0.0, 1.0, 0.6]]])
    tile = shared.TILE
    light = shared.tap(source, tile, budget)
    ratio = tile.memory_fraction / (1 - tile.memory_fraction)
    expected = np.array(budget["direct_e"]) * ratio
    np.testing.assert_allclose(light[0, 0] * tile.quantum_efficiency, expected)
    for mix in (0.0, 0.1, 0.5):
        sent = shared.tap(source, tile, budget, mix)
        np.testing.assert_allclose(sent.sum(2), light.sum(2))
        _, err = shared.optical_counts(sent)
        assert err < 1e-8
    with pytest.raises(ValueError):
        shared.tap(source, tile, budget, 1.0)


def test_charge_calibration_uses_training_only():
    data = np.zeros((5, 40))
    data[:, 10] = [0.0, 1.0, 1.0, 2.0, 1000.0]
    features = shared.charge_states(data, 4)
    np.testing.assert_allclose(features[:, 1], [0, 0, 0, 1, 999])
    assert shared.classify(features, np.array([False, True, True, False]), 4).tolist() == [False]


def test_gate_background_and_clipping():
    high = np.full((1, 300, 2), 1e6)
    with pytest.raises(ValueError, match="clipped"):
        shared.read(high, high * 0, shared.TILE, 12)


@pytest.mark.parametrize("scale", [0.9, 1.1])
def test_reference_calibration(scale):
    tile = shared.TILE
    rng = np.random.default_rng(41)
    correction = calibrate_reference(tile, rng, reference_scale=scale, samples=4096)
    assert abs(correction - scale) < 0.01
    leak = np.full((128, 2, 100), 80.0)
    raw, _ = capture(leak * 0, leak, tile, rng, reference_scale=scale)
    fixed, _ = capture(leak * 0, leak, tile, rng, reference_scale=scale, correction=correction)
    assert abs(fixed.mean()) < 1.0 < abs(raw.mean())
    with pytest.raises(ValueError):
        capture(leak * 0, leak, tile, rng, correction=0.0)


def test_late_gate_memory(model):
    _, budget = model
    scores = validation.delayed(budget, range(10, 14))["modes"]
    assert scores["optical"]["adaptive"] > 0.85
    for control in ("late_product", "reset", "no_pairs"):
        assert 0.43 < scores[control]["adaptive"] < 0.57
    assert scores["two_gates_product"]["adaptive"] > 0.95


def test_joint_scoring_counts_timing_misses():
    truth = np.array([True, False, True, False])
    r = shared.score(truth, dict(labels=truth, valid=np.array([True, False, True, True])))
    assert r["xor"]["count"] == 4
    assert r["simultaneous"]["count"] == 3


def test_requested_order_is_independent_of_readback():
    from scripts.bci_duplex.joint import intent

    times = np.array([[0.0, 50e-6], [50e-6, 0.0], [0.0, 100e-6], [0.0, np.nan], [50e-6, 0.0]])
    records = dict(
        first_site=np.array([0, 0, 0, 0, 1]),
        truth_s=times,
        prediction_s=times.copy(),
        clipped=np.zeros(5, bool),
    )
    assert intent(records, "dual").tolist() == [True, False, False, False, True]


def test_pair_clock_from_detector_only():
    from scripts.bci_duplex.clock_check import fit_clock
    from scripts.bci_duplex.library import GAINS, Catalog

    names = [(role, g) for role in ("first", "second") for g in GAINS]
    catalog = Catalog(np.array([]), np.array([]), names, np.full(10, np.nan))
    ids = np.arange(5).repeat(12)
    codes = np.column_stack([ids, ids + 5])
    times = 0.007 + np.column_stack([ids * 50e-6, ids * 50e-6 + 40e-6])
    records = dict(
        codes=codes,
        command_origin_s=np.zeros(len(ids)),
        prediction_s=times,
        clipped=np.zeros(len(ids), bool),
    )
    clock = fit_clock(catalog, records)
    assert len(clock) == 25
    assert clock[GAINS[0], GAINS[-1]] < 0
    assert clock[GAINS[-1], GAINS[0]] > 50e-6
    records["clipped"][:] = True
    with pytest.raises(ValueError):
        fit_clock(catalog, records)
