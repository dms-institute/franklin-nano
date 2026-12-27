"""Unit tests for Candidate 02 (Duplex Optical Tile) Nano + Bio simulation."""
from __future__ import annotations

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.duplex import (
    Tile,
    brightness,
    collection_bins,
    contrast,
)
from franklin_nano.simulation.optical_link.optical_memory import OpticalBank
from franklin_nano.simulation.optical_link.timing import Reader, capture, grade, interval

from physical_agent.hardware.nano_microscope import Bench
from scripts.bci_duplex import learning, library, trial


def test_tile_validation_and_geometry():
    tile = Tile(side=10, reporters_per_unit=2000)
    assert tile.units == 100
    pos = tile.positions()
    assert pos.shape == (100, 2)
    assert np.allclose(pos.mean(axis=0), 0.0)
    beam = tile.beam()
    assert 0.0 < beam[1] < beam[0] <= 1.0

    with pytest.raises(ValueError):
        Tile(side=0)
    with pytest.raises(ValueError):
        Tile(bin_width_m=6e-6, spacing_m=5e-6)
    with pytest.raises(ValueError):
        Tile(reporter="unknown")


def test_brightness_and_collection_bins_physical_bounds():
    bench = Bench()
    tile = Tile(side=10, reporters_per_unit=2000)
    diameter = bench.values["particle_diameter_m"]

    bins = collection_bins(bench.scope, diameter, tile)
    assert bins.shape == (2,)
    assert 0.0 < bins[1] < bins[0] < 1.0
    assert bins.sum() <= 1.0

    budget = brightness(bench.device, bench.scope, diameter, tile)
    assert budget["units"] == 100
    assert budget["size_m"] < tile.spacing_m
    assert budget["direct_e"][0] > 500.0
    assert budget["direct_e"][1] < budget["direct_e"][0] * 0.01
    assert 0.0 < budget["command_neighbor_ratio"] < 0.25

    # Transmission scales both excitation and collection legs.
    attenuated = brightness(bench.device, bench.scope, diameter, tile, transmission=0.5)
    assert attenuated["direct_e"][0] < 0.35 * budget["direct_e"][0]


def test_contrast_bounds_and_modes():
    bench = Bench()
    v = np.linspace(-0.08, 0.04, 200)
    for mode in ("target", "fixture", "dot_shape", "vf_proxy"):
        y = contrast(v, bench.device, Tile(reporter=mode, response_s=20e-6))
        assert y.shape == v.shape
        assert np.all(np.isfinite(y))
    with pytest.raises(ValueError):
        contrast(np.array([-0.5, 0.0]), bench.device, Tile())


def test_optical_bank_photon_conservation_and_reset():
    bank = OpticalBank(
        centers_per_pool=500, lifetime_s=100e-6, exchange_s_inv=2e4, radiative_yield=0.6
    )
    light = np.zeros((3, 20, 2))
    light[0, 0:5, 0] = 200.0
    light[1, 6:11, 1] = 200.0
    light[2, 0:5, 0] = 200.0
    light[2, 6:11, 1] = 200.0

    res = bank.propagate(light, 10e-6, substeps=4)
    accounted = res["stored"].sum(1) + res["emitted"].sum(axis=(1, 2)) + res["lost"]
    assert np.allclose(light.sum(axis=(1, 2)), accounted, rtol=1e-9)

    # Reset moves stored energy into loss ledger without breaking conservation.
    res_reset = bank.propagate(light, 10e-6, substeps=4, reset_at=6)
    accounted_reset = (
        res_reset["stored"].sum(1) + res_reset["emitted"].sum(axis=(1, 2)) + res_reset["lost"]
    )
    assert np.allclose(light.sum(axis=(1, 2)), accounted_reset, rtol=1e-9)
    assert res_reset["lost"][0] > res["lost"][0]

    # Coupled pool saturation makes [1,1] emit strictly less than [1,0] + [0,1].
    total_emit = res["emitted"].sum(axis=(1, 2))
    assert total_emit[2] < total_emit[0] + total_emit[1]


def test_timing_interval_and_grade():
    ci = interval(18, 20)
    assert ci["rate"] == pytest.approx(0.9)
    assert 0.0 < ci["lower"] < 0.9 < ci["upper"] < 1.0

    truth = np.array([[0.010, 0.01005], [0.020, np.nan], [np.nan, np.nan]])
    pred = np.array([[0.010005, 0.010055], [0.020002, np.nan], [np.nan, np.nan]])
    clipped = np.array([False, False, False])
    stats = grade(truth, pred, clipped)
    assert stats["pair_recovery"]["count"] == 1
    assert stats["silent_false_calls"] == 0
    assert stats["no_call"] == 0

    # Clipping invalidates credit even if prediction matches truth.
    stats_clip = grade(truth, pred, np.array([True, False, False]))
    assert stats_clip["pair_recovery"]["count"] == 0
    assert stats_clip["clipping"]["count"] == 1


def test_duplex_end_to_end_selectivity_and_blind_timing():
    bench = Bench()
    tile = Tile(side=10, reporters_per_unit=2000)
    budget = brightness(bench.device, bench.scope, bench.values["particle_diameter_m"], tile)
    catalog = library.build(bench, tile)
    report = library.actuation_report(catalog)
    for row in report:
        assert row["target_s"] is not None
        assert row["neighbor_s"] is None
        assert row["first_s"] is not None and row["second_s"] is not None
        assert row["second_s"] > row["first_s"]

    optical, reader = catalog.observations(bench, tile, budget)
    assert isinstance(reader, Reader)

    blank_stats, _, _ = trial.run_condition(
        catalog, optical, reader, bench, tile, budget, "blank", True, 16, 42, testing=True,
    )
    assert blank_stats["silent_false_calls"] == 0
    assert blank_stats["clipping"]["count"] == 0

    act_stats, _, _ = trial.run_condition(
        catalog, optical, reader, bench, tile, budget, "actuated", True, 16, 43, testing=True,
    )
    assert act_stats["silent_false_calls"] == 0
    assert sum(s["count"] for s in act_stats["sensitivity"]) >= 15

    pair_stats, _, _ = trial.run_condition(
        catalog, optical, reader, bench, tile, budget, "pair", True, 16, 44, testing=True,
    )
    assert pair_stats["pair_recovery"]["count"] >= 14
    assert pair_stats["clipping"]["count"] == 0


def test_capture_and_learning_smoke():
    bench = Bench()
    tile = Tile(side=10, reporters_per_unit=2000)
    budget = brightness(bench.device, bench.scope, bench.values["particle_diameter_m"], tile)
    rng = np.random.default_rng(7)
    q = np.full((2, 2, 50), 800.0)
    leak = np.full((2, 2, 50), 80.0)
    data, clipped = capture(q, leak, tile, rng)
    assert data.shape == q.shape
    assert not clipped.any()

    mem = learning.evaluate(tile, budget, seeds=[1, 2])
    assert mem["substep_relative_l2"] < 1e-2
    for entry in mem["modes"].values():
        assert entry["ledger_max_error"] < 1e-6
    # External digital controller solves the delayed XOR and adapts across reversal.
    digital_adaptive = mem["modes"]["digital_product"]["mean"][0]
    assert all(score > 0.90 for score in digital_adaptive)
