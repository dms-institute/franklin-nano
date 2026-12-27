"""Unit tests for the unified integrated nanobot simulation (Candidate 15)."""

from __future__ import annotations

import numpy as np

from scripts.bci_duplex import integrated


def test_witness_interlock_multi_blocks_and_recovers():
    rng = np.random.default_rng(10)
    commands = np.array(
        [[0, 0], [1, 0], [0, 1], [1, 1]] * 64,
        dtype=bool,
    )
    cfg = {
        "tile": {
            "background_e": 59.18,
            "leakage_e": 236.74,
            "well_e": 5000,
            "read_noise_e": 1.2,
        },
        "budget": {"command_neighbor_ratio": 0.208},
    }

    stable = integrated.witness_interlock_multi(commands, cfg, rng, fault="stable")
    assert stable["wrong_dispatches"] == 0
    assert stable["correct_dispatches"] == stable["active_requests"]

    for fault in ("crossed", "common", "duplicated"):
        res = integrated.witness_interlock_multi(commands, cfg, rng, fault=fault)
        assert res["wrong_dispatches"] == 0
        assert res["blocked_manifested_faults"] == res["manifested_faults"]

    lost = integrated.witness_interlock_multi(commands, cfg, rng, fault="lost")
    assert lost["wrong_dispatches"] == 0
    assert lost["sent"] == 0

    late = integrated.witness_interlock_multi(commands, cfg, rng, fault="late")
    assert late["wrong_dispatches"] <= 1
    assert late["first_alarm_episode"] is not None

    weak32 = integrated.witness_interlock_multi(commands, cfg, rng, fault="weak", repeats=32)
    assert weak32["wrong_dispatches"] == 0
    assert weak32["correct_dispatches"] == weak32["active_requests"]


def test_integrated_simulation_smoke():
    report = integrated.run(
        seed=151000,
        timing_blocks=32,
        coop_seeds=4,
        episodes=64,
        parallel_n=64,
    )
    assert report["candidate"] == "15-integrated-sim"
    assert report["physical_validation"] is False
    assert report["assumed_material"] is True
    assert report["scorecard"]["geometry_within_5um_spacing"] is True
    assert report["scorecard"]["water_paths_under_10pct_loss"] is True
    assert report["scorecard"]["bio_hh_selective_actuation_all_gains"] is True
    assert report["scorecard"]["bio_hh_ordered_dual_firing_all_gains"] is True
    assert report["scorecard"]["witness_blocks_all_persistent_faults"] is True
    assert report["scorecard"]["witness_catches_late_swap"] is True
    assert report["scorecard"]["honest_physical_validation_false"] is True
    assert report["cooperative_pprc"]["modes"]["integrated"]["ledger_max_error"] < 1e-7
    assert report["noisy_particle_checkout"]["all_contrasts_resolved"] is True
    assert report["energy_ledger"]["read_energy_per_100ms_block_j"] > 0.0
