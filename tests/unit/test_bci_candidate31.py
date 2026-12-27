"""Unit tests for Candidate 31 fast causal receiver and EDL-matched actuation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import fast_receiver as frx


def test_causal_ewma_decode_suppresses_dark_bins_and_tracks_bleach():
    cal = np.array([[500.0, 5.0], [5.0, 500.0]])
    bg = 50.0
    slope = 4.0
    n = 40
    # Alternating bright and near-dark illumination bins.
    drv = np.where((np.arange(n) % 2) == 0, 0.5, 0.001)
    illum = np.vstack([drv, drv])
    # Resting voltage = -65 mV (contrast = 0). Add modest noise on both bright and dark bins.
    rng = np.random.default_rng(7)
    bleach = 0.002
    surv = np.exp(-np.cumsum(drv) * bleach)
    expected = cal @ (illum * surv) + bg
    counts = expected + rng.normal(0.0, np.sqrt(expected))
    clip = np.zeros_like(counts, dtype=bool)

    est = frx.causal_ewma_decode(
        counts,
        clip,
        illum,
        cal,
        bg,
        slope,
        tau_bins=2.0,
        bleach_per_unit_bin=bleach,
    )
    # Skip bin 0 (dark prefix clamped by min_power); all subsequent bins stay near -65 mV.
    assert est.shape == (2, n - 1)
    assert np.all(np.abs(est[:, 1:] + 0.065) < 0.04)

    with pytest.raises(ValueError):
        frx.causal_ewma_decode(counts, clip, illum, cal, bg, slope, tau_bins=0.0)


def test_sustained_masked_ignores_dark_bins_and_rearms():
    times = np.arange(1, 9) * 10e-6
    est = np.array(
        [
            [-0.065, 5.0, 0.010, 0.020, -0.060, -0.060, 0.015, 0.020],
            [-0.065, -0.065, -0.065, -0.065, -0.065, -0.065, -0.065, -0.065],
        ]
    )
    # Mask out the noisy dark spike at bin 1 (est=5.0 V).
    mask = np.ones_like(est, dtype=bool)
    mask[0, 1] = False
    calls = frx.sustained_masked(est, times, 2, threshold_v=0.0, rearm_v=-0.040, mask=mask)
    assert calls[0] == pytest.approx([40e-6, 80e-6])
    assert calls[1] == []

    with pytest.raises(ValueError):
        frx.sustained_masked(est, times, 2, threshold_v=-0.05, rearm_v=-0.04)


def test_candidate31_report_integrity_and_checks():
    path = Path("runs/bci_duplex/candidate31.json")
    report = json.loads(path.read_text())
    assert report["candidate"] == "31"
    assert report["physical_validation"] is False
    assert report["physical_test_ready"] is False
    assert report["all_simulation_checks_passed"] is True
    for src, expected in report["source_sha256"].items():
        with Path(src).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        assert actual == expected, f"Stale hash for {src}"
    assert report["actuation"]["all_selective"] is True
    assert report["actuation"]["all_dual_ordered"] is True
    assert report["receiver"]["continuous_fast_0mv"]["on_time_rate"] >= 0.90
    assert report["receiver"]["continuous_fast_0mv"]["control_false_calls"] == 0
    assert report["receiver"]["continuous_fast_0mv"]["clipped_bins"] == 0
