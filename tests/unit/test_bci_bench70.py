"""Unit tests for the revision-anchored offline bench acceptance gate (Candidate 70)."""

from __future__ import annotations

import pytest
from franklin_nano.simulation.optical_link import bench_gate as bg

from scripts.bci_duplex import bench70 as b70


def test_clopper_pearson_upper_bounds():
    assert bg.clopper_pearson_upper(0, 512) < 0.01
    assert bg.clopper_pearson_upper(1, 512) > 0.01
    assert bg.clopper_pearson_upper(0, 1) > 0.99
    with pytest.raises(ValueError):
        bg.clopper_pearson_upper(2, 1)


def test_paired_delivery_gap_respects_uncertainty():
    # Nominal gap = 26 us (d1 = 24 us, d2 = 0 us), causal & within 25-75 us when u = 0,
    # but +/- 1 us timestamp bound pushes worst-case lower gap to 24 us (< 25 us).
    trial = dict(
        order="AB",
        command="off",
        references_s={"A": 0.01, "B": 0.01005},
        calls_s={"A": [0.010024], "B": [0.01005]},
        clipped=False,
        dropped=False,
    )
    tight = bg.score_paired_trials(
        [trial], timestamp_bound_s=0.0, max_delay_s=30e-6, min_pass_rate=1.0
    )
    assert tight["passed"] is True
    uncertain = bg.score_paired_trials(
        [trial], timestamp_bound_s=1e-6, max_delay_s=30e-6, min_pass_rate=1.0
    )
    assert uncertain["passed"] is False


def test_bench70_archive_integrity():
    data = b70.s.c.r.audit(b70.r.root / "bench70.json")
    assert data["physical_validation"] is False
    assert data["physical_test_ready"] is False
    assert data["self_checks"]["all_self_checks_passed"] is True
    assert data["self_checks"]["single_block_upper_prob"] > 0.99
    assert data["self_checks"]["full_512_block_upper_prob"] < 0.01
