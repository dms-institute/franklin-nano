"""Unit tests for the paired-jitter breakdown and channel-count scaling study (Candidate 71)."""

from __future__ import annotations

import pytest

from scripts.bci_duplex import jitter71 as j71


def test_timing67_breakdown_partition():
    timing = j71.s.c.r.audit(j71.r.root / "timing67.json")
    b = j71.timing67_breakdown(timing)
    assert b["total_paired_records"] == 320
    assert b["strict_pass"] == 239
    assert (
        b["neuron_gap_failures"] + b["receiver_event_failures"] + b["delivery_gap_only_failures"]
        == b["total_failures"]
        == 81
    )
    assert b["neuron_gap_failures"] == 40
    assert b["receiver_event_failures"] == 26
    assert b["delivery_gap_only_failures"] == 15


def test_jitter71_archive_integrity():
    data = j71.s.c.r.audit(j71.r.root / "jitter71.json")
    assert data["physical_validation"] is False
    assert data["physical_test_ready"] is False
    assert data["assumed_material"] is True
    assert data["monotone_std_reduction"] is True
    assert data["monotone_pair_pass_improvement"] is True
    sweep = data["scaling_sweep"]
    assert [row["channels_per_copy"] for row in sweep] == [16, 32, 64]
    # Baseline per=16 reproduces noise65 paired actuation exactly.
    assert sweep[0]["pairs_pass"] == 70
    assert sweep[0]["pairs_total"] == 80
    assert sweep[0]["gap_min_us"] == pytest.approx(17.18, abs=0.02)
    assert sweep[0]["gap_max_us"] == pytest.approx(82.46, abs=0.02)
    assert all(row["quiet_pass"] == row["quiet_total"] == 8 for row in sweep)
