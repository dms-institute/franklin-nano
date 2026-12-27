"""Unit tests for Candidate 72 full coupled neuron + receiver channel scaling."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("runs/bci_duplex")


def test_coupled72_archive_matches_timing67_and_improves_monotonically() -> None:
    report = json.loads((ROOT / "coupled72.json").read_text(encoding="utf-8"))
    assert report["physical_validation"] is False
    assert report["physical_test_ready"] is False
    assert report["assumed_material"] is True
    assert report["baseline_matches_timing67"] is True
    assert report["monotone_strict_improvement"] is True
    assert report["all_quiet_controls_clean"] is True

    sweep = {row["channels_per_copy"]: row for row in report["sweep"]}
    assert set(sweep.keys()) == {16, 32, 64}

    assert sweep[16]["paired_strict_pass"] == 239
    assert sweep[16]["paired_original_pass"] == 254
    assert sweep[16]["failure_breakdown"] == {
        "total_failures": 81,
        "neuron_gap_failures": 40,
        "receiver_event_failures": 26,
        "delivery_gap_only_failures": 15,
    }

    assert sweep[32]["paired_strict_pass"] == 275
    assert sweep[32]["failure_breakdown"]["neuron_gap_failures"] == 8
    assert sweep[64]["paired_strict_pass"] == 280
    assert sweep[64]["failure_breakdown"]["neuron_gap_failures"] == 4
    for row in sweep.values():
        assert row["quiet_rx_pass"] == row["quiet_total"] == 32
        assert row["active_fraction_of_200nm_circle"] < 0.35
