"""Unit tests for Candidate 74 cooperative two-pool optical PPRC on the 250-copy design."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("runs/bci_duplex")


def test_pprc74_archive_passes_controls_and_stays_honest() -> None:
    report = json.loads((ROOT / "pprc74.json").read_text(encoding="utf-8"))
    assert report["physical_validation"] is False
    assert report["physical_test_ready"] is False
    assert report["assumed_material"] is True

    locked = report["locked_design"]
    assert locked["copies_per_site"] == 250
    assert locked["reporters_per_copy"] == 2048
    assert locked["channels_per_copy"] == 32
    assert locked["centers_per_pool"] == 4000
    assert locked["coupled72_strict_pass"] == 275

    for check_key in ("nominal_checks", "dual_view_checks"):
        checks = report[check_key]
        assert all(checks.values()), f"{check_key} failed: {checks}"

    dual = report["dual_view_85pct"]["modes"]
    assert dual["integrated"]["adaptive_mean"] >= 0.88
    assert dual["history"]["adaptive_mean"] >= 0.85
    assert dual["reset"]["adaptive_mean"] < 0.55
    assert dual["disabled"]["adaptive_mean"] < 0.55
    assert dual["passive_exchange"]["adaptive_mean"] < 0.55
    assert dual["candidate02_passive_control"]["adaptive_mean"] < 0.55

    sweep = {row["throughput_scale"]: row for row in report["throughput_sweep"]}
    assert sweep[0.5]["passes_85pct_all_phases"] is False
    assert sweep[0.85]["passes_85pct_all_phases"] is True
    assert sweep[1.0]["passes_85pct_all_phases"] is True


def test_sweep_matches_recorded_phases() -> None:
    from math import isclose

    report = json.loads((ROOT / "pprc74.json").read_text(encoding="utf-8"))
    sweep = report["throughput_sweep"]
    assert [row["throughput_scale"] for row in sweep] == [0.5, 0.85, 1.0, 1.5, 2.0]
    for row in sweep:
        phases = row["adaptive_phases"]
        assert len(phases) == 3 and all(0 <= value <= 1 for value in phases)
        assert isclose(row["adaptive_mean"], sum(phases) / 3)
        assert row["min_phase"] == min(phases)
        assert row["passes_85pct_all_phases"] == (min(phases) >= 0.85)
    for row, key in zip(sweep[1:3], ("dual_view_85pct", "nominal_100pct"), strict=True):
        assert row["adaptive_phases"] == report[key]["modes"]["integrated"]["adaptive_phases"]
