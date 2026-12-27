"""Unit tests for Candidate 73 200 nm copy floorplan and lab commissioning auditor."""

from __future__ import annotations

import json
from pathlib import Path

from franklin_nano.simulation.optical_link import bench_ingest as ingest
from franklin_nano.simulation.optical_link import copy_floorplan as fp

ROOT = Path("runs/bci_duplex")
TEMPLATE_DIR = Path("docs/bci-packet69")


def test_floorplan73_archive_and_svgs() -> None:
    report = json.loads((ROOT / "floorplan73.json").read_text(encoding="utf-8"))
    assert report["physical_validation"] is False
    assert report["physical_test_ready"] is False
    assert report["design_only"] is True
    assert report["all_selftests_passed"] is True
    assert len(report["floorplans"]) == 4

    for plan in report["floorplans"]:
        assert plan["core_fits"] is True
        assert plan["packet69_budget_check"]["fits"] is True
        assert plan["edge_to_edge_gap_nm"] > 49.0

    for rel_path in report["svg_outputs"]:
        svg_path = Path(rel_path)
        assert svg_path.is_file()
        text = svg_path.read_text(encoding="utf-8")
        assert "<svg" in text
        assert "PHYSICAL VALIDATION: FALSE" in text


def test_floorplan_rejects_invalid_storage_mode() -> None:
    try:
        fp.FloorplanSpec(storage_mode="excluded").compute()
    except ValueError as exc:
        assert "storage_mode" in str(exc)
    else:
        raise AssertionError("Expected ValueError for excluded storage_mode")


def test_blank_templates_report_zero_verified_rows() -> None:
    bom = ingest.audit_bom_csv(TEMPLATE_DIR / "bom.csv")
    assert bom["valid"] is False
    assert bom["verified_count"] == 0
    assert bom["required_count"] == 8

    fixture = ingest.audit_fixture_csv(TEMPLATE_DIR / "fixture.csv")
    assert fixture["valid"] is False
    assert fixture["verified_count"] == 0
    assert fixture["required_count"] == 11
