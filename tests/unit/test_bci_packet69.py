"""Unit tests for the revision-specific bench review packet (Candidate 69)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from franklin_nano.simulation.optical_link import review_packet as rp

from scripts.bci_duplex import packet69 as p69


def test_area_budget_bounds():
    spec, _ = p69.build_spec()
    ok = rp.check_area_budget(
        copy_diameter_m=spec.copy_diameter_m,
        active_area_m2=spec.active_area_floor_m2,
        support_area_m2=5.0e-15,
        routing_area_m2=4.0e-15,
        storage_area_m2=5.0e-15,
        insulation_area_m2=3.0e-15,
        active_floor_m2=spec.active_area_floor_m2,
        storage_mode="on_copy_storage",
    )
    assert ok["fits"] is True
    assert ok["remaining_area_m2"] > 0.0

    # Exceeding the 200 nm circle fails.
    overflow = rp.check_area_budget(
        copy_diameter_m=spec.copy_diameter_m,
        active_area_m2=spec.active_area_floor_m2,
        support_area_m2=1.0e-14,
        routing_area_m2=1.0e-14,
        storage_area_m2=1.0e-14,
        insulation_area_m2=1.0e-14,
        active_floor_m2=spec.active_area_floor_m2,
        storage_mode="on_copy_storage",
    )
    assert overflow["fits"] is False

    # on_copy_storage requires positive storage_area_m2.
    no_store = rp.check_area_budget(
        copy_diameter_m=spec.copy_diameter_m,
        active_area_m2=spec.active_area_floor_m2,
        support_area_m2=5.0e-15,
        routing_area_m2=4.0e-15,
        storage_area_m2=0.0,
        insulation_area_m2=3.0e-15,
        active_floor_m2=spec.active_area_floor_m2,
        storage_mode="on_copy_storage",
    )
    assert no_store["fits"] is False

    # bench_attenuated_split permits zero on-copy storage area.
    bench = rp.check_area_budget(
        copy_diameter_m=spec.copy_diameter_m,
        active_area_m2=spec.active_area_floor_m2,
        support_area_m2=5.0e-15,
        routing_area_m2=4.0e-15,
        storage_area_m2=0.0,
        insulation_area_m2=3.0e-15,
        active_floor_m2=spec.active_area_floor_m2,
        storage_mode="bench_attenuated_split",
    )
    assert bench["fits"] is True


def test_optical_split_validation():
    assert rp.check_optical_split(
        direct_fraction=0.80,
        storage_fraction=0.20,
        storage_mode="on_copy_storage",
    )["matches"]
    assert rp.check_optical_split(
        direct_fraction=0.80,
        storage_fraction=0.20,
        storage_mode="bench_attenuated_split",
    )["matches"]
    # Candidate 39 style excluded storage is rejected.
    bad = rp.check_optical_split(
        direct_fraction=1.0,
        storage_fraction=0.0,
        storage_mode="excluded",
    )
    assert bad["matches"] is False


def test_bench_attenuated_split_dossier(tmp_path: Path):
    spec, _ = p69.build_spec()
    manifest_path = p69._make_valid_synthetic_dossier(tmp_path, spec)
    data = json.loads(manifest_path.read_text())
    data["optical_split"]["storage_mode"] = "bench_attenuated_split"
    data["copy_budget"]["storage_area_m2"] = 0.0
    for doc in data["documents"].values():
        doc["functions"] = ["sensing", "stimulation"]
    alt = tmp_path / "bench_manifest.json"
    alt.write_text(json.dumps(data))
    res = rp.review_manifest(alt, spec, p69.archived_digests())
    assert res["ready"] is True
    assert res["physical_validation"] is False

    # Missing optical_storage function when on_copy_storage is claimed must fail.
    bad = copy.deepcopy(data)
    bad["optical_split"]["storage_mode"] = "on_copy_storage"
    bad["copy_budget"]["storage_area_m2"] = 5.0e-15
    bad_path = tmp_path / "bad_func.json"
    bad_path.write_text(json.dumps(bad))
    bad_res = rp.review_manifest(bad_path, spec, p69.archived_digests())
    assert bad_res["ready"] is False
    assert any("Missing required functions" in e for e in bad_res["errors"])


def test_packet69_archive_integrity():
    data = p69.s.c.r.audit(p69.r.root / "packet69.json")
    assert data["physical_validation"] is False
    assert data["physical_test_ready"] is False
    assert data["spec"]["copies_per_group"] == 250
    assert data["spec"]["reporters_per_copy"] == 2048
    assert data["spec"]["channels_per_copy"] == 32
    assert data["spec"]["direct_optical_fraction"] == pytest.approx(0.80)
    assert data["spec"]["storage_optical_fraction"] == pytest.approx(0.20)
    assert data["self_checks"]["all_self_checks_passed"] is True
    for template_path, expected_sha in data["template_files"].items():
        assert rp.file_sha256(Path(template_path)) == expected_sha
