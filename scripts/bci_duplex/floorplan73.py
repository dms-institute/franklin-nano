"""200 nm copy floorplan, SVG drawing generator, and lab commissioning auditor (Candidate 73).

Computes deterministic per-copy 200 nm circle area allocations for 16 and 32
channels/copy across both bench_attenuated_split and on_copy_storage modes,
renders scaled SVG engineering drawings, and verifies the lab BOM/fixture
commissioning auditor and manifest builder.

Simulation/design tooling only: physical_validation and physical_test_ready remain False.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from franklin_nano.simulation.optical_link import bench_ingest as ingest
from franklin_nano.simulation.optical_link import copy_floorplan as fp
from franklin_nano.simulation.optical_link import review_packet as rp

from . import packet69 as p69
from .local63 import s

TEMPLATE_DIR = Path("docs/bci-packet69")
SVG_16CH_PATH = TEMPLATE_DIR / "copy_floorplan_16ch.svg"
SVG_32CH_PATH = TEMPLATE_DIR / "copy_floorplan_32ch_storage.svg"


def _write_verified_bom(path: Path) -> None:
    fieldnames = [
        "role",
        "scope",
        "model_basis",
        "required_evidence",
        "part_id",
        "revision",
        "supplier",
        "lot",
        "physical_quantity",
        "compatibility_record",
        "status",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for role in ingest.REQUIRED_BOM_ROLES:
            writer.writerow(
                dict(
                    role=role,
                    scope="synthetic_selftest",
                    model_basis="selftest",
                    required_evidence="selftest",
                    part_id=f"SELFTEST-{role.upper()}-01",
                    revision="REV-ST",
                    supplier="SELFTEST-LAB",
                    lot="LOT-ST-001",
                    physical_quantity="1",
                    compatibility_record="COMPAT-ST-001",
                    status="verified",
                )
            )


def _write_verified_fixture(path: Path) -> None:
    fieldnames = [
        "channel",
        "instrument_id",
        "certificate",
        "calibration_date",
        "valid_through",
        "units",
        "range_min",
        "range_max",
        "uncertainty",
        "clock_id",
        "relative_time_bound_us",
        "raw_reference",
        "status",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for ch in ingest.REQUIRED_FIXTURE_CHANNELS:
            writer.writerow(
                dict(
                    channel=ch,
                    instrument_id=f"INST-{ch.upper()}",
                    certificate=f"CERT-{ch.upper()}-2026",
                    calibration_date="2026-12-01",
                    valid_through="2027-12-01",
                    units="arb",
                    range_min="0.0",
                    range_max="100.0",
                    uncertainty="0.5",
                    clock_id="CLK-MASTER-01",
                    relative_time_bound_us="0.5",
                    raw_reference=f"cal_{ch}.csv",
                    status="verified",
                )
            )


def _run_selftests(spec: rp.PacketSpec, floorplan_16: dict[str, Any]) -> dict[str, Any]:
    """Verify commissioning auditor rejects blank/malformed lab dirs and accepts complete ones."""
    forbidden = p69.archived_digests()
    results: dict[str, Any] = {}

    # 1. Blank template directory must fail with 0/8 BOM and 0/11 fixture verified
    blank_res = ingest.audit_commissioning_directory(
        TEMPLATE_DIR,
        spec=spec,
        manifest_name="manifest.template.json",
        forbidden_digests=forbidden,
    )
    results["blank_template_rejected"] = (
        not blank_res["commissioning_preflight_pass"]
        and blank_res["bom_audit"]["verified_count"] == 0
        and blank_res["fixture_audit"]["verified_count"] == 0
    )

    with tempfile.TemporaryDirectory(prefix="bci_floorplan73_") as tmp:
        d = Path(tmp)
        _write_verified_bom(d / "bom.csv")
        _write_verified_fixture(d / "fixture.csv")

        doc_paths: dict[str, Path] = {}
        for role in rp.DOCUMENT_ROLES:
            if role == "bill_of_materials":
                doc_paths[role] = d / "bom.csv"
            elif role == "fixture_calibration":
                doc_paths[role] = d / "fixture.csv"
            else:
                p = d / f"{role}.txt"
                p.write_text(
                    f"synthetic commissioning selftest document: {role}\n",
                    encoding="utf-8",
                )
                doc_paths[role] = p

        groups = [
            dict(group_id="site_A", copy_count=250, article_ids=[f"A-{i:03d}" for i in range(250)]),
            dict(group_id="site_B", copy_count=250, article_ids=[f"B-{i:03d}" for i in range(250)]),
        ]
        am = floorplan_16["areas_m2"]
        copy_budget = dict(
            copy_diameter_m=spec.copy_diameter_m,
            reporters_per_copy=spec.reporters_per_copy,
            channels_per_copy=spec.channels_per_copy,
            active_area_m2=am["active_area_m2"],
            support_area_m2=am["support_area_m2"],
            routing_area_m2=am["routing_area_m2"],
            storage_area_m2=am["storage_area_m2"],
            insulation_area_m2=am["insulation_area_m2"],
        )
        optical_split = dict(
            direct_fraction=0.80,
            storage_fraction=0.20,
            storage_mode="bench_attenuated_split",
        )
        manifest = ingest.build_manifest_from_files(
            spec=spec,
            article_revision="REV-ST-73",
            groups=groups,
            copy_budget=copy_budget,
            optical_split=optical_split,
            document_paths=doc_paths,
            base_dir=d,
        )
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # 2. Complete synthetic commissioning directory passes structural preflight
        ok_res = ingest.audit_commissioning_directory(d, spec=spec, forbidden_digests=forbidden)
        results["synthetic_complete_accepted"] = (
            ok_res["commissioning_preflight_pass"]
            and ok_res["bom_audit"]["verified_count"] == 8
            and ok_res["fixture_audit"]["verified_count"] == 11
            and ok_res["physical_validation"] is False
            and ok_res["physical_test_ready"] is False
        )

        # 3. Missing lot field in BOM must fail
        bad_bom = d / "bom_bad.csv"
        bad_bom.write_text(
            (d / "bom.csv").read_text(encoding="utf-8").replace("LOT-ST-001", "", 1),
            encoding="utf-8",
        )
        bad_bom_res = ingest.audit_bom_csv(bad_bom)
        results["missing_bom_lot_rejected"] = (
            not bad_bom_res["valid"] and bad_bom_res["verified_count"] == 7
        )

        # 4. Invalid fixture range (range_max <= range_min) must fail
        bad_fix = d / "fixture_bad.csv"
        bad_fix.write_text(
            (d / "fixture.csv").read_text(encoding="utf-8").replace("100.0", "0.0", 1),
            encoding="utf-8",
        )
        bad_fix_res = ingest.audit_fixture_csv(bad_fix)
        results["invalid_fixture_range_rejected"] = (
            not bad_fix_res["valid"] and bad_fix_res["verified_count"] == 10
        )

    return results


def run(audit_dir: Path | None = None) -> int:
    spec, _ = p69.build_spec()

    if audit_dir is not None:
        report = ingest.audit_commissioning_directory(
            audit_dir,
            spec=spec,
            forbidden_digests=p69.archived_digests(),
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["commissioning_preflight_pass"] else 2

    configs = [
        fp.FloorplanSpec(channels_per_copy=16, storage_mode="bench_attenuated_split"),
        fp.FloorplanSpec(channels_per_copy=16, storage_mode="on_copy_storage"),
        fp.FloorplanSpec(channels_per_copy=32, storage_mode="bench_attenuated_split"),
        fp.FloorplanSpec(channels_per_copy=32, storage_mode="on_copy_storage"),
    ]
    floorplans = [cfg.compute() for cfg in configs]
    for plan in floorplans:
        if not (plan["core_fits"] and plan["packet69_budget_check"]["fits"]):
            raise ValueError(
                f"Floorplan failed area budget: {plan['channels_per_copy']} {plan['storage_mode']}"
            )

    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    SVG_16CH_PATH.write_text(fp.render_floorplan_svg(floorplans[0]), encoding="utf-8")
    SVG_32CH_PATH.write_text(fp.render_floorplan_svg(floorplans[3]), encoding="utf-8")

    selftests = _run_selftests(spec, floorplans[2])
    if not all(selftests.values()):
        raise RuntimeError(f"Floorplan73 self-tests failed: {selftests}")

    report = dict(
        source="200 nm copy physical area floorplan, SVG drawings, and lab commissioning auditor",
        physical_validation=False,
        physical_test_ready=False,
        design_only=True,
        floorplans=floorplans,
        svg_outputs={
            str(SVG_16CH_PATH): rp.file_sha256(SVG_16CH_PATH),
            str(SVG_32CH_PATH): rp.file_sha256(SVG_32CH_PATH),
        },
        selftests=selftests,
        all_selftests_passed=all(selftests.values()),
    )
    s.r.m.temporal.save(
        "floorplan73",
        report,
        [
            Path(__file__),
            Path(fp.__file__),
            Path(ingest.__file__),
            Path(rp.__file__),
            Path(p69.__file__),
            SVG_16CH_PATH,
            SVG_32CH_PATH,
        ],
    )
    print(
        f"floorplan73: {len(floorplans)} floorplans verified, "
        f"{sum(selftests.values())}/{len(selftests)} commissioning self-checks passed",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit",
        type=Path,
        default=None,
        help="Audit a lab commissioning directory (bom.csv, fixture.csv, manifest.json).",
    )
    args = parser.parse_args(argv)
    return run(audit_dir=args.audit)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
