"""Revision-specific bench review packet and preflight validator (Candidate 69).

Replaces the stale Candidate 39 bench paperwork (docs/bci-bench50) with a
revision-anchored dossier checking:
- exact simulation archive digests (layout57, reference59, timing67, quiet68),
- two 250-copy groups (500 distinct copy IDs total),
- the 80% direct / 20% optical-storage photon split,
- the per-copy projected area budget inside each 200 nm circle,
- non-archived physical evidence files across all six required roles.

Physical validation remains False; passing preflight only verifies dossier
consistency prior to bench acquisition.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from franklin_nano.simulation.optical_link import review_packet as rp

from . import preflight44
from .readout64 import r, s

PACKET_DIR = Path("docs/bci-packet69")
ANCHOR_FILES = (
    "layout57.json",
    "layout57.csv",
    "reference59.json",
    "timing67.json",
    "quiet68.json",
    "coupled72.json",
)
LOCKED_CHANNELS_PER_COPY = 32


def build_spec() -> tuple[rp.PacketSpec, dict]:
    """Construct the PacketSpec directly from audited simulation archives."""
    layout = s.c.r.audit(r.root / "layout57.json")
    ref = s.c.r.audit(r.root / "reference59.json")
    s.c.r.audit(r.root / "timing67.json")
    quiet = s.c.r.audit(r.root / "quiet68.json")
    coupled = s.c.r.audit(r.root / "coupled72.json")
    row32 = next(
        row for row in coupled["sweep"] if int(row["channels_per_copy"]) == LOCKED_CHANNELS_PER_COPY
    )
    anchors = {
        f"runs/bci_duplex/{name}": rp.file_sha256(r.root / name) for name in ANCHOR_FILES
    }
    direct_frac = float(ref["direct_fraction"])
    storage_frac = round(1.0 - direct_frac, 12)
    spec = rp.PacketSpec(
        revision_anchor_sha256=anchors,
        groups_required=2,
        copies_per_group=int(layout["copies_per_site"]),
        copy_diameter_m=float(layout["radius_m"]) * 2.0,
        pitch_m=float(layout["pitch_m"]),
        radial_clearance_m=float(layout["balanced"]["margin_m"]),
        reporters_per_copy=int(layout["reporters_per_copy"]),
        channels_per_copy=LOCKED_CHANNELS_PER_COPY,
        active_footprint_fraction=float(row32["active_fraction_of_200nm_circle"]),
        direct_optical_fraction=direct_frac,
        storage_optical_fraction=storage_frac,
        site_spacing_m=5.0e-6,
        frame_period_s=float(quiet["frame_period_s"]),
        quiet_block_s=float(quiet["scored_frames"]) * float(quiet["frame_period_s"]),
        pair_gap_bounds_s=(25e-6, 75e-6),
    )
    meta = dict(
        timing_strict_pairs=int(row32["paired_strict_pass"]),
        timing_total_pairs=int(row32["paired_total"]),
        quiet_blocks_per_condition=int(quiet["blocks_per_condition"]),
        quiet_max_upper_prob=max(
            float(port["upper_probability"])
            for cond in quiet["conditions"].values()
            for port in cond["ports"].values()
        ),
    )
    return spec, meta


def archived_digests() -> set[str]:
    """Collect digests of all archived simulation outputs and blank packet templates."""
    values = preflight44.archived_digests()
    if PACKET_DIR.is_dir():
        values.update(rp.file_sha256(p) for p in PACKET_DIR.glob("*") if p.is_file())
    return values


def write_packet_templates(spec: rp.PacketSpec, meta: dict) -> list[Path]:
    """Write the blank revision-specific review dossier templates to docs/bci-packet69/."""
    PACKET_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    manifest_path = PACKET_DIR / "manifest.template.json"
    manifest_path.write_text(json.dumps(rp.build_template(spec), indent=2) + "\n")
    written.append(manifest_path)

    bom_path = PACKET_DIR / "bom.csv"
    bom_rows = [
        (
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
        ),
        (
            "sensing",
            "per copy (250/group)",
            f"{spec.reporters_per_copy} optical equivalents/copy "
            f"({spec.reporters_per_copy * spec.copies_per_group} per group)",
            "identity and measured voltage contrast on integrated copy",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
        (
            "stimulation",
            "per copy (250/group)",
            f"{spec.channels_per_copy} modeled channels/copy "
            f"({spec.channels_per_copy * spec.copies_per_group} per group)",
            "identity and independent electrical/optical output on same copy",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
        (
            "optical_storage_split",
            "per copy or bench splitter",
            f"{spec.direct_optical_fraction * 100:.0f}% direct / "
            f"{spec.storage_optical_fraction * 100:.0f}% storage",
            "measured split ratio; area allocation if on-copy or attenuator cert if bench",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
        (
            "interface_and_support",
            "per copy (200 nm circle)",
            f"<= {spec.remaining_area_ceiling_m2 * 1e18:.1f} nm^2 remaining "
            f"({(1.0 - spec.active_footprint_fraction) * 100:.1f}% of circle)",
            "cross-section, support, routing, and insulation clearances",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
        (
            "dual_view_receiver",
            "fixture (two cameras)",
            f"{spec.frame_period_s * 1e6:.0f} us global shutter, 85% view transmission",
            "calibrated gain, read noise, well depth, and inter-camera skew",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
        (
            "matched_reference_path",
            "fixture (stray-light ref)",
            "simultaneous zero-reporter stray/background channel per port and view",
            "measured spectral/spatial isolation and independent noise calibration",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
        (
            "output_monitor",
            "fixture (independent)",
            "archived stimulation response for sites A and B",
            "independent monitor verifying selective stimulation and 25-75 us pair gap",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
        (
            "temperature_and_clock",
            "fixture (common timebase)",
            f"100 ms quiet blocks, <= {meta['quiet_max_upper_prob'] * 100:.2f}% upper limit",
            "calibration certificate, clock skew bound, and thermal sensor uncertainty",
            "",
            "",
            "",
            "",
            "",
            "",
            "unverified",
        ),
    ]
    with bom_path.open("w", newline="") as handle:
        csv.writer(handle).writerows(bom_rows)
    written.append(bom_path)

    budget_path = PACKET_DIR / "copy_budget.csv"
    circle_nm2 = spec.circle_area_m2 * 1e18
    active_nm2 = spec.active_area_floor_m2 * 1e18
    rem_nm2 = spec.remaining_area_ceiling_m2 * 1e18
    budget_rows = [
        (
            "component",
            "model_floor_nm2",
            "allocated_nm2",
            "fraction_of_200nm_circle",
            "evidence",
            "status",
        ),
        (
            "projected_circle_200nm",
            f"{circle_nm2:.2f}",
            "",
            "1.0000",
            "200 nm diameter ceiling",
            "reference",
        ),
        (
            "active_sensing_and_stim",
            f"{active_nm2:.2f}",
            "",
            f"{spec.active_footprint_fraction:.4f}",
            f"{spec.reporters_per_copy} reporters + {spec.channels_per_copy} channels",
            "unverified",
        ),
        ("support_structure", "0.00", "", "", "drawing and tolerance stack", "unverified"),
        ("routing_and_contacts", "0.00", "", "", "routing width and edge clearance", "unverified"),
        (
            "on_copy_optical_storage",
            "0.00",
            "",
            "",
            "required >0 if storage_mode=on_copy_storage",
            "unverified",
        ),
        (
            "insulation_and_barriers",
            "0.00",
            "",
            "",
            "dielectric/optical isolation width",
            "unverified",
        ),
        (
            "remaining_margin_ceiling",
            f"{rem_nm2:.2f}",
            "",
            f"{1.0 - spec.active_footprint_fraction:.4f}",
            "must stay >= 0",
            "unverified",
        ),
    ]
    with budget_path.open("w", newline="") as handle:
        csv.writer(handle).writerows(budget_rows)
    written.append(budget_path)

    fixture_path = PACKET_DIR / "fixture.csv"
    fixture_rows = [
        (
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
        ),
        *[
            (ch, "", "", "", "", "", "", "", "", "", "", "", "unverified")
            for ch in (
                "input_A",
                "input_B",
                "receiver_A",
                "receiver_B",
                "reference_A",
                "reference_B",
                "command_A",
                "command_B",
                "output_A",
                "output_B",
                "temperature",
            )
        ],
    ]
    with fixture_path.open("w", newline="") as handle:
        csv.writer(handle).writerows(fixture_rows)
    written.append(fixture_path)

    plan_path = PACKET_DIR / "plan.md"
    plan_path.write_text(
        "# Revision-specific inert bench review sheet (Candidate 69)\n\n"
        "Draft template only. Keep these template files unchanged and fill actual measured\n"
        "values into a separate dossier directory before calling:\n\n"
        "```sh\n"
        "python -m scripts.bci_duplex.packet69 --review /path/to/dossier/manifest.json\n"
        "```\n\n"
        "## Locked simulation basis\n\n"
        f"- Two sites spaced `{spec.site_spacing_m * 1e6:.1f} um` apart, `{spec.copies_per_group}` "
        f"identical `{spec.copy_diameter_m * 1e9:.0f} nm` copies per group "
        f"(`pitch = {spec.pitch_m * 1e9:.2f} nm`, radial clearance "
        f"`{spec.radial_clearance_m * 1e9:.2f} nm`).\n"
        f"- Per copy: `{spec.reporters_per_copy}` reporters and `{spec.channels_per_copy}` "
        f"channels occupying `{spec.active_footprint_fraction * 100:.2f}%` (`{active_nm2:.1f} "
        f"nm^2` of `{circle_nm2:.1f} nm^2`), leaving `{rem_nm2:.1f} nm^2` for support, routing, "
        "insulation, and any on-copy optical storage.\n"
        f"- Optical split: `{spec.direct_optical_fraction * 100:.0f}%` direct readout / "
        f"`{spec.storage_optical_fraction * 100:.0f}%` optical storage (`storage_mode` must be "
        "`on_copy_storage` with positive `storage_area_m2`, or `bench_attenuated_split` with an "
        "external calibrated 80/20 split record).\n"
        f"- Timing & quiet benchmarks: `{spec.pair_gap_bounds_s[0] * 1e6:.0f}-"
        f"{spec.pair_gap_bounds_s[1] * 1e6:.0f} us` paired delivery gap (`timing67`: "
        f"`{meta['timing_strict_pairs']}/{meta['timing_total_pairs']}` simulated pairs), "
        f"`{spec.quiet_block_s * 1e3:.0f} ms` quiet controls (`quiet68`: "
        f"`0/{meta['quiet_blocks_per_condition']}` per condition, upper limit "
        f"`{meta['quiet_max_upper_prob'] * 100:.3f}%`).\n\n"
        "No physical approvals or measured values are recorded here. "
        "`physical_validation` remains `false`.\n"
    )
    written.append(plan_path)
    return written


def _make_valid_synthetic_dossier(tmpdir: Path, spec: rp.PacketSpec) -> Path:
    """Create a temporary synthetic dossier solely to exercise validator acceptance."""
    ids_a = [f"A-{i:03d}" for i in range(spec.copies_per_group)]
    ids_b = [f"B-{i:03d}" for i in range(spec.copies_per_group)]
    all_ids = ids_a + ids_b
    manifest = rp.build_template(spec)
    manifest["article_revision"] = "SYNTHETIC-SELFTEST-REV1"
    manifest["groups"] = [
        dict(group_id="site-A", copy_count=spec.copies_per_group, article_ids=ids_a),
        dict(group_id="site-B", copy_count=spec.copies_per_group, article_ids=ids_b),
    ]
    manifest["copy_budget"].update(
        active_area_m2=spec.active_area_floor_m2,
        support_area_m2=4.0e-15,
        routing_area_m2=3.0e-15,
        storage_area_m2=6.0e-15,
        insulation_area_m2=3.0e-15,
    )
    manifest["optical_split"]["storage_mode"] = "on_copy_storage"
    for role in rp.DOCUMENT_ROLES:
        doc_file = tmpdir / f"{role}.txt"
        doc_file.write_text(f"synthetic validator self-test document for {role}\n")
        manifest["documents"][role] = dict(
            path=doc_file.name,
            sha256=rp.file_sha256(doc_file),
            revision="SYNTHETIC-SELFTEST-REV1",
            article_ids=all_ids,
            functions=["sensing", "stimulation", "optical_storage"],
        )
    manifest_path = tmpdir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def run_self_checks(spec: rp.PacketSpec, archived: set[str]) -> dict:
    """Verify Franklin rejects stale/invalid packets and accepts a structurally complete one."""
    blank_res = rp.review_manifest(PACKET_DIR / "manifest.template.json", spec, archived)
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        valid_path = _make_valid_synthetic_dossier(tmp, spec)
        valid_res = rp.review_manifest(valid_path, spec, archived)
        base_data = json.loads(valid_path.read_text())

        # Case 1: Stale Candidate 39 anchor + excluded storage.
        c39 = copy.deepcopy(base_data)
        c39["revision_anchor_sha256"] = {
            "runs/bci_duplex/candidate39.json": preflight44.digest(preflight44.MODEL)
        }
        c39["optical_split"] = dict(
            direct_fraction=1.0, storage_fraction=0.0, storage_mode="excluded"
        )
        c39_path = tmp / "c39.json"
        c39_path.write_text(json.dumps(c39))
        c39_res = rp.review_manifest(c39_path, spec, archived)

        # Case 2: Wrong copy count (256 instead of 250).
        c256 = copy.deepcopy(base_data)
        c256["groups"][0]["copy_count"] = 256
        c256_path = tmp / "c256.json"
        c256_path.write_text(json.dumps(c256))
        c256_res = rp.review_manifest(c256_path, spec, archived)

        # Case 3: Area overflow beyond 200 nm circle.
        over = copy.deepcopy(base_data)
        over["copy_budget"]["storage_area_m2"] = 3.0e-14
        over_path = tmp / "over.json"
        over_path.write_text(json.dumps(over))
        over_res = rp.review_manifest(over_path, spec, archived)

        # Case 4: on_copy_storage claimed with zero storage area.
        zero_store = copy.deepcopy(base_data)
        zero_store["copy_budget"]["storage_area_m2"] = 0.0
        zero_store_path = tmp / "zero_store.json"
        zero_store_path.write_text(json.dumps(zero_store))
        zero_store_res = rp.review_manifest(zero_store_path, spec, archived)

        # Case 5: Archived template file reused as physical evidence.
        reused = copy.deepcopy(base_data)
        copied_bom = tmp / "copied_bom.csv"
        copied_bom.write_bytes((PACKET_DIR / "bom.csv").read_bytes())
        reused["documents"]["bill_of_materials"]["path"] = copied_bom.name
        reused["documents"]["bill_of_materials"]["sha256"] = rp.file_sha256(copied_bom)
        reused_path = tmp / "reused.json"
        reused_path.write_text(json.dumps(reused))
        reused_res = rp.review_manifest(reused_path, spec, archived)

    checks = dict(
        blank_template_rejected=not blank_res["ready"],
        candidate39_mismatch_rejected=(
            not c39_res["ready"]
            and any("anchor" in e.lower() for e in c39_res["errors"])
            and any("storage_mode" in e for e in c39_res["errors"])
        ),
        wrong_copy_count_rejected=(
            not c256_res["ready"] and any("copy_count" in e for e in c256_res["errors"])
        ),
        area_overflow_rejected=(
            not over_res["ready"]
            and any("exceeds projected circle" in e for e in over_res["errors"])
        ),
        on_copy_zero_storage_area_rejected=(
            not zero_store_res["ready"]
            and any("positive storage_area_m2" in e for e in zero_store_res["errors"])
        ),
        archived_template_reuse_rejected=(
            not reused_res["ready"]
            and any("Archived simulation or template file" in e for e in reused_res["errors"])
        ),
        synthetic_complete_dossier_accepted=(
            valid_res["ready"] and valid_res["physical_validation"] is False
        ),
    )
    return dict(
        checks=checks,
        all_self_checks_passed=all(checks.values()),
        blank_error_count=len(blank_res["errors"]),
        candidate39_errors=c39_res["errors"],
        synthetic_area_utilization=valid_res["area_budget"]["utilization_fraction"],
    )


def run() -> int:
    spec, meta = build_spec()
    written = write_packet_templates(spec, meta)
    archived = archived_digests()
    selftest = run_self_checks(spec, archived)
    report = dict(
        source="Revision-specific inert bench review packet and validator self-test",
        physical_validation=False,
        physical_test_ready=False,
        packet_dir=str(PACKET_DIR),
        spec=asdict(spec),
        area_summary=dict(
            circle_area_nm2=spec.circle_area_m2 * 1e18,
            active_area_floor_nm2=spec.active_area_floor_m2 * 1e18,
            remaining_area_ceiling_nm2=spec.remaining_area_ceiling_m2 * 1e18,
        ),
        benchmark_context=meta,
        template_files={str(p): rp.file_sha256(p) for p in written},
        self_checks=selftest,
    )
    s.r.m.temporal.save(
        "packet69",
        report,
        [
            Path(__file__),
            Path(rp.__file__),
            Path(preflight44.__file__),
            *[r.root / name for name in ANCHOR_FILES],
            *written,
        ],
    )
    passed = sum(selftest["checks"].values())
    total = len(selftest["checks"])
    print(f"packet69: {passed}/{total} validator self-checks passed (physical_test_ready=False)")
    return 0 if selftest["all_self_checks_passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review",
        type=Path,
        default=None,
        help="Validate a real bench dossier manifest.json against the locked revision.",
    )
    args = parser.parse_args()
    if args.review is None:
        return run()
    spec, _ = build_spec()
    result = rp.review_manifest(args.review, spec, archived_digests())
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
