"""Lab commissioning checklist auditor and packet69 dossier builder.

Audits physical bill-of-materials (bom.csv) and fixture calibration (fixture.csv)
tables against the 8 required BOM roles and 11 fixture channels from Candidate 69,
computes SHA-256 digests for physical dossier files, and builds a manifest.json
ready for review_packet.validate_packet and bench_gate.evaluate_bench_run.

Refuses to mark any BOM row or fixture channel verified when required fields are
blank or status != 'verified'. Never fabricates measurements or sets
physical_validation=True.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import review_packet as rp


def _parse_csv_line(line: str) -> list[str]:
    """Parse a single RFC-4180 CSV line without external imports."""
    fields: list[str] = []
    cur: list[str] = []
    in_quotes = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and line[i + 1] == '"':
                    cur.append('"')
                    i += 2
                    continue
                in_quotes = False
            else:
                cur.append(ch)
        else:
            if ch == '"':
                in_quotes = True
            elif ch == ",":
                fields.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    fields.append("".join(cur))
    return fields


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    """Read a headered CSV file into a list of dictionaries."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return []
    header = _parse_csv_line(lines[0])
    rows: list[dict[str, str]] = []
    for raw in lines[1:]:
        vals = _parse_csv_line(raw)
        rows.append(
            {
                header[idx]: (vals[idx] if idx < len(vals) else "")
                for idx in range(len(header))
            }
        )
    return rows

REQUIRED_BOM_ROLES: tuple[str, ...] = (
    "sensing",
    "stimulation",
    "optical_storage_split",
    "interface_and_support",
    "dual_view_receiver",
    "matched_reference_path",
    "output_monitor",
    "temperature_and_clock",
)

REQUIRED_FIXTURE_CHANNELS: tuple[str, ...] = (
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

BOM_REQUIRED_FIELDS: tuple[str, ...] = (
    "part_id",
    "revision",
    "supplier",
    "lot",
    "physical_quantity",
    "compatibility_record",
)

FIXTURE_REQUIRED_FIELDS: tuple[str, ...] = (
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
)


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_float(value: Any) -> float | None:
    if not _nonempty(value):
        return None
    try:
        num = float(str(value).strip())
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def audit_bom_csv(path: Path) -> dict[str, Any]:
    """Audit a physical BOM CSV against the 8 required Candidate 69 roles."""
    if not path.is_file():
        return dict(
            valid=False,
            verified_count=0,
            required_count=len(REQUIRED_BOM_ROLES),
            missing_roles=list(REQUIRED_BOM_ROLES),
            unverified_roles=list(REQUIRED_BOM_ROLES),
            errors=[f"BOM file does not exist: {path}"],
        )

    rows = _read_csv_dicts(path)

    by_role: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    for row in rows:
        role = (row.get("role") or "").strip()
        if not role:
            errors.append("BOM row has empty role")
            continue
        if role in by_role:
            errors.append(f"Duplicate BOM role: {role}")
            continue
        by_role[role] = row

    missing_roles = [r for r in REQUIRED_BOM_ROLES if r not in by_role]
    unverified_roles: list[str] = []
    verified_roles: list[str] = []
    for role in REQUIRED_BOM_ROLES:
        row = by_role.get(role)
        if row is None:
            unverified_roles.append(role)
            errors.append(f"Missing BOM role: {role}")
            continue
        status = (row.get("status") or "").strip().lower()
        missing_fields = [f for f in BOM_REQUIRED_FIELDS if not _nonempty(row.get(f))]
        if status != "verified" or missing_fields:
            unverified_roles.append(role)
            detail = []
            if status != "verified":
                detail.append(f"status={status or 'empty'}")
            if missing_fields:
                detail.append(f"missing={','.join(missing_fields)}")
            errors.append(f"BOM role '{role}' unverified ({'; '.join(detail)})")
        else:
            verified_roles.append(role)

    return dict(
        valid=not errors and len(verified_roles) == len(REQUIRED_BOM_ROLES),
        verified_count=len(verified_roles),
        required_count=len(REQUIRED_BOM_ROLES),
        verified_roles=verified_roles,
        missing_roles=missing_roles,
        unverified_roles=unverified_roles,
        errors=errors,
    )


def audit_fixture_csv(path: Path) -> dict[str, Any]:
    """Audit a fixture calibration CSV against all 11 Candidate 69 channels."""
    if not path.is_file():
        return dict(
            valid=False,
            verified_count=0,
            required_count=len(REQUIRED_FIXTURE_CHANNELS),
            missing_channels=list(REQUIRED_FIXTURE_CHANNELS),
            unverified_channels=list(REQUIRED_FIXTURE_CHANNELS),
            errors=[f"Fixture calibration file does not exist: {path}"],
        )

    rows = _read_csv_dicts(path)

    by_ch: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    for row in rows:
        ch = (row.get("channel") or "").strip()
        if not ch:
            errors.append("Fixture row has empty channel")
            continue
        if ch in by_ch:
            errors.append(f"Duplicate fixture channel: {ch}")
            continue
        by_ch[ch] = row

    missing_channels = [c for c in REQUIRED_FIXTURE_CHANNELS if c not in by_ch]
    unverified_channels: list[str] = []
    verified_channels: list[str] = []
    max_time_bound_us: float | None = None

    for ch in REQUIRED_FIXTURE_CHANNELS:
        row = by_ch.get(ch)
        if row is None:
            unverified_channels.append(ch)
            errors.append(f"Missing fixture channel: {ch}")
            continue
        status = (row.get("status") or "").strip().lower()
        missing_fields = [f for f in FIXTURE_REQUIRED_FIELDS if not _nonempty(row.get(f))]
        rmin = _parse_float(row.get("range_min"))
        rmax = _parse_float(row.get("range_max"))
        unc = _parse_float(row.get("uncertainty"))
        tbound = _parse_float(row.get("relative_time_bound_us"))

        bad_numeric: list[str] = []
        if rmin is None or rmax is None or rmax <= rmin:
            bad_numeric.append("range_min/range_max")
        if unc is None or unc < 0.0:
            bad_numeric.append("uncertainty")
        if tbound is None or tbound < 0.0:
            bad_numeric.append("relative_time_bound_us")

        if status != "verified" or missing_fields or bad_numeric:
            unverified_channels.append(ch)
            detail = []
            if status != "verified":
                detail.append(f"status={status or 'empty'}")
            if missing_fields:
                detail.append(f"missing={','.join(missing_fields)}")
            if bad_numeric:
                detail.append(f"invalid_numeric={','.join(bad_numeric)}")
            errors.append(f"Fixture channel '{ch}' unverified ({'; '.join(detail)})")
        else:
            verified_channels.append(ch)
            assert tbound is not None
            if max_time_bound_us is None:
                max_time_bound_us = tbound
            else:
                max_time_bound_us = max(max_time_bound_us, tbound)

    return dict(
        valid=not errors and len(verified_channels) == len(REQUIRED_FIXTURE_CHANNELS),
        verified_count=len(verified_channels),
        required_count=len(REQUIRED_FIXTURE_CHANNELS),
        verified_channels=verified_channels,
        missing_channels=missing_channels,
        unverified_channels=unverified_channels,
        max_relative_time_bound_us=max_time_bound_us,
        errors=errors,
    )


def build_manifest_from_files(
    *,
    spec: rp.PacketSpec,
    article_revision: str,
    groups: list[dict[str, Any]],
    copy_budget: dict[str, Any],
    optical_split: dict[str, Any],
    document_paths: dict[str, Path],
    base_dir: Path,
) -> dict[str, Any]:
    """Assemble a packet69-compliant manifest dictionary with live SHA-256 digests."""
    all_ids: list[str] = []
    for g in groups:
        all_ids.extend(g.get("article_ids", []))
    storage_mode = str(optical_split.get("storage_mode", ""))
    functions = ["sensing", "stimulation"]
    if storage_mode == "on_copy_storage":
        functions.append("optical_storage")

    documents: dict[str, Any] = {}
    for role in rp.DOCUMENT_ROLES:
        path = document_paths.get(role)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Missing dossier file for role '{role}': {path}")
        try:
            rel = str(path.resolve().relative_to(base_dir.resolve()))
        except ValueError:
            rel = str(path.resolve())
        documents[role] = dict(
            path=rel,
            sha256=rp.file_sha256(path),
            revision=article_revision,
            article_ids=list(all_ids),
            functions=list(functions),
        )

    return dict(
        schema="bci_review_packet_v2",
        revision_anchor_sha256=dict(spec.revision_anchor_sha256),
        article_revision=article_revision,
        groups=groups,
        copy_budget=copy_budget,
        optical_split=optical_split,
        documents=documents,
    )


def audit_commissioning_directory(
    dossier_dir: Path,
    *,
    spec: rp.PacketSpec,
    manifest_name: str = "manifest.json",
    bom_name: str = "bom.csv",
    fixture_name: str = "fixture.csv",
    forbidden_digests: set[str] | None = None,
) -> dict[str, Any]:
    """Run combined BOM, fixture calibration, and packet69 manifest audit on a lab directory."""
    bom = audit_bom_csv(dossier_dir / bom_name)
    fixture = audit_fixture_csv(dossier_dir / fixture_name)
    manifest_path = dossier_dir / manifest_name
    if manifest_path.is_file():
        packet = rp.review_manifest(
            manifest_path,
            spec,
            forbidden_digests if forbidden_digests is not None else set(),
        )
    else:
        packet = dict(
            ready=False,
            physical_validation=False,
            errors=[f"Manifest file does not exist: {manifest_path}"],
        )

    all_ready = bool(bom["valid"] and fixture["valid"] and packet["ready"])
    return dict(
        commissioning_preflight_pass=all_ready,
        physical_validation=False,
        physical_test_ready=False,
        bom_audit=bom,
        fixture_audit=fixture,
        packet_audit=packet,
    )
