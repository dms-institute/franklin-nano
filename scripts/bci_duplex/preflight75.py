"""Check dated inert-bench evidence before human review. Never operates equipment."""

import argparse
import csv
import json
from datetime import date
from pathlib import Path

from .floorplan73 import ingest, p69, rp

TABLES = {"bill_of_materials": "bom.csv", "fixture_calibration": "fixture.csv"}


def local_file(root, name):
    if not isinstance(name, str) or not name.strip() or Path(name).is_absolute():
        raise ValueError("Expected a relative evidence file")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing, empty or external evidence file {name}")
    return path


def evidence(root, documents, when, blocked):
    errors, hashes, clocks = [], {}, set()
    for role, name in TABLES.items():
        path = local_file(root, name)
        digest = rp.file_sha256(path)
        doc = documents.get(role, {})
        if doc.get("sha256") != digest or doc.get("path") != name:
            errors.append(f"{role} must bind the audited {name}")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            header = reader.fieldnames or []
            if not header or len(header) != len(set(header)):
                raise ValueError(f"Invalid header in {name}")
            for i, row in enumerate(reader, 2):
                label = f"{name} row {i}"
                if None in row or None in row.values():
                    raise ValueError(f"Malformed {label}")
                if row.get("status", "").strip().lower() != "verified":
                    errors.append(f"{label} unverified")
                    continue
                if name == "fixture.csv":
                    clocks.add(row["clock_id"].strip())
                    try:
                        valid = (
                            date.fromisoformat(row["calibration_date"])
                            <= when
                            <= date.fromisoformat(row["valid_through"])
                        )
                    except ValueError:
                        valid = False
                    if not valid:
                        errors.append(f"{label} calibration invalid on {when}")
                    refs = ("certificate", "raw_reference")
                else:
                    refs = ("compatibility_record",)
                for key in refs:
                    link = row[key]
                    try:
                        target = local_file(root, link)
                        h = rp.file_sha256(target)
                        if h in blocked or target in {
                            (root / x).resolve() for x in (*TABLES.values(), "manifest.json")
                        }:
                            raise ValueError("Template, simulation or circular reference")
                        hashes[link] = h
                    except ValueError as exc:
                        errors.append(f"{label} {key} {exc}")
    if len(clocks) != 1 or "" in clocks:
        errors.append("One shared fixture clock required")
    return errors, hashes


def review(root, when):
    spec, _ = p69.build_spec()
    blocked = p69.archived_digests()
    report = dict(
        review_date=when.isoformat(),
        physical_validation=False,
        physical_test_ready=False,
        decision="hold",
        errors=[],
    )
    try:
        for name in TABLES.values():
            local_file(root, name)
        manifest = root / "manifest.json"
        if manifest.exists():
            local_file(root, "manifest.json")
        old = ingest.audit_commissioning_directory(root, spec=spec, forbidden_digests=blocked)
        for section in ("bom_audit", "fixture_audit", "packet_audit"):
            report["errors"].extend(old[section]["errors"])
        report["verified_roles"] = old["bom_audit"]["verified_count"]
        report["verified_channels"] = old["fixture_audit"]["verified_count"]
        docs = json.loads(manifest.read_bytes())["documents"] if manifest.is_file() else {}
        issues, hashes = evidence(root, docs, when, blocked)
        report["errors"].extend(issues)
        report["evidence_sha256"] = hashes
        if old["commissioning_preflight_pass"] and not report["errors"]:
            report["decision"] = "human review required"
    except (ValueError, KeyError, OSError, AttributeError, TypeError, csv.Error) as exc:
        report["errors"].append(str(exc))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--on", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    result = review(args.directory, args.on)
    print(json.dumps(result, indent=2))
    return 2 if result["decision"] == "hold" else 0


if __name__ == "__main__":
    raise SystemExit(main())
