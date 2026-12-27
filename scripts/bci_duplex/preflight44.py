"""Check document identity for the first inert bench review. No device access."""

import argparse
import hashlib
import json
from pathlib import Path

ROLES = (
    "assembly_drawing",
    "bill_of_materials",
    "article_record",
    "fixture_calibration",
    "test_plan",
)
FUNCTIONS = {"sensing", "stimulation"}
MODEL = Path("runs/bci_duplex/candidate39.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def template():
    return dict(
        model_sha256=digest(MODEL),
        revision="",
        groups=[dict(group_id="", article_ids=[]) for _ in range(2)],
        documents={
            role: dict(path="", sha256="", revision="", article_ids=[], functions=[])
            for role in ROLES
        },
    )


def named(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def archived_digests():
    """Identify unchanged simulation and checkout outputs even after renaming."""
    root = MODEL.parent
    values = {digest(MODEL)}
    for checksum in root.glob("*.sha256"):
        if checksum.is_file():
            values.update(
                line.split()[0] for line in checksum.read_text().splitlines() if line.strip()
            )
    values.update(digest(p) for p in Path("docs/bci-bench50").glob("*") if p.is_file())
    values.update(digest(p) for p in (root / "raw56").glob("*") if p.is_file())
    values.update(digest(p) for p in root.glob("*.csv") if p.is_file())
    blank = root / "article44.template.json"
    if blank.is_file():
        values.add(digest(blank))
    checkout = root / "checkout41" / "SHA256SUMS"
    if checkout.is_file():
        values.update(line.split()[0] for line in checkout.read_text().splitlines() if line.strip())
    return values


def review(path):
    content = path.read_bytes()
    data = json.loads(content)
    archived = archived_digests()
    base = path.resolve().parent
    errors = []
    if data.get("model_sha256") != digest(MODEL):
        errors.append("Wrong simulation revision")
    rev = data.get("revision")
    if not named(rev):
        errors.append("Missing article revision")
    groups = data.get("groups", [])
    sites = set()
    ids = set()
    for g in groups:
        site = g.get("group_id")
        copies = g.get("article_ids")
        if (
            not named(site)
            or site in sites
            or not isinstance(copies, list)
            or not copies
            or not all(named(x) for x in copies)
            or len(set(copies)) != len(copies)
            or ids.intersection(copies)
        ):
            errors.append("Provide distinct group IDs and disjoint, nonempty article lists")
            break
        sites.add(site)
        ids.update(copies)
    if len(sites) < 2:
        errors.append("Two identified groups required")
    for role in ROLES:
        doc = data.get("documents", {}).get(role, {})
        name = doc.get("path")
        if not named(name):
            errors.append(f"Missing {role}")
            continue
        file = (base / name).resolve()
        if (
            Path(name).is_absolute()
            or not file.is_relative_to(base)
            or not file.is_file()
            or file == path.resolve()
            or file.stat().st_size == 0
            or digest(file) != doc.get("sha256")
        ):
            errors.append(f"Invalid file or digest for {role}")
        elif doc["sha256"] in archived:
            errors.append(f"Archived simulation or checkout file supplied for {role}")
        if doc.get("revision") != rev:
            errors.append(f"Wrong revision for {role}")
        copies = doc.get("article_ids")
        if (
            not isinstance(copies, list)
            or not all(named(x) for x in copies)
            or len(copies) != len(ids)
            or set(copies) != ids
        ):
            errors.append(f"Article mismatch for {role}")
        functions = doc.get("functions")
        if (
            not isinstance(functions, list)
            or not all(named(x) for x in functions)
            or not FUNCTIONS.issubset(functions)
        ):
            errors.append(f"Missing sensing or stimulation coverage for {role}")
    return dict(
        manifest_sha256=hashlib.sha256(content).hexdigest(),
        document_links_consistent=not errors,
        errors=errors,
        physical_test_ready=False,
        physical_validation=False,
        decision="hold" if errors else "requires content review",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", type=Path)
    group.add_argument("--review", type=Path)
    args = p.parse_args()
    if args.template:
        with args.template.open("x") as stream:
            json.dump(template(), stream, indent=2)
        return 0
    report = review(args.review)
    print(json.dumps(report, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
