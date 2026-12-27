"""Revision-specific bench review packet validation for two-site optical BCI assemblies.

Anchors physical bench dossiers to the audited simulation revision, verifying:
- exact simulation report digests (rejecting stale revisions such as Candidate 39),
- two distinct groups with the exact modeled copy count (e.g., 250 copies/group),
- per-copy projected area budget inside the modeled 200 nm circle,
- explicit optical split matching the modeled direct/storage photon budget,
- non-archived physical evidence files covering all required roles and functions.

Passing this preflight check only confirms document consistency before a bench run;
it never establishes physical_validation or device performance.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOCUMENT_ROLES: tuple[str, ...] = (
    "assembly_drawing",
    "bill_of_materials",
    "article_record",
    "fixture_calibration",
    "optical_split_record",
    "test_plan",
)
BASE_FUNCTIONS: frozenset[str] = frozenset({"sensing", "stimulation"})
STORAGE_MODES: frozenset[str] = frozenset({"on_copy_storage", "bench_attenuated_split"})


def file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _named(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _finite_nonneg(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(
        float(value)
    ) and float(value) >= 0.0


@dataclass(frozen=True)
class PacketSpec:
    """Simulation-anchored requirements for a physical review dossier."""

    revision_anchor_sha256: dict[str, str]
    groups_required: int = 2
    copies_per_group: int = 250
    copy_diameter_m: float = 200e-9
    pitch_m: float = 249.96131246815955e-9
    radial_clearance_m: float = 24.980656234079567e-9
    reporters_per_copy: int = 2048
    channels_per_copy: int = 16
    active_footprint_fraction: float = 0.27094537511964273
    direct_optical_fraction: float = 0.80
    storage_optical_fraction: float = 0.20
    site_spacing_m: float = 5.0e-6
    frame_period_s: float = 10e-6
    quiet_block_s: float = 0.1
    pair_gap_bounds_s: tuple[float, float] = (25e-6, 75e-6)

    @property
    def circle_area_m2(self) -> float:
        r = self.copy_diameter_m / 2.0
        return math.pi * r * r

    @property
    def active_area_floor_m2(self) -> float:
        return self.circle_area_m2 * self.active_footprint_fraction

    @property
    def remaining_area_ceiling_m2(self) -> float:
        return self.circle_area_m2 - self.active_area_floor_m2


def check_area_budget(
    *,
    copy_diameter_m: float,
    active_area_m2: float,
    support_area_m2: float,
    routing_area_m2: float,
    storage_area_m2: float,
    insulation_area_m2: float,
    active_floor_m2: float,
    storage_mode: str,
) -> dict[str, Any]:
    """Validate that allocated per-copy component areas fit inside one projected circle."""
    areas = {
        "active_area_m2": active_area_m2,
        "support_area_m2": support_area_m2,
        "routing_area_m2": routing_area_m2,
        "storage_area_m2": storage_area_m2,
        "insulation_area_m2": insulation_area_m2,
    }
    errors: list[str] = []
    if not _finite_nonneg(copy_diameter_m) or float(copy_diameter_m) <= 0.0:
        errors.append("Copy diameter must be finite and positive")
        return dict(fits=False, errors=errors)
    for name, val in areas.items():
        if not _finite_nonneg(val):
            errors.append(f"{name} must be finite and nonnegative")
    if errors:
        return dict(fits=False, errors=errors)

    r = float(copy_diameter_m) / 2.0
    circle_area = math.pi * r * r
    total = sum(float(v) for v in areas.values())
    remaining = circle_area - total

    if float(active_area_m2) + 1e-24 < active_floor_m2:
        errors.append(
            f"active_area_m2 ({active_area_m2:.3e}) is below modeled sensing+stim floor "
            f"({active_floor_m2:.3e})"
        )
    if storage_mode == "on_copy_storage" and float(storage_area_m2) <= 0.0:
        errors.append("on_copy_storage requires positive storage_area_m2 on each copy")
    if remaining < -1e-24:
        errors.append(
            f"Allocated per-copy area ({total:.3e} m^2) exceeds projected circle "
            f"({circle_area:.3e} m^2)"
        )
    return dict(
        circle_area_m2=circle_area,
        allocated_area_m2=total,
        remaining_area_m2=remaining,
        utilization_fraction=total / circle_area,
        fits=not errors,
        errors=errors,
    )


def check_optical_split(
    *,
    direct_fraction: float,
    storage_fraction: float,
    storage_mode: str,
    expected_direct: float = 0.80,
    expected_storage: float = 0.20,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify the physical bench dossier matches the simulated 80/20 optical split."""
    errors: list[str] = []
    if storage_mode not in STORAGE_MODES:
        errors.append(
            f"Unsupported storage_mode {storage_mode!r}; expected one of {sorted(STORAGE_MODES)}"
        )
    if not (_finite_nonneg(direct_fraction) and _finite_nonneg(storage_fraction)):
        errors.append("Optical split fractions must be finite and nonnegative")
        return dict(matches=False, errors=errors)

    d_frac = float(direct_fraction)
    s_frac = float(storage_fraction)
    if d_frac + s_frac > 1.0 + tol:
        errors.append("direct_fraction + storage_fraction exceeds 1.0")
    if abs(d_frac - expected_direct) > tol:
        errors.append(
            f"direct_fraction ({d_frac:.4f}) does not match simulated {expected_direct:.4f}"
        )
    if abs(s_frac - expected_storage) > tol:
        errors.append(
            f"storage_fraction ({s_frac:.4f}) does not match simulated {expected_storage:.4f}"
        )
    return dict(
        direct_fraction=d_frac,
        storage_fraction=s_frac,
        storage_mode=storage_mode,
        matches=not errors,
        errors=errors,
    )


def build_template(spec: PacketSpec) -> dict[str, Any]:
    """Build a blank, revision-anchored dossier manifest template."""
    return dict(
        schema="bci_review_packet_v2",
        revision_anchor_sha256=dict(spec.revision_anchor_sha256),
        article_revision="",
        groups=[
            dict(group_id="", copy_count=spec.copies_per_group, article_ids=[])
            for _ in range(spec.groups_required)
        ],
        copy_budget=dict(
            copy_diameter_m=spec.copy_diameter_m,
            reporters_per_copy=spec.reporters_per_copy,
            channels_per_copy=spec.channels_per_copy,
            active_area_m2=spec.active_area_floor_m2,
            support_area_m2=0.0,
            routing_area_m2=0.0,
            storage_area_m2=0.0,
            insulation_area_m2=0.0,
        ),
        optical_split=dict(
            direct_fraction=spec.direct_optical_fraction,
            storage_fraction=spec.storage_optical_fraction,
            storage_mode="",
        ),
        documents={
            role: dict(path="", sha256="", revision="", article_ids=[], functions=[])
            for role in DOCUMENT_ROLES
        },
    )


def review_manifest(
    manifest_path: Path,
    spec: PacketSpec,
    archived_digests: set[str],
) -> dict[str, Any]:
    """Audit a bench dossier manifest against the current simulation revision."""
    data = json.loads(manifest_path.read_bytes())
    base = manifest_path.resolve().parent
    errors: list[str] = []

    if data.get("schema") != "bci_review_packet_v2":
        errors.append("Wrong packet schema; expected 'bci_review_packet_v2'")

    anchors = data.get("revision_anchor_sha256")
    if not isinstance(anchors, dict) or anchors != spec.revision_anchor_sha256:
        errors.append("Simulation revision anchor mismatch")

    rev = data.get("article_revision")
    if not _named(rev):
        errors.append("Missing article_revision")

    # 1. Groups and exact 250-copy identity check.
    groups = data.get("groups")
    sites: set[str] = set()
    all_ids: set[str] = set()
    if not isinstance(groups, list) or len(groups) != spec.groups_required:
        errors.append(f"Exactly {spec.groups_required} identified groups required")
    else:
        for group in groups:
            if not isinstance(group, dict):
                errors.append("Invalid group entry")
                break
            site = group.get("group_id")
            count = group.get("copy_count")
            copies = group.get("article_ids")
            if not _named(site) or site in sites:
                errors.append("Provide distinct nonempty group_id values")
                break
            if count != spec.copies_per_group:
                errors.append(
                    f"Group {site!r} copy_count ({count}) != required {spec.copies_per_group}"
                )
            if (
                not isinstance(copies, list)
                or len(copies) != spec.copies_per_group
                or not all(_named(item) for item in copies)
                or len(set(copies)) != len(copies)
                or all_ids.intersection(copies)
            ):
                errors.append(
                    f"Group {site!r} must list {spec.copies_per_group} distinct, disjoint "
                    "nonempty article_ids"
                )
                break
            sites.add(site)
            all_ids.update(copies)

    # 2. Optical split check (80% direct / 20% storage).
    split_in = data.get("optical_split", {})
    if not isinstance(split_in, dict):
        split_in = {}
    storage_mode = str(split_in.get("storage_mode", ""))
    split_res = check_optical_split(
        direct_fraction=split_in.get("direct_fraction", -1.0),
        storage_fraction=split_in.get("storage_fraction", -1.0),
        storage_mode=storage_mode,
        expected_direct=spec.direct_optical_fraction,
        expected_storage=spec.storage_optical_fraction,
    )
    errors.extend(split_res["errors"])

    # 3. Per-copy projected area budget check inside 200 nm circle.
    budget_in = data.get("copy_budget", {})
    if not isinstance(budget_in, dict):
        budget_in = {}
    if budget_in.get("reporters_per_copy") != spec.reporters_per_copy:
        errors.append(
            f"reporters_per_copy ({budget_in.get('reporters_per_copy')}) != "
            f"{spec.reporters_per_copy}"
        )
    if budget_in.get("channels_per_copy") != spec.channels_per_copy:
        errors.append(
            f"channels_per_copy ({budget_in.get('channels_per_copy')}) != "
            f"{spec.channels_per_copy}"
        )
    diam = budget_in.get("copy_diameter_m", -1.0)
    if not _finite_nonneg(diam) or abs(float(diam) - spec.copy_diameter_m) > 1e-11:
        errors.append(
            f"copy_diameter_m ({diam}) does not match modeled {spec.copy_diameter_m:.3e}"
        )
    area_res = check_area_budget(
        copy_diameter_m=diam,
        active_area_m2=budget_in.get("active_area_m2", -1.0),
        support_area_m2=budget_in.get("support_area_m2", -1.0),
        routing_area_m2=budget_in.get("routing_area_m2", -1.0),
        storage_area_m2=budget_in.get("storage_area_m2", -1.0),
        insulation_area_m2=budget_in.get("insulation_area_m2", -1.0),
        active_floor_m2=spec.active_area_floor_m2,
        storage_mode=storage_mode,
    )
    errors.extend(area_res["errors"])

    # 4. Required physical dossier documents (non-archived, same revision & full copy IDs).
    required_functions = set(BASE_FUNCTIONS)
    if storage_mode == "on_copy_storage":
        required_functions.add("optical_storage")
    docs = data.get("documents", {})
    if not isinstance(docs, dict):
        docs = {}
    for role in DOCUMENT_ROLES:
        doc = docs.get(role)
        if not isinstance(doc, dict):
            errors.append(f"Missing {role}")
            continue
        name = doc.get("path")
        if not _named(name):
            errors.append(f"Missing {role}")
            continue
        file_path = (base / name).resolve()
        if (
            Path(name).is_absolute()
            or not file_path.is_relative_to(base)
            or not file_path.is_file()
            or file_path == manifest_path.resolve()
            or file_path.stat().st_size == 0
            or file_sha256(file_path) != doc.get("sha256")
        ):
            errors.append(f"Invalid file or digest for {role}")
        elif doc.get("sha256") in archived_digests:
            errors.append(f"Archived simulation or template file supplied for {role}")
        if doc.get("revision") != rev:
            errors.append(f"Wrong revision for {role}")
        copies = doc.get("article_ids")
        if (
            not isinstance(copies, list)
            or not all(_named(item) for item in copies)
            or len(copies) != len(all_ids)
            or set(copies) != all_ids
        ):
            errors.append(f"Article mismatch for {role}")
        funcs = doc.get("functions")
        if not isinstance(funcs, list) or not required_functions.issubset(set(funcs)):
            errors.append(f"Missing required functions for {role}")

    return dict(
        ready=not errors,
        physical_validation=False,
        errors=errors,
        groups=sorted(sites),
        total_copies=len(all_ids),
        area_budget=area_res,
        optical_split=split_res,
    )
