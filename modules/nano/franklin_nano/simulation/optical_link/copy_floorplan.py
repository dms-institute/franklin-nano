"""Deterministic 200 nm copy physical area floorplan and SVG drawing generator.

Partitions the 31,415.9 nm^2 projected 200 nm circle into non-overlapping
structural, dielectric, routing, active sensing/stimulation, and optional
on-copy optical storage zones, verified against review_packet.check_area_budget.

Design geometry only: physical_validation and physical_test_ready remain False.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from . import review_packet as rp

COPY_DIAMETER_NM = 200.0
COPY_RADIUS_NM = COPY_DIAMETER_NM / 2.0
PITCH_NM = 249.96131246815955
REPORTERS_PER_COPY = 2048
REPORTER_AREA_NM2 = 4.0
CHANNEL_AREA_NM2 = 20.0


@dataclass(frozen=True)
class FloorplanSpec:
    """Explicit radial/sectoral area allocation inside one 200 nm copy circle."""

    channels_per_copy: int = 16
    storage_mode: str = "bench_attenuated_split"
    insulation_wall_nm: float = 8.0
    support_wall_nm: float = 8.0
    routing_area_nm2: float = 3600.0
    on_copy_storage_area_nm2: float = 4200.0

    def compute(self) -> dict[str, Any]:
        """Compute exact areas (nm^2 and m^2), radial rings, and packet69 budget check."""
        if self.storage_mode not in rp.STORAGE_MODES:
            raise ValueError(f"Unsupported storage_mode: {self.storage_mode}")
        if self.channels_per_copy <= 0:
            raise ValueError("channels_per_copy must be positive")
        if self.insulation_wall_nm <= 0 or self.support_wall_nm <= 0:
            raise ValueError("Radial wall thicknesses must be positive")

        r_outer = COPY_RADIUS_NM
        r_ins_in = r_outer - self.insulation_wall_nm
        r_sup_in = r_ins_in - self.support_wall_nm
        if r_sup_in <= 0:
            raise ValueError("Outer walls exceed copy radius")

        circle_nm2 = math.pi * r_outer * r_outer
        insulation_nm2 = math.pi * (r_outer * r_outer - r_ins_in * r_ins_in)
        support_nm2 = math.pi * (r_ins_in * r_ins_in - r_sup_in * r_sup_in)
        core_nm2 = math.pi * r_sup_in * r_sup_in

        reporter_nm2 = REPORTERS_PER_COPY * REPORTER_AREA_NM2
        channel_nm2 = self.channels_per_copy * CHANNEL_AREA_NM2
        active_nm2 = reporter_nm2 + channel_nm2
        storage_nm2 = (
            self.on_copy_storage_area_nm2 if self.storage_mode == "on_copy_storage" else 0.0
        )
        routing_nm2 = self.routing_area_nm2

        core_used_nm2 = active_nm2 + routing_nm2 + storage_nm2
        margin_nm2 = core_nm2 - core_used_nm2
        total_allocated_nm2 = insulation_nm2 + support_nm2 + core_used_nm2

        # Inner concentric equivalent radii for drawing
        r_active = math.sqrt(active_nm2 / math.pi)
        r_routing = math.sqrt((active_nm2 + routing_nm2) / math.pi)
        r_storage = math.sqrt((active_nm2 + routing_nm2 + storage_nm2) / math.pi)

        scale = 1e-18  # nm^2 -> m^2
        budget_check = rp.check_area_budget(
            copy_diameter_m=COPY_DIAMETER_NM * 1e-9,
            active_area_m2=active_nm2 * scale,
            support_area_m2=support_nm2 * scale,
            routing_area_m2=routing_nm2 * scale,
            storage_area_m2=storage_nm2 * scale,
            insulation_area_m2=insulation_nm2 * scale,
            active_floor_m2=active_nm2 * scale,
            storage_mode=self.storage_mode,
        )

        edge_gap_nm = PITCH_NM - COPY_DIAMETER_NM
        return dict(
            physical_validation=False,
            physical_test_ready=False,
            design_only=True,
            channels_per_copy=self.channels_per_copy,
            reporters_per_copy=REPORTERS_PER_COPY,
            storage_mode=self.storage_mode,
            copy_diameter_nm=COPY_DIAMETER_NM,
            pitch_nm=PITCH_NM,
            edge_to_edge_gap_nm=edge_gap_nm,
            radial_clearance_nm=edge_gap_nm / 2.0,
            circle_area_nm2=circle_nm2,
            areas_nm2=dict(
                active_reporters=reporter_nm2,
                active_channels=channel_nm2,
                active_total=active_nm2,
                routing=routing_nm2,
                storage=storage_nm2,
                support=support_nm2,
                insulation=insulation_nm2,
                unallocated_margin=margin_nm2,
                total_allocated=total_allocated_nm2,
            ),
            areas_m2=dict(
                active_area_m2=active_nm2 * scale,
                support_area_m2=support_nm2 * scale,
                routing_area_m2=routing_nm2 * scale,
                storage_area_m2=storage_nm2 * scale,
                insulation_area_m2=insulation_nm2 * scale,
                unallocated_margin_m2=margin_nm2 * scale,
            ),
            fractions=dict(
                active=active_nm2 / circle_nm2,
                routing=routing_nm2 / circle_nm2,
                storage=storage_nm2 / circle_nm2,
                support=support_nm2 / circle_nm2,
                insulation=insulation_nm2 / circle_nm2,
                margin=margin_nm2 / circle_nm2,
                allocated=total_allocated_nm2 / circle_nm2,
            ),
            radii_nm=dict(
                outer=r_outer,
                insulation_inner=r_ins_in,
                support_inner=r_sup_in,
                storage_outer=r_storage,
                routing_outer=r_routing,
                active_outer=r_active,
            ),
            core_fits=margin_nm2 >= 0.0,
            packet69_budget_check=budget_check,
        )


def render_floorplan_svg(floorplan: dict[str, Any]) -> str:
    """Render a scaled SVG engineering drawing for a computed 200 nm copy floorplan."""
    rad = floorplan["radii_nm"]
    areas = floorplan["areas_nm2"]
    fracs = floorplan["fractions"]
    cx, cy = 220.0, 220.0
    px_per_nm = 1.6  # 100 nm radius -> 160 px

    def rpx(nm: float) -> float:
        return nm * px_per_nm

    ch = floorplan["channels_per_copy"]
    rep = floorplan["reporters_per_copy"]
    mode = floorplan["storage_mode"]
    pitch_r = rpx(floorplan["pitch_nm"] / 2.0)
    r_out = rpx(rad["outer"])
    r_ins = rpx(rad["insulation_inner"])
    r_sup = rpx(rad["support_inner"])
    r_rt = rpx(rad["routing_outer"])
    r_act = rpx(rad["active_outer"])
    budget_label = "PASS (model)" if floorplan["packet69_budget_check"]["fits"] else "FAIL"

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 440" '
        'width="760" height="440" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">',
        '  <rect width="760" height="440" fill="#ffffff" />',
        f'  <text x="20" y="28" font-size="14" font-weight="bold" fill="#111827">'
        f"BCI Nanobot 200 nm Copy Floorplan ({ch} ch/copy, {mode})</text>",
        '  <text x="20" y="46" font-size="11" fill="#b91c1c">'
        "MODEL GEOMETRY ONLY — PHYSICAL VALIDATION: FALSE — NOT A FABRICATED ARTICLE</text>",
        f'  <circle cx="{cx}" cy="{cy}" r="{pitch_r:.2f}" fill="none" '
        'stroke="#9ca3af" stroke-dasharray="5,4" stroke-width="1.2" />',
        f'  <circle cx="{cx}" cy="{cy}" r="{r_out:.2f}" '
        'fill="#cbd5e1" stroke="#334155" stroke-width="1.8" />',
        f'  <circle cx="{cx}" cy="{cy}" r="{r_ins:.2f}" '
        'fill="#bfdbfe" stroke="#1d4ed8" stroke-width="1.5" />',
        f'  <circle cx="{cx}" cy="{cy}" r="{r_sup:.2f}" '
        'fill="#f8fafc" stroke="#64748b" stroke-width="1.2" />',
    ]
    if areas["storage"] > 0:
        r_st = rpx(rad["storage_outer"])
        lines.append(
            f'  <circle cx="{cx}" cy="{cy}" r="{r_st:.2f}" '
            'fill="#fde68a" stroke="#b45309" stroke-width="1.5" />'
        )
    lines.extend(
        [
            f'  <circle cx="{cx}" cy="{cy}" r="{r_rt:.2f}" '
            'fill="#ddd6fe" stroke="#6d28d9" stroke-width="1.5" />',
            f'  <circle cx="{cx}" cy="{cy}" r="{r_act:.2f}" '
            'fill="#bbf7d0" stroke="#15803d" stroke-width="1.8" />',
            f'  <line x1="{cx - r_out}" y1="{cy}" x2="{cx + r_out}" y2="{cy}" '
            'stroke="#0f172a" stroke-width="0.8" stroke-dasharray="3,3" />',
            f'  <text x="{cx - 38}" y="{cy - 6}" font-size="11" fill="#0f172a">'
            "Ø 200.0 nm</text>",
            f'  <text x="{cx - 72}" y="{cy + pitch_r + 16:.1f}" font-size="10" fill="#4b5563">'
            "Lattice pitch 249.96 nm (gap 49.96 nm)</text>",
            '  <g transform="translate(430, 82)" font-size="11" fill="#111827">',
            '    <text x="0" y="0" font-size="12" font-weight="bold">'
            "Per-Copy Area Budget (31,415.9 nm²)</text>",
            '    <rect x="0" y="16" width="14" height="14" fill="#bbf7d0" stroke="#15803d" />',
            f'    <text x="22" y="27">Active ({rep} rep + {ch} ch): '
            f'{areas["active_total"]:,.1f} nm² ({fracs["active"]*100:.1f}%)</text>',
            '    <rect x="0" y="40" width="14" height="14" fill="#ddd6fe" stroke="#6d28d9" />',
            f'    <text x="22" y="51">Routing / bus: '
            f'{areas["routing"]:,.1f} nm² ({fracs["routing"]*100:.1f}%)</text>',
            '    <rect x="0" y="64" width="14" height="14" fill="#fde68a" stroke="#b45309" />',
            f'    <text x="22" y="75">On-copy storage: '
            f'{areas["storage"]:,.1f} nm² ({fracs["storage"]*100:.1f}%)</text>',
            '    <rect x="0" y="88" width="14" height="14" fill="#bfdbfe" stroke="#1d4ed8" />',
            f'    <text x="22" y="99">Support ring (8 nm): '
            f'{areas["support"]:,.1f} nm² ({fracs["support"]*100:.1f}%)</text>',
            '    <rect x="0" y="112" width="14" height="14" fill="#cbd5e1" stroke="#334155" />',
            f'    <text x="22" y="123">Insulation rim (8 nm): '
            f'{areas["insulation"]:,.1f} nm² ({fracs["insulation"]*100:.1f}%)</text>',
            '    <rect x="0" y="136" width="14" height="14" fill="#f8fafc" stroke="#64748b" />',
            f'    <text x="22" y="147">Unallocated margin: '
            f'{areas["unallocated_margin"]:,.1f} nm² ({fracs["margin"]*100:.1f}%)</text>',
            '    <line x1="0" y1="164" x2="310" y2="164" stroke="#cbd5e1" />',
            f'    <text x="0" y="182" font-weight="bold">Allocated: '
            f'{areas["total_allocated"]:,.1f} nm² ({fracs["allocated"]*100:.1f}%)</text>',
            f'    <text x="0" y="200">packet69 budget check: {budget_label}</text>',
            f'    <text x="0" y="218">Core radial clearance: '
            f'r = {rad["support_inner"]:.1f} nm</text>',
            '    <text x="0" y="236">Sites: 2 x 250 copies (5.0 µm spacing)</text>',
            "  </g>",
            "</svg>",
            "",
        ]
    )
    return "\n".join(lines)
