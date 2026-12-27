"""Archive the published Circulatronics/SWED benchmark vs Franklin's locked model (Candidate 77).

Reads audited layout57, coupled72, and pprc74 reports and writes
runs/bci_duplex/circulatronics77.json (+ .sha256).

Benchmark comparison only: franklin_physical_validation remains False and
circulatronics_replaces_franklin_spec remains False.
"""

from __future__ import annotations

from pathlib import Path

from franklin_nano.simulation.optical_link import circulatronics as circ

from .local63 import r, s


def run() -> int:
    root = r.root
    paths = [root / "layout57.json", root / "coupled72.json", root / "pprc74.json"]
    layout, coupled, pprc = map(s.c.r.audit, paths)
    row32 = next(row for row in coupled["sweep"] if int(row["channels_per_copy"]) == 32)
    dual_xor = float(pprc["dual_view_85pct"]["modes"]["integrated"]["adaptive_mean"])

    report = circ.compare_with_franklin(
        franklin_copy_diameter_m=float(layout["radius_m"]) * 2.0,
        franklin_copies_per_site=int(layout["copies_per_site"]),
        franklin_site_spacing_m=5.0e-6,
        franklin_pair_gap_mid_s=50.0e-6,
        franklin_frame_period_s=10.0e-6,
        franklin_channels_per_copy=32,
        franklin_coupled_strict_pass=int(row32["paired_strict_pass"]),
        franklin_coupled_total=int(row32["paired_total"]),
        franklin_pprc_dual_view_xor=dual_xor,
    )
    gr = report["gap_ratios"]
    dv = report["derived"]
    print(
        f"circulatronics77: SWED 10um x 200nm ({dv['swed_projected_area_um2']:.1f} um^2, "
        f"{dv['swed_incident_peak_power_nw']:.0f} nW peak @ 792 nm, "
        f"{dv['swed_incident_pulse_energy_nj']:.1f} nJ/10ms pulse) | "
        f"gaps: diam={gr['device_diameter_swed_over_franklin_copy']:.0f}x "
        f"area/copy={gr['device_area_swed_over_franklin_copy']:.0f}x "
        f"area/site={gr['device_area_swed_over_franklin_site_sum']:.1f}x "
        f"space={gr['spatial_precision_swed_over_franklin_spacing']:.0f}x "
        f"pulse/gap={gr['pulse_width_swed_over_franklin_pair_gap']:.0f}x",
        flush=True,
    )
    s.r.m.temporal.save(
        "circulatronics77",
        report,
        [*paths, Path(__file__), Path(circ.__file__)],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
