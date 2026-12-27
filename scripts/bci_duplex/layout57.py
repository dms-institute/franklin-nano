"""Check conditional copy layout against the archived disk and Bio traces."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import copy_layout as layout

from . import inventory45 as inv
from .preflight44 import digest

sim = inv.sim
m = sim.r.m


def run():
    path = m.ROOT / "inventory45.json"
    ledger = sim.c.r.audit(path)
    geom = sim.c.r.audit(sim.tr.MODEL)
    if digest(m.BASE) != m.BASE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Changed envelope")
    legacy = json.loads(m.BASE.read_bytes())
    b, t, intensity = sim.r.sim.tr.design()
    for key, value in inv.reconcile(t, m.optics(b, t)).items():
        if ledger[key] != value:
            raise ValueError(f"Stale inventory {key}")
    r = legacy["budget"]["unit_diameter_m"] / 2
    pitch = legacy["tile"]["pitch_m"]
    radius = ledger["diameter_m"] / 2
    optical = ledger["optical_equivalent"]
    n, sensors, channels = layout.partition(optical["reporters"], ledger["channels"], t.units)
    unit = layout.lattice(n)
    balanced = radius / (np.linalg.norm(unit, axis=1).max() + 0.5)
    side = math.isqrt(t.units)
    if side**2 != t.units:
        raise ValueError("Expected a square reference tile")
    axis = (np.arange(side) - (side - 1) / 2) * pitch
    square = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    report = dict(
        source="conditional planar projection",
        physical_test_ready=False,
        original_units=t.units,
        original_square=layout.clearance(square, r, radius),
        copies_per_site=n,
        reporters_per_copy=sensors,
        channels_per_copy=channels,
        radius_m=r,
        partial_fraction=(optical["reporter_area_m2"] + ledger["channel_area_m2"])
        / (n * math.pi * r * r),
        legacy_pitch=layout.clearance(unit * pitch, r, radius),
        pitch_m=float(balanced),
        disk_beam=geom["disk_beam"],
    )
    xy = unit * balanced
    report["balanced"] = layout.clearance(xy, r, radius)
    if report["balanced"]["margin_m"] < 0 or report["partial_fraction"] > 1:
        raise ValueError("No fit for selected layout")
    beam = layout.illumination(xy, r, t, 16)
    err = float(np.max(abs(beam - layout.illumination(xy, r, t, 8))))
    if err > 1e-10:
        raise ArithmeticError("Unresolved beam")
    report.update(
        beam=beam.tolist(),
        quadrature_error=err,
        relative_change=(beam / geom["disk_beam"] - 1).tolist(),
    )

    # Preserve the archived uniform read term to isolate command geometry.
    def replay(field):
        catalog = list(sim.tr.cases(t, field))
        drive = (
            np.vstack([cmd for _, _, _, cmd in catalog])
            + geom["matched_read"] * intensity * sim.c.READ_SPECTRAL_RATIO
        )
        return sim.tr.solve(drive, b.device.membrane_area_m2, t.exposure_s, 4)

    old, v0 = replay(geom["disk_beam"])

    def compare(field):
        new, v1 = replay(field)
        shifts = [
            float(abs(x - y))
            for a, b in zip(old, new, strict=True)
            if len(a) == len(b)
            for x, y in zip(a, b, strict=True)
        ]
        return dict(
            traces=len(old),
            events_before=sum(map(len, old)),
            events_after=sum(map(len, new)),
            traces_with_changed_count=sum(len(a) != len(b) for a, b in zip(old, new, strict=True)),
            max_voltage_difference_v=float(abs(v1 - v0).max()),
            max_equal_count_shift_s=max(shifts, default=None),
            shifts_over_25us=sum(x > 25e-6 for x in shifts),
        )

    gain = float(geom["disk_beam"][0] / beam[0])
    report.update(
        unadjusted=compare(beam), command_multiplier=gain, matched_center=compare(beam * gain)
    )
    out = m.ROOT / "layout57.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["site", "copy", "x_m", "y_m", "radius_m", "reporters", "channels"])
        for group, offset in zip("AB", [0, t.spacing_m], strict=True):
            for i, (x, y) in enumerate(xy):
                writer.writerow([group, i, x + offset, y, r, sensors, channels])
    m.temporal.save(
        "layout57",
        report,
        [
            Path(__file__),
            Path(layout.__file__),
            Path(inv.__file__),
            Path(__file__).with_name("preflight44.py"),
            Path(sim.g.pp.__file__),
            Path(sim.tr.__file__),
            Path(sim.tr.solver.__file__),
            Path(m.temporal.__file__),
            m.BASE,
            path,
            sim.tr.MODEL,
            out,
        ],
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
