"""Audit the circular patch assumption without altering archived Bio traces."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import microscope
from franklin_nano.simulation.optical_link import planar_patch as pp

from . import monitor37 as mon

r = mon.r
c = r.c


def run():
    b, t, _ = r.sim.tr.design()
    radius = c.PATCH_DIAMETER_M / 2
    z = r.m.optics(b, t)
    drift = b.values["drift_rms_m"]
    d = np.linalg.norm(t.positions(), axis=1)
    reference = t.beam()
    beam, capture = pp.patch_optics(b.scope, t, radius)
    coarse, low = pp.patch_optics(b.scope, t, radius, order=16, step_m=40e-9)
    cross_error = float(np.max(np.abs(capture - low)))
    if cross_error > 5e-4 or not np.allclose(beam, coarse, atol=1e-8):
        raise ArithmeticError("Unresolved optical quadrature")
    incident = z["direct_per_bin"] * z["detection_fraction"]
    _, weighted = pp.patch_optics(b.scope, t, radius, gaussian_read=True)
    _, weighted_low = pp.patch_optics(
        b.scope, t, radius, order=16, step_m=40e-9, gaussian_read=True
    )
    if np.max(abs(weighted - weighted_low)) > 5e-4:
        raise ArithmeticError("Unresolved weighted collection")
    old = []
    spatial = []
    new = []
    for shift in (drift, -drift):
        old.append(
            r.m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=shift)[
                "direct_e"
            ]
        )
        spatial.append(
            pp.patch_optics(b.scope, t, radius, drift_m=shift, gaussian_read=True)[1] * incident
        )
        new.append(pp.patch_optics(b.scope, t, radius, drift_m=shift)[1] * incident)
    unmix = np.linalg.inv(np.array([old[0], old[1][::-1]]).T)
    gains = np.array([beam[0] / reference[0], 1.0])
    kit, ref, model = mon.frozen()
    # Optical-only stress test. Preserve the reference timing and pickup to isolate collection.
    summary = {}
    disk_ref = dict(
        ref, mixing=c.f.pm.mixing(weighted * incident).tolist(), read=ref["read"] * gains[0]
    )
    for name, factor, geometry, decoder in (
        ("disk_legacy", gains[0], spatial, ref),
        ("disk_matched", gains[0], spatial, disk_ref),
        ("fixed_mean", 1.0, new, ref),
    ):
        transform = np.array([geometry[0], geometry[1][::-1]]).T @ unmix
        trials = []
        for i in model["held_rows"]:
            row = ref["rows"][i]
            signal = transform @ kit["signal_e"][i] * factor
            pickup = kit["pickup"][i]
            if signal.min() < -1e-6:
                raise ValueError("Negative signal")
            mean = ref["background_e"] + ref["leak_e"] * pickup + signal
            rng = np.random.default_rng([380000, i])
            blank = np.full((2, 2, 256), ref["background_e"])
            blank[1] += ref["leak_e"]
            blanks = mon.noisy(rng, blank, ref["noise_e"], ref["well_e"])
            counts = mon.noisy(rng, mean, ref["noise_e"], ref["well_e"])
            try:
                calls = mon.t.calibrated(
                    counts,
                    pickup,
                    blanks,
                    decoder,
                    kit["end_s"][i],
                    model["threshold_v"],
                    mon.t.LATENCY,
                )
            except ValueError as exc:
                if str(exc) != "Preamble outside receiver range":
                    raise
                trials.append(dict(group=mon.t.group(row), rejected=True, clean=False))
            else:
                trials.append(
                    dict(group=mon.t.group(row), rejected=False, **mon.t.check(row, calls))
                )
        summary[name] = {
            key: dict(
                n=len(items),
                rejected=sum(x["rejected"] for x in items),
                clean=sum(x["clean"] for x in items),
            )
            for key in ("flat", "single", "same", "neighbor", "close")
            if (items := [v for v in trials if v["group"] == key])
        }
    report = dict(
        source="simulation",
        physical_test_ready=False,
        seed=380000,
        disk_radius_m=radius,
        old_grid_corners_m=float(d.max()),
        centers_outside=int((d > radius).sum()),
        spherical_units_crossing_boundary=int((d + z["unit_diameter_m"] / 2 > radius).sum()),
        total_units=t.units,
        legacy_beam=reference.tolist(),
        disk_beam=beam.tolist(),
        legacy_capture=z["image_fractions"],
        disk_capture=capture.tolist(),
        weighted_capture=weighted.tolist(),
        matched_mixing=disk_ref["mixing"],
        matched_read=float(disk_ref["read"]),
        capture_error=cross_error,
        optical_scale=float(gains[0]),
        summary=summary,
        integrated_replay_validated=False,
        missing=[
            "joint material calibration",
            "planar actuation trace",
            "physical receiver capture",
            "integrated geometry including memory",
            "thermal validation",
        ],
    )
    r.m.temporal.save(
        "geometry38",
        report,
        [
            *r.SOURCES,
            Path(__file__),
            Path(pp.__file__),
            Path(microscope.__file__),
            Path(mon.__file__),
            Path(mon.t.__file__),
            mon.BASE,
        ],
    )
    print({k: v for k, v in report.items() if k != "source_sha256"})


if __name__ == "__main__":
    run()
