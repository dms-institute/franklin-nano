"""Test local actuator occupancy on C62's frozen command catalog."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import copy_layout
from franklin_nano.simulation.optical_link import copy_response as cr

from .repeat61 import old, r, s


def solve(catalog, field, read_drive, t, area, n):
    channel = s.c.ca.LightGatedChannel()
    fractions = []
    for _, _, _, cmd in catalog:
        incident = cr.sources(field, cmd)
        for j in range(2):
            profile = field[j, :, j]
            fractions.append(
                cr.pooled(
                    channel,
                    field[j],
                    incident,
                    read_drive * profile / profile.mean(),
                    t.exposure_s,
                    2 * n,
                )
            )
    density = channel.max_conductance_density_s_m2(s.c.CHANNELS_PER_SITE, area)
    g = np.pad(fractions, ((0, 0), (1, 0))) * density
    v = s.tr.solver.integrate(g, t.exposure_s / n, channel.reversal_v)
    clock = np.arange(v.shape[1]) * t.exposure_s / n
    events = [s.tr.neuron.upstroke_times(clock * 1e3, x * 1e3) * 1e-3 for x in v]
    mean = ((v[:, 1:] + v[:, :-1]) / 2).reshape(len(v), -1, n).mean(axis=2)
    return events, mean


def run():
    path = r.root / "layout57.json"
    layout = s.c.r.audit(path)
    prior = r.root / "joint62.json"
    recorded = s.c.r.audit(prior)
    b, t, intensity = s.r.sim.tr.design()
    geo = s.c.r.audit(s.tr.MODEL)
    xy = copy_layout.lattice(layout["copies_per_site"]) * layout["pitch_m"]
    if len(xy) * layout["channels_per_copy"] != s.c.CHANNELS_PER_SITE:
        raise ValueError("Channel population mismatch")
    field = cr.fields(xy, layout["radius_m"], t)
    np.testing.assert_allclose(
        field, cr.fields(xy, layout["radius_m"], t, 16), rtol=1e-10, atol=1e-14
    )
    np.testing.assert_allclose(field.mean(1), s.c.f.pm.mixing(layout["beam"]), rtol=1e-12)
    catalog = list(s.tr.cases(t, np.array(layout["beam"]) * layout["command_multiplier"]))
    params = (
        catalog,
        field,
        geo["matched_read"] * intensity * s.c.READ_SPECTRAL_RATIO,
        t,
        b.device.membrane_area_m2,
    )
    coarse, _ = solve(*params, 2)
    events, v = solve(*params, 4)
    if list(map(len, coarse)) != list(map(len, events)):
        raise ArithmeticError("Unstable spike counts")
    err = max(abs(np.concatenate(coarse) - np.concatenate(events)), default=0.0)
    if err > 1e-6:
        raise ArithmeticError("Time grid unresolved")
    reference = {row["case"]: row for row in recorded["rows"] if row["group"] == "simulated"}
    rows = []
    shifts = []
    for i, (gain, site, mode, _cmd) in enumerate(catalog):
        ref = reference[i]
        if (gain, site, mode) != (ref["gain"], ref["site"], ref["mode"]):
            raise ValueError("Changed catalog")
        pair = slice(i * 2, i * 2 + 2)
        truth = [a.tolist() for a in events[pair]]
        for a, before in zip(truth, ref["truth_s"], strict=True):
            if len(a) == len(before):
                shifts.extend(float(x - y) for x, y in zip(a, before, strict=True))
        rows.append(
            dict(
                gain=gain,
                site=site,
                mode=mode,
                truth_s=truth,
                previous_s=ref["truth_s"],
                actuated=old.actuated(truth, mode, site),
                voltage_v=v[pair].tolist(),
            )
        )
    report = dict(
        source="Local deterministic channel occupancy, shared voltage per site",
        physical_test_ready=False,
        rows=rows,
        events=sum(map(len, events)),
        actuated=sum(row["actuated"] for row in rows),
        center_range=[float(field[0, :, 0].min()), float(field[0, :, 0].max())],
        max_step_error_s=float(err),
        matched_events=len(shifts),
        shifts_over_25us=sum(abs(x) > 25e-6 for x in shifts),
        max_shift_s=max(map(abs, shifts), default=None),
    )
    s.r.m.temporal.save(
        "local63",
        report,
        [
            Path(__file__),
            path,
            prior,
            s.tr.MODEL,
            Path(cr.__file__),
            Path(copy_layout.__file__),
            Path(s.tr.__file__),
            Path(old.__file__),
            Path(s.c.ca.__file__),
            Path(s.tr.solver.__file__),
        ],
    )
    print({k: v for k, v in report.items() if k not in ("rows", "source_sha256")})


if __name__ == "__main__":
    run()
