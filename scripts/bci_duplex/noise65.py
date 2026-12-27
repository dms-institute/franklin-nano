"""Replay individual channel switching through the two-site Bio solver."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import channel_noise as noise

from .local63 import copy_layout, cr, old, r, s

SEED = 650000
TRIALS = 8


def integrate(counts, t, area, stride):
    channel = s.c.ca.LightGatedChannel()
    density = channel.max_conductance_density_s_m2(1, area)
    steps = 4 // stride
    v = s.tr.solver.integrate(
        counts[:, ::stride] * density, t.exposure_s / steps, channel.reversal_v
    )
    clock = np.arange(v.shape[1]) * t.exposure_s / steps
    truth = [s.tr.neuron.upstroke_times(clock * 1e3, x * 1e3).tolist() for x in v]
    events = [[t * 1e-3 for t in row] for row in truth]
    mean = ((v[:, 1:] + v[:, :-1]) / 2).reshape(len(v), -1, steps).mean(axis=2)
    return events, mean


def run():
    root = r.root
    paths = [root / "layout57.json", root / "local63.json", s.tr.MODEL]
    layout, baseline, geo = map(s.c.r.audit, paths)
    b, t, intensity = s.r.sim.tr.design()
    xy = copy_layout.lattice(layout["copies_per_site"]) * layout["pitch_m"]
    field = cr.fields(xy, layout["radius_m"], t)
    per = layout["channels_per_copy"]
    if per * len(xy) != s.c.CHANNELS_PER_SITE:
        raise ValueError("Channel population mismatch")
    catalog = list(s.tr.cases(t, np.array(layout["beam"]) * layout["command_multiplier"]))
    read = geo["matched_read"] * intensity * s.c.READ_SPECTRAL_RATIO
    channel = s.c.ca.LightGatedChannel()
    counts = np.empty((len(catalog) * TRIALS * 2, 8 * catalog[0][-1].shape[1] + 1), np.int32)
    for i, (_, _, _, cmd) in enumerate(catalog):
        beams = cr.sources(field, cmd)
        for j in range(2):
            profile = field[j, :, j]
            for rep in range(TRIALS):
                rng = np.random.default_rng([SEED, i, rep, j])
                counts[2 * (i * TRIALS + rep) + j] = noise.counts(
                    rng,
                    channel,
                    field[j],
                    beams,
                    read * profile / profile.mean(),
                    per,
                    t.exposure_s,
                    8,
                )
    area = b.device.membrane_area_m2
    coarse, _ = integrate(counts, t, area, 2)
    events, v = integrate(counts, t, area, 1)
    if list(map(len, events)) != list(map(len, coarse)):
        raise ArithmeticError("Spike counts depend on grid")
    errors = [
        abs(a - b) for x, y in zip(events, coarse, strict=True) for a, b in zip(x, y, strict=True)
    ]
    rows = []
    shifts = []
    for i, ((gain, site, mode, _), ref) in enumerate(zip(catalog, baseline["rows"], strict=True)):
        if (gain, site, mode) != (ref["gain"], ref["site"], ref["mode"]):
            raise ValueError("Changed command catalog")
        for rep in range(TRIALS):
            idx = 2 * (i * TRIALS + rep)
            truth = events[idx : idx + 2]
            for current, expected in zip(truth, ref["truth_s"], strict=True):
                if len(current) == len(expected) == 1:
                    shifts.append(current[0] - expected[0])
            rows.append(
                dict(
                    case=i,
                    trial=rep,
                    mode=mode,
                    site=site,
                    gain=gain,
                    truth_s=truth,
                    actuated=old.actuated(truth, mode, site),
                )
            )
    path = root / "noise65.npz"
    np.savez_compressed(
        path, voltage_v=v.reshape(len(rows), 2, -1), open_count=counts.reshape(len(rows), 2, -1)
    )
    report = dict(
        source="Simulated independent two-state channel trajectories",
        physical_test_ready=False,
        seed=SEED,
        trials=TRIALS,
        records=len(rows),
        actuated=sum(x["actuated"] for x in rows),
        events=sum(map(len, events)),
        matched_events=len(shifts),
        shifts_over_25us=sum(abs(x) > 25e-6 for x in shifts),
        max_step_error_s=max(errors),
        median_abs_shift_s=float(np.median(np.abs(shifts))),
        rows=rows,
    )
    s.r.m.temporal.save(
        "noise65",
        report,
        [
            *paths,
            path,
            Path(__file__),
            Path(noise.__file__),
            Path(cr.__file__),
            Path(s.c.ca.__file__),
            Path(old.__file__),
            Path(s.tr.__file__),
            Path(s.tr.solver.__file__),
            Path(s.tr.neuron.__file__),
        ],
    )
    print({k: v for k, v in report.items() if k not in ("rows", "source_sha256")})


if __name__ == "__main__":
    run()
