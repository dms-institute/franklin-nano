"""Re-evaluate the fixed C33/34 command catalog on the C38 mean disk field."""

from pathlib import Path

import numpy as np
from franklin_bio import conductance_trace as solver
from franklin_bio import neuron

from . import geometry38 as g

r, c = g.r, g.c
MODEL = r.m.ROOT / "geometry38.json"
SOURCE = r.m.ROOT / "traces39.json"


def cases(t, beam):
    # Recover the original two command streams and apply the disk mixing once.
    transfer = c.f.pm.mixing(beam) @ np.linalg.inv(c.f.pm.mixing(t.beam()))
    for gain, site, mode, cmd in r.prev.tr.commands(t):
        yield gain, site, mode, np.maximum(0, transfer @ cmd)
    for gain, ports, cmd in r.sim.tr.commands(t):
        if len(ports) != 1:
            yield (
                gain,
                ports[0] if ports else 0,
                "close" if ports else "quiet",
                np.maximum(0, transfer @ cmd),
            )


def solve(drive, area, dt, substeps):
    channel = c.ca.LightGatedChannel()
    fraction = channel.open_fraction(np.repeat(drive, 2 * substeps, axis=1), dt / (2 * substeps))
    density = channel.max_conductance_density_s_m2(c.CHANNELS_PER_SITE, area)
    v = solver.integrate(
        np.pad(fraction, ((0, 0), (1, 0))) * density, dt / substeps, channel.reversal_v
    )
    time = np.arange(v.shape[1]) * dt / substeps
    events = [neuron.upstroke_times(time * 1e3, x * 1e3) * 1e-3 for x in v]
    mean = ((v[:, 1:] + v[:, :-1]) / 2).reshape(len(v), -1, substeps).mean(axis=2)
    return events, mean


def run():
    model = c.r.audit(MODEL)
    b, t, intensity = r.sim.tr.design()
    catalog = list(cases(t, model["disk_beam"]))
    read = model["matched_read"] * intensity
    drive = np.vstack([cmd for _, _, _, cmd in catalog]) + read * c.READ_SPECTRAL_RATIO
    params = (drive, b.device.membrane_area_m2, t.exposure_s)
    rough, avg = solve(*params, 2)
    fine, voltage = solve(*params, 4)
    if list(map(len, rough)) != list(map(len, fine)):
        raise ArithmeticError("Crossings differ across time steps")
    error = float(np.max(abs(np.concatenate(rough) - np.concatenate(fine))))
    rows = []
    for i, (gain, site, mode, cmd) in enumerate(catalog):
        truth = [x.tolist() for x in fine[2 * i : 2 * i + 2]]
        target = site if mode == "same" else 1 - site
        overlap = bool(
            mode in ("same", "neighbor")
            and truth[site]
            and truth[site][0] >= 0.00325
            and cmd[target, int(truth[site][0] / t.exposure_s)] > 0
        )
        ports = (
            [] if mode == "quiet" else [site, 1 - site] if mode in ("neighbor", "close") else [site]
        )
        ok = all(len(truth[j]) == int(j in ports) for j in range(2))
        if mode == "close":
            ok = ok and r.sim.ordered(truth, ports)
        if mode in ("same", "neighbor"):
            ok = ok and overlap
        rows.append(
            dict(
                gain=gain,
                site=site,
                mode=mode,
                truth_s=truth,
                overlap=overlap,
                actuation_ok=ok,
                voltage_v=voltage[2 * i : 2 * i + 2].tolist(),
            )
        )
    report = dict(
        source="simulation",
        physical_test_ready=False,
        rows=rows,
        read_w_m2=read,
        dt_s=t.exposure_s,
        max_crossing_delta_s=error,
        max_mean_delta_v=float(abs(avg - voltage).max()),
    )
    r.m.temporal.save(
        "traces39",
        report,
        [
            MODEL,
            Path(__file__),
            *r.SOURCES,
            c.f.SOURCE,
            r.m.FIXTURE,
            r.m.BASE,
            r.m.PROFILES,
            *[Path(x.__file__) for x in (solver, neuron, c.ca, r.m)],
        ],
    )
    print(error, report["max_mean_delta_v"], len(rows), sum(x["actuation_ok"] for x in rows))


if __name__ == "__main__":
    run()
