"""Overlap challenge on the unchanged C33 numerical model."""

from pathlib import Path

import numpy as np

from . import traces33 as tr

c, m = tr.c, tr.m
SOURCE = m.ROOT / "traces34.json"


def commands(t):
    """Add an identical delayed command on either site. No circular shift."""
    offset = round(0.00125 / t.exposure_s)
    for gain, ports, base in tr.commands(t):
        if len(ports) != 1:
            continue
        for mode in ("single", "same", "neighbor"):
            cmd = base.copy()
            if mode != "single":
                delayed = base if mode == "same" else base[::-1]
                cmd[:, offset:] += delayed[:, :-offset]
            yield gain, ports[0], mode, cmd


def run():
    b, t, intensity = tr.design()
    dt = t.exposure_s
    cases = list(commands(t))
    read = c.READ_MULT * t.beam()[0] * intensity
    drive = np.vstack([cmd for _, _, _, cmd in cases]) + read * c.READ_SPECTRAL_RATIO
    ms, mv, _ = c._simulate_hh_with_channels(
        c.ca.LightGatedChannel(), drive, c.CHANNELS_PER_SITE, b.device.membrane_area_m2, dt
    )
    n = drive.shape[1]
    if not np.allclose(ms * 1e-3, np.arange(n * 2) * dt / 2):
        raise ValueError("Bio clock mismatch")
    rows = []
    for i, (gain, site, mode, _) in enumerate(cases):
        traces = mv[2 * i : 2 * i + 2]
        truth = [(tr.neuron.upstroke_times(ms, v) * 1e-3).tolist() for v in traces]
        rows.append(
            dict(
                gain=gain,
                site=site,
                mode=mode,
                truth_s=truth,
                voltage_v=(traces.reshape(2, n, 2).mean(axis=2) * 1e-3).tolist(),
            )
        )
    m.temporal.save(
        "traces34",
        dict(
            source="simulation",
            physical_test_ready=False,
            dt_s=dt,
            read_w_m2=float(read),
            rows=rows,
        ),
        [
            Path(__file__),
            c.f.SOURCE,
            m.BASE,
            m.PROFILES,
            m.FIXTURE,
            *[Path(x.__file__) for x in (tr, c, tr.neuron, c.ca, m, m.duplex)],
        ],
    )
    print(len(rows), "records")


if __name__ == "__main__":
    run()
