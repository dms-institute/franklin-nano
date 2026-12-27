"""Generate simultaneous two-site numerical records for the C32 architecture."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from franklin_bio import neuron

from . import candidate32 as c

m = c.m
SOURCE = m.ROOT / "traces33.json"


def design():
    b, _ = m.design()
    t = replace(
        m.duplex.Tile(**c.r.audit(c.f.SOURCE)["tile"]), memory_fraction=0.2, response_s=c.RESPONSE_S
    )
    z = m.optics(b, t)
    intensity = z["read_power_intercepted_w"] / (z["units"] * z["unit_projected_area_m2"])
    return b, t, float(intensity)


def commands(t):
    """Reuse C32 timing, include mirrored commands and a dark command control."""
    dt = t.exposure_s
    n = round(0.016 / dt)
    start = round(0.002 / dt)
    length = round(c.COMMAND_PULSE_S / dt)
    gap = round(50e-6 / dt)
    beam = t.beam()
    for gain in (0.9, 0.95, 1.0, 1.05, 1.1):
        for ports in ((0,), (1,), (0, 1), (1, 0), ()):
            if not ports and gain != 1:
                continue
            cmd = np.zeros((2, n))
            for i, port in enumerate(ports):
                k = start + i * gap
                cmd[:, k : k + length] += (
                    c.COMMAND_IRRADIANCE_W_M2 * gain * np.roll(beam, port)[:, None]
                )
            yield gain, ports, cmd


def run():
    b, t, intensity = design()
    dt = t.exposure_s
    cases = list(commands(t))
    read = c.READ_MULT * t.beam()[0] * intensity
    drive = np.vstack([cmd for _, _, cmd in cases]) + read * c.READ_SPECTRAL_RATIO
    ms, mv, _ = c._simulate_hh_with_channels(
        c.ca.LightGatedChannel(), drive, c.CHANNELS_PER_SITE, b.device.membrane_area_m2, dt
    )
    n = drive.shape[1]
    if len(ms) != n * 2 or not np.allclose(ms * 1e-3, np.arange(n * 2) * dt / 2):
        raise ValueError("Unexpected Bio time axis")
    rows = []
    for i, (gain, ports, _) in enumerate(cases):
        traces = mv[2 * i : 2 * i + 2]
        truth = [(neuron.upstroke_times(ms, v) * 1e-3).tolist() for v in traces]
        rows.append(
            dict(
                gain=gain,
                ports=list(ports),
                truth_s=truth,
                voltage_v=(traces.reshape(2, n, 2).mean(axis=2) * 1e-3).tolist(),
            )
        )
    m.temporal.save(
        "traces33",
        dict(
            source="simulation",
            physical_test_ready=False,
            read_w_m2=float(read),
            dt_s=dt,
            rows=rows,
        ),
        [
            Path(__file__),
            c.f.SOURCE,
            m.BASE,
            m.PROFILES,
            m.FIXTURE,
            *[Path(mod.__file__) for mod in (c, neuron, c.ca, m, m.duplex)],
        ],
    )
    print(len(rows), "records")


if __name__ == "__main__":
    run()
