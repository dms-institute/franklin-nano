"""Replay recorded simulated requests through Franklin Bio and Nano. Offline only."""

import argparse
import json
from pathlib import Path

import numpy as np
from franklin_bio import neuron

from . import marked22 as sim
from .prompt21 import c, j, m, pm

SOURCE = m.ROOT / "marked22.json"
RAW = m.ROOT / "marked22_synthetic.npz"


def traces(b, t, ports, *, sham=False):
    period = j.CLOCK["period_s"]
    # Four two-bin routing windows precede the rising edge.
    start = j.CLOCK["slots_s"]["dummy_high"][0] + 8 * (4 - 1) * c.DT
    on = (start + np.arange(len(ports)) * period) * 1e3
    off = on + 1e3 * m.PULSE
    weights = np.array(
        [t.beam()[::-1] if p == 1 else t.beam() if p == 0 else [0.0, 0.0] for p in ports]
    )

    def current(ms):
        if sham:
            return np.zeros(2)
        return (
            t.units
            * t.actuator_fraction
            * (
                np.array(
                    [
                        b.device.current_density(
                            ms, diameter_m=b.values["particle_diameter_m"], on_ms=a, off_ms=d
                        )
                        for a, d in zip(on, off, strict=True)
                    ]
                )
                @ weights
            )
        )

    ms, v = neuron.membrane_batch(
        current,
        2,
        duration_ms=period * (len(ports) + 1) * 1000,
        sample_us=1.0,
        edge_ms=np.sort(np.r_[on, off]),
        max_step_ms=0.01,
    )
    pulse = weights.T @ ((ms >= on[:, None]) & (ms < off[:, None]))
    return ms, v, pulse, on / 1000


def read(b, t, z, v, pulse, seed):
    # Use five measured bins per estimate, retain partial-cycle tails across commands.
    n = v.shape[1] // 50 * 50

    def bins(x):
        return x[:, :n].reshape(2, -1, 10).mean(-1)

    rng = np.random.default_rng(seed)
    tags = sim.marker.pattern(1, n // 10, seed)[0, 0]
    power = t.beam()
    drive = power[0] * tags + power[1] * (1 - tags)
    pump = b.device.excitation_rate(
        b.values["pulse_irradiance_w_m2"],
        b.values["reporter_pulse_cross_section_m2"],
        b.values["pulse_wavelength_m"],
    )
    extra = bins(pulse) * pump / z["absorptions_per_reporter_s"]
    brightness = 1 + m.duplex.contrast(bins(v) / 1000, b.device, t)
    survival = np.exp(
        -np.cumsum(drive + extra, axis=1)
        * z["absorptions_per_reporter_s"]
        * c.DT
        * b.values["reporter_bleach_yield"]
    )
    counts, clip = pm.observe(brightness * (drive + extra) * survival, t, z, rng)
    # Optimistic model inversion. No access to voltage or command trace for decoding.
    corrected = np.linalg.solve(pm.mixing(z["direct_e"]), counts - t.background_e)

    def total(x):
        return x.reshape(2, -1, 5).sum(-1)

    slope = m.duplex.contrast(np.full((1, 100), 0.035), b.device, t)[0, -1] / 0.1
    estimate = -0.065 + (total(corrected) / total(drive) - 1) / slope
    truth = total(bins(v)) / 5000
    return estimate, truth, int(clip.sum())


def run():
    data = json.loads(SOURCE.read_text())
    if m.pc.digest(SOURCE) != SOURCE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Changed replay")
    for name, h in data["source_sha256"].items():
        if m.pc.digest(Path(name)) != h:
            raise ValueError(f"Changed source {name}")
    b, _ = m.design()
    t = m.duplex.Tile(**data["tile"])
    z = m.optics(b, t)
    with np.load(RAW, allow_pickle=False) as raw:
        review = sim.capture.assess(
            raw, sim.SEEDS[0], data["reference_c"], data["noise_c"], marked=True
        )
        if not review["review_candidate"]:
            raise ValueError("Failed input recording")
        ports = raw["sent_port"][c.CAL : c.CAL + 5]
    rows = []
    out = m.ROOT / "feedback22.csv"
    columns = []
    for sham in (False, True):
        ms, v, pulse, starts = traces(b, t, ports, sham=sham)
        spikes = [(neuron.upstroke_times(ms, a) * 1e-3).tolist() for a in v]
        # Assign spikes to the most recent request, with a full interval after the last one.
        responses = [
            sum(a <= s < a + j.CLOCK["period_s"] for s in spikes[port])
            for a, port in zip(starts.tolist(), ports, strict=True)
        ]
        for seed in (221000, 221100, 221200):
            est, truth, clip = read(b, t, z, v, pulse, seed)
            rows.append(
                dict(
                    sham=sham,
                    seed=seed,
                    clipped=clip,
                    upstrokes_s=spikes,
                    target_spikes_per_request=responses,
                    min_v=(v.min(1) / 1000).tolist(),
                    max_v=(v.max(1) / 1000).tolist(),
                    rmse_v=float(np.sqrt(((est - truth) ** 2).mean())),
                    samples=truth.shape[1],
                )
            )
            if seed == 221000:
                columns.extend([*truth, *est])
    np.savetxt(
        out,
        np.column_stack([np.arange(len(columns[0])) * 5 * c.DT, *columns]),
        delimiter=",",
        header="start_s,left_v,right_v,left_est_v,right_est_v,sham_left_v,sham_right_v,sham_left_est_v,sham_right_est_v",
        comments="",
    )
    m.temporal.save(
        "feedback22",
        dict(
            candidate="22",
            source="simulation",
            physical_test_ready=False,
            scope="Two independent virtual membranes, uncalibrated proxy, optimistic fast detector",
            sent_ports=ports.tolist(),
            command_starts_s=starts.tolist(),
            sample_period_s=5 * c.DT,
            rows=rows,
        ),
        [
            Path(__file__),
            Path(neuron.__file__),
            Path(sim.__file__),
            RAW,
            SOURCE,
            out,
            Path(m.duplex.__file__),
            Path(pm.__file__),
        ],
    )
    print(ports, rows[0], rows[3])


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
