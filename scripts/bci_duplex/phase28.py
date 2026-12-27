"""Noisy phase-offset receiver replay using Candidate 24's dispatch log."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import phase_receiver as rx

from . import overlap24 as o
from .overlap24 import f, m, membrane_bins, neuron, r, rc_trace


def replay(rows, starts, n, b, t, z, peak):
    dt = t.exposure_s
    hi, lo = t.beam()
    amps = z["command_intercepted_w"][0] * b.device.photocurrent_responsivity_a_w
    drives = []
    pulses = []
    currents = []
    for row in rows:
        tag = f.sim.marker.pattern(1, n + 2, row["seed"])[0, 0, :, : n + 1]
        drive = np.where(tag, hi, lo)
        beam = np.zeros_like(drive)
        for port, start in zip(row["sent"], starts, strict=True):
            if port >= 0:
                k = o.bins(start, dt)
                beam[:, k : k + o.bins(m.PULSE, dt)] = t.beam()[:: 1 if port == 0 else -1, None]
        current = drive / hi * peak * row["read_responsivity_a_w"] + beam * amps / hi
        state, _ = rc_trace.trace(current, dt, z["tau_s"])
        currents.append(state * b.device.membrane_coupling_fraction / b.device.membrane_area_m2)
        drives.append(drive)
        pulses.append(beam)
    v, means = membrane_bins.response(np.concatenate(currents), dt, z["tau_s"])
    ms = np.arange(n) * dt * 1000
    for i, row in enumerate(rows):
        pair = slice(2 * i, 2 * i + 2)
        for trace, expected in zip(v[pair, :n], row["spikes_s"], strict=True):
            np.testing.assert_allclose(
                neuron.upstroke_times(ms, trace * 1000) * 1e-3, expected, atol=1e-10, rtol=0
            )
        yield means[pair], drives[i], pulses[i]


def match(calls, spikes):
    # One-to-one, same site, no credit for calls preceding the true crossing.
    delays = []
    false = missed = 0
    for actual, events in zip(calls, spikes, strict=True):
        j = 0
        for call in actual:
            while j < len(events) and call >= events[j] + r.PERIOD:
                missed += 1
                j += 1
            if j < len(events) and events[j] <= call:
                delays.append(call - events[j])
                j += 1
            else:
                false += 1
        missed += len(events) - j
    return delays, false, missed


def run():
    paths = [
        m.ROOT / name
        for name in ("overlap24.json", "recovery23.json", "preflight23.json", "shutter27.json")
    ]
    data, prior, plan, clock = map(r.audit, paths)
    spec = r.audit(f.SOURCE)
    b, _ = m.design()
    t = m.duplex.Tile(**spec["tile"])
    z = m.optics(b, t)
    dt = t.exposure_s
    size = o.bins(clock["gate_s"], dt)
    starts = prior["starts_s"][: len(data["ports"])]
    n = o.bins((len(starts) + 1) * r.PERIOD, dt)
    n += (-n) % 10
    slope = m.duplex.contrast(np.full((1, 100), 0.035), b.device, t)[0, -1] / 0.1
    pump = b.device.excitation_rate(
        b.values["pulse_irradiance_w_m2"],
        b.values["reporter_pulse_cross_section_m2"],
        b.values["pulse_wavelength_m"],
    )
    shift = b.values["drift_rms_m"]
    left, right = [
        m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=d)["direct_e"]
        for d in (shift, -shift)
    ]
    mix = np.array([left, right[::-1]]).T
    cal = f.pm.mixing(z["direct_e"])
    rows = data["rows"]
    traces = replay(rows, starts, n, b, t, z, plan["read_peak_at_actuator_w"])
    results = []
    sliding = []
    for idx, (mean, drive, pulse) in enumerate(traces):
        row = rows[idx]
        total = drive + pulse * pump / z["absorptions_per_reporter_s"]
        survival = np.exp(
            -np.cumsum(total, axis=1)
            * z["absorptions_per_reporter_s"]
            * dt
            * b.values["reporter_bleach_yield"]
        )
        light = mix @ ((1 + m.duplex.contrast(mean, b.device, t)) * total * survival)
        truth = mean[:, :n].reshape(2, -1, size).mean(-1)
        for phase in (0.0, 0.25, 0.5, 0.75):
            # Draw fresh shot noise AFTER integration. Both decoders see identical frames.
            rng = np.random.default_rng(row["seed"])
            expected = rx.exposures(light, phase)
            if phase == 0:
                expected = expected[:, 1:]
            raw = rng.poisson(expected + t.background_e)
            counts = np.minimum(raw, t.well_e) + rng.normal(0, t.read_noise_e, raw.shape)
            clip = raw >= t.well_e
            if phase == 0:
                counts = np.pad(counts, ((0, 0), (1, 0)), constant_values=t.background_e)
                clip = np.pad(clip, ((0, 0), (1, 0)))
            rolling = rx.decode(
                counts,
                clip,
                rx.exposures(drive, phase),
                cal,
                t.background_e,
                slope,
                size,
                True,
                sliding=True,
            )
            ends = (np.arange(rolling.shape[1]) + size + phase) * dt
            for lag in (1, size):
                timed = rx.crossings(rolling, ends, lag)
                matched, extra, lost = match(timed, row["spikes_s"])
                sliding.append(
                    dict(
                        case=idx,
                        phase=phase,
                        lag=lag,
                        calls_s=timed,
                        delays_s=matched,
                        false_calls=extra,
                        missed=lost,
                        within_gate=sum(x <= clock["gate_s"] for x in matched),
                    )
                )
            for delayed in [True] if phase == 0 else [False, True]:
                est = rx.decode(
                    counts,
                    clip,
                    rx.exposures(drive, phase),
                    cal,
                    t.background_e,
                    slope,
                    size,
                    delayed,
                )
                rmse = float(np.sqrt(np.mean((est - truth) ** 2)))
                offset = dt * (phase if delayed else phase - 1)
                calls = [[s + offset for s in side] for side in r.crossings(est, 2)]
                if phase == 0:
                    np.testing.assert_allclose(rmse, row["drift_rmse_v"], rtol=1e-10, atol=0)
                    assert calls == row["drift_calls_s"]
                delays, false, missed = match(calls, row["spikes_s"])
                results.append(
                    dict(
                        case=idx,
                        control=row["control"],
                        seed=row["seed"],
                        phase=phase,
                        delayed=delayed,
                        available_relative_to_gate_end_s=offset,
                        rmse_v=rmse,
                        clipped=int(clip.sum()),
                        calls_s=calls,
                        delays_s=delays,
                        false_calls=false,
                        missed=missed,
                        within_gate=sum(x <= clock["gate_s"] for x in delays),
                    )
                )
    m.temporal.save(
        "phase28",
        dict(
            candidate="28",
            physical_test_ready=False,
            source="simulation",
            scope="Two-site fast detector, known phase and beam pattern, no processing delay",
            gate_s=clock["gate_s"],
            bin_s=dt,
            gates_per_site=n // size,
            rows=results,
            sliding=sliding,
        ),
        [
            Path(__file__),
            *[
                Path(x.__file__)
                for x in (
                    rx,
                    o,
                    r,
                    f,
                    m,
                    m.duplex,
                    f.pm,
                    rc_trace,
                    membrane_bins,
                    neuron,
                    f.sim.marker,
                    m.temporal,
                )
            ],
            *paths,
            f.SOURCE,
        ],
    )
    print(len(results), "receiver replays")


if __name__ == "__main__":
    run()
