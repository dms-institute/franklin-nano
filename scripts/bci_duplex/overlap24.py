"""Simultaneous read pickup and virtual responses under a latched dummy interlock."""

import argparse
from pathlib import Path

import numpy as np
from franklin_bio import membrane_bins
from franklin_nano.simulation.optical_link import rc_trace

from . import recovery23 as r
from .prompt21 import bench
from .recovery23 import f, m, neuron

SEEDS = (240000, 240100, 240200)


def bins(seconds, dt):
    n = round(seconds / dt)
    if not np.isclose(seconds, n * dt, rtol=0, atol=1e-12):
        raise ValueError("Off-grid timing")
    return n


def dispatch_score(ports, sent, starts, events):
    """Count only dispatched responses and keep every out-of-window spike."""
    if (
        len(ports) != len(sent)
        or len(starts) != len(sent)
        or any(actual not in (-1, requested) for requested, actual in zip(ports, sent, strict=True))
    ):
        raise ValueError("Inconsistent dispatch log")
    hits, extra = r.score(sent, starts, events)
    outside = sum(not any(a <= s < a + r.PERIOD for a in starts) for side in events for s in side)
    return sum(hits), extra + outside


def displaced_read(b, t, z, mean, pulse, seed, mix):
    """Fixed receiver calibration with a displaced image on the actual detector."""
    rng = np.random.default_rng(seed)
    tags = f.sim.marker.pattern(1, mean.shape[1], seed)[0, 0]
    high, low = t.beam()
    drive = high * tags + low * (1 - tags)
    pump = b.device.excitation_rate(
        b.values["pulse_irradiance_w_m2"],
        b.values["reporter_pulse_cross_section_m2"],
        b.values["pulse_wavelength_m"],
    )
    total = drive + pulse * pump / z["absorptions_per_reporter_s"]
    survival = np.exp(
        -np.cumsum(total, axis=1)
        * z["absorptions_per_reporter_s"]
        * t.exposure_s
        * b.values["reporter_bleach_yield"]
    )
    expected = mix @ ((1 + m.duplex.contrast(mean, b.device, t)) * total * survival)
    raw = rng.poisson(expected + t.background_e)
    noisy = np.minimum(raw, t.well_e) + rng.normal(0, t.read_noise_e, raw.shape)
    calibrated = np.linalg.solve(f.pm.mixing(z["direct_e"]), noisy - t.background_e)
    slope = m.duplex.contrast(np.full((1, 100), 0.035), b.device, t)[0, -1] / 0.1
    ratio = calibrated.reshape(2, -1, 5).sum(-1) / drive.reshape(2, -1, 5).sum(-1)
    return -0.065 + (ratio - 1) / slope, int((raw >= t.well_e).sum())


def simulate():
    spec = r.audit(f.SOURCE)
    base = r.audit(r.BASE)
    prior = r.audit(m.ROOT / "recovery23.json")
    pickup = r.audit(m.ROOT / "pickup23.json")
    article = r.audit(m.ROOT / "preflight23.json")
    b, _ = m.design()
    t = m.duplex.Tile(**spec["tile"])
    z = m.optics(b, t)
    dt = t.exposure_s
    tau = z["tau_s"]
    ports = r.schedule(base["sent_ports"], 3)
    n = bins((len(ports) + 1) * r.PERIOD, dt)
    n += (-n) % 10  # Complete both five-bin estimates and two-bin light pairs.
    on = np.array([bins(start, dt) for start in prior["starts_s"][: len(ports)]])
    duration = bins(m.PULSE, dt)
    gate = bins(m.pc.GATE_S, dt)
    if on[-1] + duration + gate > n or np.any(np.diff(on) < duration + gate):
        raise ValueError("Overlapping feedback windows")
    high, low = t.beam()
    read_w = article["read_peak_at_actuator_w"]
    command_a = z["command_intercepted_w"][0] * b.device.photocurrent_responsivity_a_w
    limit = pickup["sufficient_abs_responsivity_below_a_w"]
    equal = article["read_responsivity_for_equal_initial_current_a_w"]
    gains = (0.0, limit / 2, -limit / 2, limit, -limit, 2 * limit, -2 * limit, equal, -equal)
    rows = []
    inputs = []
    pulses = []
    for seed in SEEDS:
        tag = f.sim.marker.pattern(1, n, seed)[0, 0]
        light = read_w * np.where(tag, 1.0, low / high)
        noise = np.random.default_rng(seed + 1).normal(0, spec["noise_c"], (len(ports), 2, 2))
        for gain in gains:
            for control in (False, True):
                beam = np.zeros_like(light)
                current = light * gain
                latched = False
                sent = []
                faults = []
                # Carry the capacitor state through idle slots and both edges.
                _, read_q = rc_trace.trace(current, dt, tau)
                for k, (port, a) in enumerate(zip(ports, on, strict=True)):
                    send = port >= 0 and not control and not latched
                    sent.append(port if send else -1)
                    if send:
                        beam[:, a : a + duration] = t.beam()[:: 1 if port == 0 else -1, None]
                    _, command_q = rc_trace.trace(beam * command_a / high, dt, tau)
                    edges = np.stack(
                        [
                            (read_q[:, i : i + gate] + command_q[:, i : i + gate]).sum(1)
                            for i in (a, a + duration)
                        ],
                        1,
                    )
                    active, uncertain = bench.measure(
                        (edges + noise[k])[None], spec["reference_c"], spec["noise_c"]
                    )
                    if uncertain.any() or not np.array_equal(active[0], np.arange(2) == sent[-1]):
                        faults.append(k)
                        latched = True
                start, _ = rc_trace.trace(current + beam * command_a / high, dt, tau)
                inputs.append(
                    start * b.device.membrane_coupling_fraction / b.device.membrane_area_m2
                )
                pulses.append(beam)
                rows.append(
                    dict(
                        seed=seed,
                        read_responsivity_a_w=gain,
                        control=control,
                        sent=sent,
                        fault_slots=faults,
                    )
                )
    x = np.concatenate(inputs)
    v, mean = membrane_bins.response(x, dt, tau)
    coarse, _ = membrane_bins.response(x, dt, tau, substeps=1)
    ms = np.arange(n) * dt * 1e3
    shift = b.values["drift_rms_m"]
    left, right = [
        m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=d)["direct_e"]
        for d in (shift, -shift)
    ]
    mix = np.array([left, right[::-1]]).T
    for i, row in enumerate(rows):
        pair = slice(2 * i, 2 * i + 2)
        spikes = [(neuron.upstroke_times(ms, a * 1e3) * 1e-3).tolist() for a in v[pair]]
        hits, extra = dispatch_score(ports, row["sent"], on * dt, spikes)
        # Use the exact same illumination code to decode the noisy response.
        est, truth, clip = f.read(
            b,
            t,
            z,
            np.repeat(mean[pair] * 1000, 10, axis=1),
            np.repeat(pulses[i], 10, axis=1),
            row["seed"],
        )
        detected = r.crossings(est, 2)
        drifted, dc = displaced_read(b, t, z, mean[pair], pulses[i], row["seed"], mix)
        calls = r.crossings(drifted, 2)
        recovered, false_calls = dispatch_score(ports, row["sent"], on * dt, calls)
        row.update(
            drift_m=shift,
            drift_rmse_v=float(np.sqrt(np.mean((truth - drifted) ** 2))),
            drift_clipped=dc,
            drift_calls_s=calls,
            drift_correct=recovered,
            drift_extra=false_calls,
            spikes_s=spikes,
            unrequested_spikes=sum(len(side) for side in spikes) if row["control"] else None,
            detected_s=detected,
            correct=hits if not row["control"] else None,
            extra=extra,
            rmse_v=float(np.sqrt(np.mean((truth - est) ** 2))),
            clipped=clip,
            convergence_v=float(abs(v[pair] - coarse[pair]).max()),
        )
    reference = next(
        a
        for a in prior["rows"]
        if a["sequence"] == base["sent_ports"] and a["gap"] == 3 and a["gain"] == 1
    )
    for side, ref in zip(rows[0]["spikes_s"], reference["spikes_s"], strict=True):
        np.testing.assert_allclose(side, ref, rtol=0, atol=1e-6)
    return dict(
        candidate="24",
        physical_test_ready=False,
        source="simulation",
        scope="Continuous read beam plus commanded pulses, two independent virtual membranes",
        ports=ports,
        dt_s=dt,
        assumed_read_responsivities_a_w=gains,
        measured_read_responsivity_a_w=None,
        rows=rows,
    )


def run():
    result = simulate()
    m.temporal.save(
        "overlap24",
        result,
        [
            Path(__file__),
            *[
                Path(x.__file__)
                for x in (
                    r,
                    f,
                    m,
                    neuron,
                    membrane_bins,
                    rc_trace,
                    bench,
                    f.sim.marker,
                    m.duplex,
                    f.pm,
                    m.temporal,
                )
            ],
            f.SOURCE,
            r.BASE,
            m.FIXTURE,
            *[m.ROOT / (key + ".json") for key in ("pickup23", "preflight23", "recovery23")],
        ],
    )
    print(len(result["rows"]), max(a["convergence_v"] for a in result["rows"]))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
