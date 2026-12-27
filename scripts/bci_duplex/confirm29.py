"""Independent receiver noise, imperfect clock calibration, and strict deadlines."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import confirmation as confirm

from . import phase28 as p
from .phase28 import f, m, o, r, rx


def evaluate(calls, truth, deadline_s):
    delays, extra, lost = p.match(calls, truth)
    score = confirm.deadline(calls, truth, deadline_s)
    return dict(
        calls_s=calls,
        on_time=score["on_time"],
        deadline_misses=len(score["missed"]),
        unmatched_at_deadline=len(score["unmatched"]),
        delays_s=delays,
        late=sum(d > deadline_s for d in delays),
        extra=extra,
        lost=lost,
    )


def run():
    inputs = [
        m.ROOT / name
        for name in ("overlap24.json", "recovery23.json", "preflight23.json", "phase28.json")
    ]
    data, prior, plan, clock = map(r.audit, inputs)
    spec = r.audit(f.SOURCE)
    b, _ = m.design()
    t = m.duplex.Tile(**spec["tile"])
    z = m.optics(b, t)
    dt = t.exposure_s
    size = o.bins(clock["gate_s"], dt)
    starts = prior["starts_s"][: len(data["ports"])]
    n = clock["gates_per_site"] * size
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
    results = []
    traces = p.replay(rows, starts, n, b, t, z, plan["read_peak_at_actuator_w"])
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
        for k, phase in enumerate((0.0, 0.25, 0.5, 0.75)):
            seed = [290000, idx, k]
            rng = np.random.default_rng(seed)
            raw = rng.poisson(rx.exposures(light, phase) + t.background_e)
            counts = np.minimum(raw, t.well_e) + rng.normal(0, t.read_noise_e, raw.shape)
            clip = raw >= t.well_e
            ends = (np.arange(n - size + 1) + size + phase) * dt
            # Identical camera frames across calibration assumptions and detectors.
            for assumed in sorted({phase, 0.0}):
                est = rx.decode(
                    counts,
                    clip,
                    rx.exposures(drive, assumed),
                    cal,
                    t.background_e,
                    slope,
                    size,
                    True,
                    sliding=True,
                )
                rules = {"endpoints": rx.crossings(est, ends, size)}
                for length in range(2, size + 2):
                    rules[str(length)] = confirm.sustained(est, ends, length)
                results.append(
                    dict(
                        case=idx,
                        control=row["control"],
                        noise_seed=seed,
                        phase=phase,
                        assumed=assumed,
                        clipped=int(clip.sum()),
                        scores={
                            key: evaluate(calls, row["spikes_s"], clock["gate_s"])
                            for key, calls in rules.items()
                        },
                    )
                )
    m.temporal.save(
        "confirm29",
        dict(
            candidate="29",
            source="simulation",
            physical_test_ready=False,
            scope="Fixed dispatches, fresh noise, known code, no processing delay.",
            gate_s=clock["gate_s"],
            dt_s=dt,
            rows=results,
        ),
        [
            Path(__file__),
            *[
                Path(x.__file__)
                for x in (
                    confirm,
                    p,
                    rx,
                    r,
                    o,
                    f,
                    m,
                    m.duplex,
                    f.pm,
                    p.rc_trace,
                    p.membrane_bins,
                    p.neuron,
                    f.sim.marker,
                    m.temporal,
                )
            ],
            *inputs,
            f.SOURCE,
        ],
    )
    print(len(results), "capture and calibration combinations")


if __name__ == "__main__":
    run()
