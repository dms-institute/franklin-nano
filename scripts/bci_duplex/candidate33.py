"""Shared Bio voltage, prompt detector and optical memory. Simulation only."""

from pathlib import Path

import numpy as np

from . import traces33 as tr

c = tr.c
m = tr.m
SEED = 330000


def emission(b, t, z, command, voltage):
    """Normalized to one resting read bin. Use the actual local command at each site."""
    rate = z["absorptions_per_reporter_s"]
    pump = b.device.excitation_rate(
        command, b.values["reporter_pulse_cross_section_m2"], b.values["pulse_wavelength_m"]
    )
    read = np.full_like(command, c.READ_MULT * t.beam()[0])
    total = read + pump / rate
    bleach = rate * t.exposure_s * b.values["reporter_bleach_yield"]
    survival = np.exp(-np.cumsum(total, axis=1) * bleach)
    return (1 + m.duplex.contrast(voltage, b.device, t)) * total * survival, read, bleach


def detect(light, read, bleach, t, cal, slope, phase, seed):
    """No event labels or reference voltages enter the receiver."""
    rng = np.random.default_rng(seed)
    raw = rng.poisson(c.rx.exposures(light, phase) + t.background_e)
    clipped = raw >= t.well_e
    if clipped.any():
        return [[], []], int(clipped.sum())
    counts = raw + rng.normal(0, t.read_noise_e, raw.shape)
    illum = c.rx.exposures(read, phase)
    est = c.frx.causal_ewma_decode(
        counts, clipped, illum, cal, t.background_e, slope, 1.0, bleach_per_unit_bin=bleach
    )
    ends = (np.arange(1, read.shape[1]) + phase) * t.exposure_s
    return c.frx.sustained_masked(est, ends, 2), 0


def ordered(events, ports):
    if any(len(site) != int(i in ports) for i, site in enumerate(events)):
        return False
    if len(ports) < 2:
        return True
    gap = events[ports[1]][0] - events[ports[0]][0]
    return abs(gap - 50e-6) <= 25e-6 + 1e-15


def memory(incident, dt):
    bank = c.optical_memory.OpticalBank(6400, 100e-6, 0.0, 0.6, 2e5, 0.6)
    out = bank.propagate(incident, dt)
    residual = (
        incident.sum((1, 2))
        - out["emitted"].sum((1, 2))
        - out["paired"].sum(1)
        - out["lost"]
        - out["stored"].sum(1)
    )
    return dict(
        max_abs_photon_residual=float(abs(residual).max()),
        paired_photons_by_record=out["paired"].sum(1).tolist(),
        task_accuracy=None,
    )


def run():
    data = c.r.audit(tr.SOURCE)
    b, t, intensity = tr.design()
    z = m.optics(b, t)
    assert (
        data["dt_s"] == t.exposure_s and data["read_w_m2"] == c.READ_MULT * t.beam()[0] * intensity
    )
    shift = b.values["drift_rms_m"]
    left, right = [
        m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=d)["direct_e"]
        for d in (shift, -shift)
    ]
    mix = np.array([left, right[::-1]]).T
    cal = c.f.pm.mixing(z["direct_e"])
    slope = m.duplex.contrast(np.full((1, 100), 0.035), b.device, t)[0, -1] / 0.1
    records, incident = [], []
    for i, (row, (gain, ports, cmd)) in enumerate(zip(data["rows"], tr.commands(t), strict=True)):
        if (gain, list(ports)) != (row["gain"], row["ports"]):
            raise ValueError("Record order changed")
        truth = row["truth_s"]
        v = np.asarray(row["voltage_v"])
        signal, read, bleach = emission(b, t, z, cmd, v)
        flat, _, _ = emission(b, t, z, cmd, np.full_like(v, -0.065))
        incident.append(signal.T * z["memory_input_per_bin"])
        for k, phase in enumerate((0.0, 0.25, 0.5, 0.75)):
            seed = [SEED, i, k]
            calls, clip = detect(mix @ signal, read, bleach, t, cal, slope, phase, seed)
            ctrl, ctrl_clip = detect(mix @ flat, read, bleach, t, cal, slope, phase, seed)
            delays, extra, missed = c.p.match(calls, truth)
            good = sum(d <= 50e-6 for d in delays)
            records.append(
                dict(
                    index=i,
                    phase=phase,
                    ports=list(ports),
                    calls_s=calls,
                    expected=len(ports),
                    actual=sum(map(len, truth)),
                    on_time=good,
                    late=len(delays) - good,
                    missed=missed,
                    extra=extra,
                    clips=clip + ctrl_clip,
                    flat_calls=sum(map(len, ctrl)),
                    actuation_ok=ordered(truth, ports),
                    joint_ok=ordered(truth, ports)
                    and ordered(calls, ports)
                    and good == len(ports)
                    and not clip,
                )
            )
    mem = memory(np.array(incident), t.exposure_s)
    totals = {
        key: sum(r[key] for r in records)
        for key in (
            "expected",
            "actual",
            "on_time",
            "late",
            "missed",
            "extra",
            "clips",
            "flat_calls",
            "actuation_ok",
            "joint_ok",
        )
    }
    count = t.units * t.reporters_per_unit
    area = (
        count * c.REPORTER_FOOTPRINT_M2
        + c.CHANNELS_PER_SITE * c.ca.LightGatedChannel().footprint_m2
    )
    report = dict(
        candidate="33",
        source="simulation",
        physical_test_ready=False,
        assumed_material=True,
        seed=SEED,
        reporters_per_site=count,
        projected_coverage=area / (np.pi * (c.PATCH_DIAMETER_M / 2) ** 2),
        memory_fraction=t.memory_fraction,
        memory=mem,
        totals=totals,
        records=records,
        all_trials_clean=totals["joint_ok"] == len(records)
        and not totals["clips"]
        and not totals["flat_calls"]
        and mem["max_abs_photon_residual"] < 1e-5,
    )
    m.temporal.save(
        "candidate33",
        report,
        [
            Path(__file__),
            tr.SOURCE,
            *[
                Path(x.__file__)
                for x in (tr, c, c.p, c.rx, c.frx, c.f.pm, c.optical_memory, m.duplex)
            ],
        ],
    )
    print(totals, mem["max_abs_photon_residual"])


if __name__ == "__main__":
    run()
