"""Overlap and first-site recall on simulated optical records."""

from pathlib import Path

import numpy as np

from . import candidate33 as sim
from . import traces34 as tr

c, m = sim.c, sim.m
SEED = 340000


def score(truth, calls, site, mode, cmd, dt):
    """Keep the first crossing distinct from any additional event."""
    events = truth[site]
    target = site if mode == "same" else 1 - site
    overlap = bool(
        events
        and mode != "single"
        and events[0] >= 0.00325
        and cmd[target, int(events[0] / dt)] > 0
        and cmd[target, int(events[0] / dt)] >= cmd[:, int(events[0] / dt)].max()
    )
    delays, extra, missed = c.p.match(calls, truth)
    good = sum(d <= 50e-6 for d in delays)
    first = bool(events and any(0 <= v - events[0] <= 50e-6 for v in calls[site]))
    expected = [1, 1] if mode == "neighbor" else [int(site == i) for i in range(2)]
    return dict(
        overlap=overlap,
        first_on_time=first,
        extra=extra,
        missed=missed,
        late=len(delays) - good,
        on_time=good,
        clean=list(map(len, truth)) == expected and good == sum(expected) and not extra,
    )


def detect(light, read, bleach, t, cal, slope, phase, seed, correction):
    """No event labels or reference voltages enter the receiver."""
    rng = np.random.default_rng(seed)
    raw = rng.poisson(c.rx.exposures(light, phase) + t.background_e)
    clipped = raw >= t.well_e
    if clipped.any():
        return [[], []], int(clipped.sum())
    counts = raw + rng.normal(0, t.read_noise_e, raw.shape)
    counts -= c.rx.exposures(correction, phase)
    illum = c.rx.exposures(read, phase)
    est = c.frx.causal_ewma_decode(
        counts, clipped, illum, cal, t.background_e, slope, 1.0, bleach_per_unit_bin=bleach
    )
    ends = (np.arange(1, read.shape[1]) + phase) * t.exposure_s
    return c.frx.sustained_masked(est, ends, 2), 0


def calibration(t):
    """Independent virtual blank frames with and without command pickup."""
    rng = np.random.default_rng([SEED, 999])

    def frames(mean):
        values = rng.poisson(mean, 256)
        if np.any(values >= t.well_e):
            raise ValueError("Clipped blank")
        return values + rng.normal(0, t.read_noise_e, 256)

    return max(
        0.0, float(frames(t.background_e + t.leakage_e).mean() - frames(t.background_e).mean())
    )


def overlap(b, t, z):
    data = c.r.audit(tr.SOURCE)
    shift = b.values["drift_rms_m"]
    left, right = [
        m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=d)["direct_e"]
        for d in (shift, -shift)
    ]
    mix = np.array([left, right[::-1]]).T
    cal = c.f.pm.mixing(z["direct_e"])
    slope = m.duplex.contrast(np.full((1, 100), 0.035), b.device, t)[0, -1] / 0.1
    fit = calibration(t)
    cases = [
        (0.0, 0.0),
        (t.leakage_e, 0.0),
        (t.leakage_e, fit),
        (0.9 * t.leakage_e, fit),
        (1.1 * t.leakage_e, fit),
    ]
    records = []
    for i, (row, (gain, site, mode, cmd)) in enumerate(
        zip(data["rows"], tr.commands(t), strict=True)
    ):
        if (gain, site, mode) != (row["gain"], row["site"], row["mode"]):
            raise ValueError("Inconsistent command")
        v = np.asarray(row["voltage_v"])
        signal, read, bleach = sim.emission(b, t, z, cmd, v)
        flat, _, _ = sim.emission(b, t, z, cmd, np.full_like(v, -0.065))
        for leak, estimate in cases:
            correction = estimate * cmd / (c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0])
            pickup = leak * cmd / (c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0])
            for k, phase in enumerate((0.0, 0.25, 0.5, 0.75)):
                seed = [SEED, i // 3, k]
                calls, clip = detect(
                    mix @ signal + pickup, read, bleach, t, cal, slope, phase, seed, correction
                )
                ctrl, cc = detect(
                    mix @ flat + pickup, read, bleach, t, cal, slope, phase, seed, correction
                )
                metrics = score(row["truth_s"], calls, site, mode, cmd, t.exposure_s)
                records.append(
                    dict(
                        index=i,
                        mode=mode,
                        phase=phase,
                        leak_e=leak,
                        estimate_e=estimate,
                        calls_s=calls,
                        flat_calls=sum(map(len, ctrl)),
                        clips=clip + cc,
                        **metrics,
                    )
                )
    summary = []
    for leak, estimate in cases:
        for mode in ("single", "same", "neighbor"):
            subset = [
                x
                for x in records
                if x["mode"] == mode and x["leak_e"] == leak and x["estimate_e"] == estimate
            ]
            totals = {
                k: sum(x[k] for x in subset)
                for k in (
                    "overlap",
                    "first_on_time",
                    "extra",
                    "missed",
                    "late",
                    "on_time",
                    "clean",
                    "flat_calls",
                    "clips",
                )
            }
            summary.append(
                dict(mode=mode, leak_e=leak, estimate_e=estimate, trials=len(subset), **totals)
            )
    return summary, records


def classify(means, t, labels, train, seed):
    """Fit only the polarity of a two-detector difference on interior gains."""
    rng = np.random.default_rng(seed)
    raw = rng.poisson(means[None] + t.background_e, size=(256, *means.shape))
    noisy = np.minimum(raw, t.well_e) + rng.normal(0, t.read_noise_e, raw.shape)
    diff = (noisy[..., 0] - noisy[..., 1]).sum(-1)
    direction = 1 if (diff[:, train] * (1 - 2 * labels[train])).mean() >= 0 else -1
    hits = (direction * diff[:, ~train] < 0) == labels[~train]
    return dict(
        direction=direction,
        correct=int(hits.sum()),
        total=hits.size,
        accuracy=float(hits.mean()),
        per_record=hits.mean(0).tolist(),
        clips=int((raw >= t.well_e).sum()),
    )


def recall(b, t, z):
    """C33 paired records. Fixed clock and no event-aligned or command features."""
    data = c.r.audit(sim.tr.SOURCE)
    emissions, labels, gains = [], [], []
    frozen = []
    for row, (gain, ports, cmd) in zip(data["rows"], sim.tr.commands(t), strict=True):
        if list(ports) != row["ports"] or gain != row["gain"]:
            raise ValueError("Inconsistent C33 record")
        if len(ports) == 2:
            sig, _, _ = sim.emission(b, t, z, cmd, np.asarray(row["voltage_v"]))
            emissions.append(sig.T)
            frozen.append(sim.emission(b, t, z, cmd, np.full_like(cmd, -0.065))[0].T)
            labels.append(ports[0])
            gains.append(gain)
    train = np.isin(gains, [0.95, 1.0, 1.05])
    cut = round(0.0039 / t.exposure_s)
    end = cut + 5
    signals = np.asarray(emissions)[:, :end]
    incident = signals * z["memory_input_per_bin"]
    bank = c.optical_memory.OpticalBank(6400, 100e-6, 0.0, 0.6, 2e5, 0.6)
    capture = c.f.pm.mixing(z["direct_e"]) / z["direct_per_bin"]

    def read(x, reset=False):
        return (
            bank.propagate(x, t.exposure_s, reset_at=cut if reset else None)["emitted"][:, cut:]
            @ capture
        )

    dark = incident.copy()
    dark[:, cut:] = 0
    cases = dict(
        prompt=signals[:, cut:] @ c.f.pm.mixing(z["direct_e"]),
        memory=read(incident),
        reset=read(incident, True),
        dark_memory=read(dark),
        dark_reset=read(dark, True),
        flat_memory=read(np.asarray(frozen)[:, :end] * z["memory_input_per_bin"]),
    )
    return dict(
        cut_s=cut * t.exposure_s,
        frames=end - cut,
        train_gains=sorted(set(np.array(gains)[train].tolist())),
        test_gains=np.array(gains)[~train].tolist(),
        test_sites=np.array(labels)[~train].tolist(),
        scores={
            key: classify(x, t, np.array(labels), train, [SEED, 100 + i])
            for i, (key, x) in enumerate(cases.items())
        },
    )


def run():
    b, t, _ = sim.tr.design()
    z = m.optics(b, t)
    summary, records = overlap(b, t, z)
    task = recall(b, t, z)
    report = dict(
        candidate="34",
        source="simulation",
        physical_test_ready=False,
        assumed_material=True,
        seed=SEED,
        summary=summary,
        records=records,
        first_site=task,
    )
    m.temporal.save(
        "candidate34",
        report,
        [
            Path(__file__),
            tr.SOURCE,
            sim.tr.SOURCE,
            *[
                Path(x.__file__)
                for x in (sim, tr, sim.tr, c, c.p, c.rx, c.frx, c.f.pm, c.optical_memory, m.duplex)
            ],
        ],
    )
    print(summary)
    print({k: v["accuracy"] for k, v in task["scores"].items()})


if __name__ == "__main__":
    run()
