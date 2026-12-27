"""Offline photon and clock ablations on the frozen two-port synthetic replay."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import receiver48 as r

s = r.sim
SEED = 490000


def split(rng, mean, noise, well):
    if (mean < 0).any() or not np.isfinite(mean).all():
        raise ValueError("Invalid detector mean")
    first = rng.poisson(mean)
    second = rng.poisson(mean)
    total = first + second
    if np.any(total >= well):
        raise ValueError("Detector saturation")
    read = rng.normal(0, noise, mean.shape)
    return first + read, total + read, int(total.max()), first, mean + read


def train(samples, dt, target=12.5e-6):
    # Center the causal window using noiseless interior references and a uniform capture phase.
    offsets = np.arange(-31, 2) * dt + target - r.timing.LATENCY - dt / 2
    profiles = []
    for gain, signal, ends, truth in samples:
        if gain not in (0.95, 1.0, 1.05):
            raise ValueError("Training split violation")
        for port, times in enumerate(truth):
            for t in times:
                profiles.append(np.interp(t + offsets, ends[1:], signal[port]))
    if not profiles:
        raise ValueError("Empty training set")
    template = np.median(profiles, axis=0)
    weights = np.maximum(0, template[2:] - template[:-2])
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Invalid calibration")
    weights /= weights.sum()
    return weights, float(weights @ template[1:-1])


def run(seed_base=SEED):
    previous = r.root / "receiver48.json"
    frozen = s.c.r.audit(previous)
    data = s.c.r.audit(s.tr.SOURCE)
    geo = s.c.r.audit(s.tr.MODEL)
    ref = s.mon.frozen()[1]
    b, t, _ = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)
    if not np.isclose(b.scope.optical_transmission, 0.5):
        raise ValueError("Optical ceiling changed")
    read = geo["matched_read"]
    mix = np.array(geo["matched_mixing"]) / (1 - t.memory_fraction)
    cal = [dict(ref, read=read, mixing=mix * g) for g in (1, 2)]
    drift = b.values["drift_rms_m"]
    left, right = [
        s.g.pp.patch_optics(b.scope, t, s.c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True)[1]
        for d in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["emitted_per_bin"]
    cases = list(s.tr.cases(t, geo["disk_beam"]))
    drives = {site: cmd for gain, site, mode, cmd in cases if gain == 1 and mode == "same"}
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e

    def inputs(v, cmd, k):
        light = s.emission(b, t, z, read, cmd, v)
        pickup = s.c.rx.exposures(cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), k / 4)
        mean = s.c.rx.exposures(matrix @ light, k / 4) + t.background_e + t.leakage_e * pickup
        return mean, pickup, (np.arange(v.shape[1]) + k / 4) * t.exposure_s

    def training():
        for row, (gain, site, mode, cmd) in zip(data["rows"], cases, strict=True):
            if (gain, site, mode) != (row["gain"], row["site"], row["mode"]):
                raise ValueError("Catalog mismatch")
            if gain in (0.95, 1, 1.05):
                for k in range(4):
                    mean, pickup, ends = inputs(np.array(row["voltage_v"]), cmd, k)
                    yield gain, r.raw_voltage(mean, pickup, blank, cal[0]), ends, row["truth_s"]

    weights, level = train(training(), t.exposure_s)
    guarded, guard_level = train(training(), t.exposure_s, 23.5e-6)
    results = {}
    peak = 0

    def trial(group, seed, truth, signals):
        nonlocal peak
        mean, pickup, ends = signals
        rng = np.random.default_rng([seed_base, *seed])
        a, b2, _, a_shot, a_read = split(rng, blank, t.read_noise_e, t.well_e)
        x, y, m, x_shot, x_read = split(rng, mean, t.read_noise_e, t.well_e)
        peak = max(peak, m)

        def tally(name, calls):
            row = r.score(truth, calls)
            row["clean50"] = r.score(truth, calls, 50e-6)["clean"]
            results.setdefault(group, {}).setdefault(name, Counter()).update(row)

        tally("guarded", r.weighted(x, pickup, a, cal[0], ends, guarded, guard_level))
        if group.startswith("quiet"):
            return
        for name, counts, blanks, ref0 in (
            ("shot_only", x_shot, a_shot, cal[0]),
            ("read_only", x_read, a_read, cal[0]),
            ("nominal", x, a, cal[0]),
            ("ideal_transmission", y, b2, cal[1]),
            ("no_noise", mean, blank, cal[0]),
        ):
            calls = r.weighted(counts, pickup, blanks, ref0, ends, weights, level)
            tally(name, calls)
            if name == "nominal":
                tally("zero_processing", [[v - r.timing.LATENCY for v in port] for port in calls])
                tally(
                    "original",
                    r.timing.calibrated(
                        x, pickup, a, cal[0], ends, frozen["prior_threshold_v"], r.timing.LATENCY
                    ),
                )

    for i, row in enumerate(data["rows"]):
        if row["gain"] not in (0.9, 1.1):
            continue
        v = np.array(row["voltage_v"])
        cmd = cases[i][3]
        if not row["actuation_ok"]:
            raise ValueError("Unqualified archived response")
        for k in range(4):
            active = inputs(v, cmd, k)
            flat = inputs(np.full_like(v, -0.065), cmd, k)
            for rep in range(8):
                trial("integrated", [0, i, k, rep], row["truth_s"], active)
                trial("flat", [1, i, k, rep], [[], []], flat)
        if row["mode"] != "close":
            continue
        j = row["site"]
        v[1 - j, 5:] = v[j, :-5]
        v[1 - j, :5] = v[j, 0]
        truth = [[row["truth_s"][j][0] + abs(p - j) * 5 * t.exposure_s] for p in (0, 1)]
        for target in (0, 1):
            cmd = np.zeros_like(v)
            cmd[:, 325:425] = drives[target][:, 325:425]
            for k in range(4):
                pair = inputs(v, cmd, k)
                for rep in range(16):
                    trial("pairs", [2, i, target, k, rep], truth, pair)
    v = np.full((2, r.timing.QUIET + r.timing.WIDTH + 10000), -0.065)
    for m in range(3):
        cmd = np.zeros_like(v)
        if m:
            cmd[:, 325:425] = drives[m - 1][:, 325:425]
        signals = inputs(v, cmd, 0)
        for rep in range(320):
            trial(f"quiet{m}", [3, m, rep], [[], []], signals)
    report = dict(
        guard_weights=guarded.tolist(),
        guard_threshold_v=guard_level,
        source="synthetic detector ablation",
        physical_test_ready=False,
        seed=seed_base,
        peak_e=peak,
        threshold_v=level,
        weights=weights.tolist(),
        groups=results,
    )
    s.r.m.temporal.save(
        "optics49" if seed_base == SEED else f"optics49_{seed_base}",
        report,
        [
            Path(__file__),
            Path(r.__file__),
            Path(r.timing.__file__),
            Path(s.__file__),
            previous,
            s.tr.MODEL,
            s.tr.SOURCE,
        ],
    )
    print(results)


if __name__ == "__main__":
    run()
