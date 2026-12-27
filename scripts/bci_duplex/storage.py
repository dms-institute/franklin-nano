"""Candidate 10. Screen passive delayed emission and a separate pumped latch."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import afterglow, timing
from scipy.constants import c, h

from . import bench

ROOT = Path("runs/bci_duplex")
MODEL = afterglow.Afterglow(800000, 400e-6, 0.25, 0.6)
DT = 1e-5
WRITE = 80
GATE = 60


def hysteresis(photons):
    """Favorable scalar intensity addition at the reported nanocrystal film threshold."""
    # Conour et al. arXiv:2610.32032v1 pp. 7-8, Cs2NaInCl6:Ho sample.
    threshold_w = 1.1e-3
    width_fraction = 46 / 206
    # Allow ideal conversion of every 536 nm photon's energy to 976 nm light.
    duration = 60e-6
    signal = photons * h * c / 536e-9 / duration
    hold = threshold_w * (1 - width_fraction / 2)
    # Bias at the brink with the entire input on top. TV between Poisson counts
    # is bounded using the maximum PMF for each additional signal count.
    from franklin_nano.simulation.optical_link.late_probe import poisson_peak

    photon_j = h * c / 976e-9
    bias_counts = (threshold_w - signal) * duration / photon_j
    if not 0 < signal < threshold_w:
        raise ValueError("Check the subthreshold input")
    return dict(
        pump_wavelength_m=976e-9,
        threshold_w=threshold_w,
        threshold_w_m2=206e7,
        hysteresis_w_m2=46e7,
        signal_w=signal,
        relative_signal=signal / threshold_w,
        midpoint_hold_w=hold,
        midpoint_switch=bool(hold + signal >= threshold_w),
        window_s=duration,
        midpoint_hold_j_per_100ms=hold * 0.1,
        ideal_near_threshold_count_upper=min(
            1.0, 0.5 + 0.5 * (signal * duration / photon_j) * poisson_peak(bias_counts)
        ),
    )


def state_table(model, profiles, budget):
    # All input positions use the same externally clocked shutter, with +/-100 us jitter.
    jitter = np.arange(-10, 11)
    offsets = np.arange(WRITE)[None, :] - jitter[:, None]
    k = np.searchsorted(profiles[:, 0], offsets)
    if not np.array_equal(profiles[k, 0], offsets):
        raise ValueError("Missing optical profile")
    mod = profiles[k, 2:].transpose(2, 0, 1)
    light = budget["memory_input_per_bin"] * (1 + mod)
    rest = np.full((1, WRITE), budget["memory_input_per_bin"])
    return (
        model.occupation(rest, DT)[0],
        model.occupation(light.reshape(-1, WRITE), DT).reshape(mod.shape[:2]),
    )


def experiment(model, states, budget, tile, gap_s, seed, *, n=8192, reset=False, drift=0.0):
    """Choose which of two equally bright resting sites carried the earlier event."""
    rng = np.random.default_rng(seed)
    rest, table = states
    idx = rng.integers(0, len(table), n)
    jitter = rng.integers(0, table.shape[1], n)
    side = rng.permutation(np.arange(n) % 2)
    p = np.full((n, 2), rest)
    p[np.arange(n), side] = table[idx, jitter]
    if reset:
        p.fill(0)
    same, cross = budget["image_fractions"]
    efficiency = budget["detection_fraction"]
    q = model.delayed(p, gap_s, GATE * DT, efficiency * (same + cross))
    total = rng.binomial(model.centers, q)
    direct = rng.binomial(total, same / (same + cross))
    e = direct + (total - direct)[:, ::-1]
    # A late gate integrates independent dark background and read noise for each bin.
    bg = rng.poisson(GATE * tile["background_e"], e.shape)
    noise = rng.normal(0, tile["read_noise_e"] * np.sqrt(GATE), e.shape)
    counts = (e + bg + noise) * np.array([1 + drift, 1 - drift])
    answer = counts.argmax(1)
    delta = (
        (table.mean() - rest)
        * model.centers
        * model.delayed(1.0, gap_s, GATE * DT, efficiency * (same - cross))
    )
    return dict(
        seed=seed,
        model=asdict(model),
        gap_s=gap_s,
        reset=reset,
        drift=drift,
        mean_difference_e=float(delta) if not reset else 0.0,
        resting_occupancy=float(rest),
        accuracy=timing.interval(int((answer == side).sum()), n),
    )


def four_way(
    model,
    profiles,
    budget,
    tile,
    gap_s,
    seed,
    *,
    n=4096,
    reset=False,
    drift=0.0,
    compensate=False,
    observe_results=None,
):
    """Read both unknown site flags without assuming that either is active."""
    if n < 4 or n % 4 or not 0 <= drift < 1:
        raise ValueError("Need balanced four-way episodes and bounded drift")
    rest, table = state_table(model, profiles, budget)
    rng = np.random.default_rng(seed)
    same, cross = budget["image_fractions"]
    detect = budget["detection_fraction"] * (same + cross)

    # Estimate the changed read gain from an independent known optical pedestal.
    # The reference is shared by the run. Neither the bit labels nor stored light enter it.
    gain = np.array([1 + drift, 1 - drift])
    estimate = np.ones(2)
    if compensate:
        independent = np.random.default_rng([seed, 55])
        pedestal = tile["background_e"]
        reference = independent.poisson(pedestal, (4096, 2))
        if np.max(reference) >= tile["well_e"]:
            raise ValueError("Clipped reference")
        estimate = (
            gain
            * (reference + independent.normal(0, tile["read_noise_e"], reference.shape)).mean(0)
            / pedestal
        )

    def observe(size, calibration):
        code = rng.permutation(np.arange(size) % 4)
        labels = (code[:, None] & np.array([1, 2])) != 0
        # Never calibrate on a test profile.
        choices = table[:4] if calibration else table[4:]
        p = choices[
            rng.integers(0, len(choices), labels.shape),
            rng.integers(0, table.shape[1], labels.shape),
        ]
        p = np.where(labels, p, rest)
        if reset and not calibration:
            p.fill(0)
        surviving = rng.binomial(model.centers, p * np.exp(-gap_s / model.lifetime_s))
        counts = np.zeros_like(p)
        clip = np.zeros(size, dtype=bool)
        for frame in range(GATE):
            released = rng.binomial(surviving, -np.expm1(-DT / model.lifetime_s))
            surviving -= released
            total = rng.binomial(released, detect * model.radiative_yield)
            direct = rng.binomial(total, same / (same + cross))
            raw = (
                direct + (total - direct)[:, ::-1] + rng.poisson(tile["background_e"], labels.shape)
            )
            clip |= (raw >= tile["well_e"]).any(1)
            # Earlier photons have higher expected signal against the fixed background.
            weight = np.exp(-frame * DT / model.lifetime_s) if compensate else 1.0
            counts += weight * (
                np.minimum(raw, tile["well_e"]) + rng.normal(0, tile["read_noise_e"], labels.shape)
            )
        if not calibration:
            counts *= gain / estimate
        return counts, labels, clip

    cal, y, clip = observe(512, True)
    if clip.any():
        raise ValueError("Clipped storage calibration")
    threshold = np.array([(cal[y[:, j], j].mean() + cal[~y[:, j], j].mean()) / 2 for j in range(2)])
    if compensate:
        quiet = np.stack([cal[~y[:, j], j] for j in range(2)], axis=1)
        threshold = np.maximum(threshold, quiet.mean(0) + 2.8 * quiet.std(0, ddof=1))
    x, y, clip = observe(n, False)
    called = x >= threshold
    correct = (called == y).all(1) & ~clip
    if observe_results is not None:
        observe_results(y.copy(), called.copy(), clip.copy())
    false = [
        timing.interval(int((a & ~b).sum()), int((~b).sum()))
        for a, b in zip(called.T, y.T, strict=True)
    ]
    joint = timing.interval(int(correct.sum()), n)
    return dict(
        seed=seed,
        model=asdict(model),
        gap_s=gap_s,
        drift=drift,
        reset=reset,
        compensate=compensate,
        estimated_gain=estimate.tolist(),
        threshold_e=threshold.tolist(),
        joint=joint,
        false_calls=false,
        clipped=int(clip.sum()),
        passed=bool(
            joint["lower"] >= 0.95 and max(r["upper"] for r in false) <= 0.01 and not clip.any()
        ),
    )


def run():
    inputs = [
        ROOT / "photonic.json",
        ROOT / "late_probe.json",
        ROOT / "bench_reference/profiles.csv",
    ]
    prev = json.loads(inputs[0].read_bytes())
    budget, tile = prev["budget"], prev["tile"]
    profiles = np.loadtxt(inputs[2], delimiter=",", skiprows=1)

    def sweep(model, gap, seed, **kwargs):
        states = state_table(model, profiles, budget)
        return experiment(model, states, budget, tile, gap, seed, **kwargs)

    screen = [
        sweep(replace(MODEL, capture_fraction=f), 20e-6, 101000 + i)
        for i, f in enumerate([0.01, 0.05, 0.1, 0.2, 0.25, 0.4, 0.6, 0.8, 1.0])
    ]
    lifetime = [
        sweep(replace(MODEL, lifetime_s=t), 20e-6, 102000 + i)
        for i, t in enumerate([20e-6, 100e-6, 200e-6, 400e-6, 800e-6, 2e-3, 10e-3])
    ]
    delays = [sweep(MODEL, t, 103000 + i) for i, t in enumerate([20e-6, 100e-6, 500e-6, 1e-3, 0.1])]
    controls = dict(
        reset=sweep(MODEL, 20e-6, 104000, reset=True),
        gain_error=sweep(MODEL, 20e-6, 104001, drift=0.02),
        few_centers=sweep(replace(MODEL, centers=2000), 20e-6, 104002),
    )
    four = {}
    for i, (name, f, gap, reset, drift) in enumerate(
        [
            ("nominal", 0.25, 20e-6, False, 0.0),
            ("higher_capture", 0.4, 20e-6, False, 0.0),
            ("drift", 0.4, 20e-6, False, 0.02),
            ("reset", 0.4, 20e-6, True, 0.0),
            ("long_gap", 0.4, 0.1, False, 0.0),
            ("low_capture", 0.05, 20e-6, False, 0.0),
        ]
    ):
        four[name] = four_way(
            replace(MODEL, capture_fraction=f),
            profiles,
            budget,
            tile,
            gap,
            105000 + i,
            reset=reset,
            drift=drift,
        )
    correction = {}
    for capture in (0.25, 0.4):
        correction[str(capture)] = [
            four_way(
                replace(MODEL, capture_fraction=capture),
                profiles,
                budget,
                tile,
                20e-6,
                seed,
                drift=0.02,
                compensate=True,
            )
            for seed in range(106000, 106003)
        ]
    sources = [
        *inputs,
        Path(__file__),
        Path(afterglow.__file__),
        Path(timing.__file__),
        Path(afterglow.__file__).with_name("late_probe.py"),
    ]
    return dict(
        candidate="10",
        physical_validation=False,
        assumed_material=True,
        dt_s=DT,
        write_bins=WRITE,
        read_bins=GATE,
        input_photons_per_bin=budget["memory_input_per_bin"],
        detection_fraction=budget["detection_fraction"],
        background_e_per_bin=tile["background_e"],
        capture=screen,
        lifetime=lifetime,
        gaps=delays,
        controls=controls,
        four_way=four,
        corrected=correction,
        latch=hysteresis(json.loads(inputs[1].read_bytes())["photons_per_pulse"]),
        source_sha256={str(p.resolve().relative_to(Path.cwd())): bench.digest(p) for p in sources},
    )


if __name__ == "__main__":
    report = run()
    path = ROOT / "storage.json"
    bench.save(path, report)
    path.with_suffix(".sha256").write_text(bench.digest(path) + "  " + path.name + "\n")
    for k in ("capture", "lifetime", "gaps"):
        print(k, [round(r["accuracy"]["rate"], 4) for r in report[k]])
    print("controls", {k: r["accuracy"]["rate"] for k, r in report["controls"].items()})
    for key, runs in report["corrected"].items():
        print(
            key,
            [
                (r["joint"]["rate"], max(x["upper"] for x in r["false_calls"]), r["passed"])
                for r in runs
            ],
        )
    for key, v in report["four_way"].items():
        print(key, v["joint"]["rate"], max(r["upper"] for r in v["false_calls"]), v["passed"])
