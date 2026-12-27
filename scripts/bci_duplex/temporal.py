"""Candidate 11. Two writes and a single late observation per optical pair."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import afterglow, gated, interferometer, timing

from . import bench, storage

ROOT = storage.ROOT
DT = storage.DT
GAP = 20e-6
WIDTH = storage.WRITE
DEVICE = interferometer.Interferometer()


def waveforms(profiles):
    t = np.arange(WIDTH)[None, :] - np.arange(-10, 11)[:, None]
    indices = np.searchsorted(profiles[:, 0], t)
    if not np.array_equal(profiles[indices, 0], t):
        raise ValueError("Incomplete input waveform")
    return 1 + profiles[indices, 2:].transpose(2, 0, 1)


def trial(cfg, waves, bank, seed, n, scale, *, cal=False, reset=False, delay_s=GAP, bins=100):
    """Two balanced input bits. The active port carries the event and the other rests."""
    if n < 4 or n % 4 or not 0 < scale <= 1 or not np.isfinite(delay_s) or delay_s < 0:
        raise ValueError("Invalid schedule, illumination or delay")
    rng = np.random.default_rng(seed)
    code = rng.permutation(np.arange(n) % 4)
    bits = np.column_stack([code & 1, code >> 1])
    budget = cfg["budget"]
    photons = scale * budget["emitted_per_bin"]
    state = np.zeros((n, 2))
    pool = waves[:4] if cal else waves[4:]
    used = np.zeros(n)
    for step, site in enumerate(bits.T):
        if step:
            state *= 0 if reset else np.exp(-delay_s / bank.lifetime_s)
        shape = pool[rng.integers(len(pool), size=n), rng.integers(pool.shape[1], size=n)]
        used += photons * (WIDTH + shape.sum(1))
        # Apply exact affine write dynamics in chunks to keep the working set small.
        for i in range(0, n, 128):
            sl = slice(i, i + 128)
            x = np.ones((len(site[sl]), 2, WIDTH))
            x[np.arange(len(x)), site[sl]] = shape[sl]
            state[sl] = gated.advance(
                bank, state[sl].ravel(), photons * x.reshape(-1, WIDTH), DT
            ).reshape(-1, 2)
    counts, clip = gated.delayed_counts(
        bank,
        state,
        DT,
        bins,
        GAP,
        budget["detection_fraction"],
        budget["image_fractions"],
        cfg["tile"],
        rng,
    )
    return counts, code, clip, float(used.mean())


def calibrate(counts, code):
    diff = abs(counts[:, 0] - counts[:, 1])
    odd = np.isin(code, [1, 2])
    lo, hi = diff[odd].mean(), diff[~odd].mean()
    if not np.isfinite([lo, hi]).all() or not 0 <= lo < hi:
        raise ValueError("Unresolved parity calibration")
    # Zero drive is a transmission null. Odd parity has a smaller imbalance.
    # The phase slope puts mean equal-bit records near the first maximum.
    # No per-trial absolute value or threshold enters this optical path.
    return float(hi), float((lo + hi) / 2)


def observe(counts, scale, cut, rng):
    difference = counts[:, 0] - counts[:, 1]
    drive = DEVICE.half_wave_v * difference / scale
    read, peak = DEVICE.sequence(drive[:, None], rng, reset=True)
    threshold = (DEVICE.transmission(DEVICE.half_wave_v * cut / scale) - DEVICE.floor) / (
        1 - DEVICE.floor
    )
    return read[:, 0] < threshold, abs(difference) < cut, peak


def score(pred, code, clipped):
    ok = (pred == np.isin(code, [1, 2])) & ~clipped
    return timing.interval(int(ok.sum()), len(code))


def screen(cfg, waves, seed, *, capture=0.4, lifetime=1.5e-3, scale=0.5, bins=100, n=4096):
    bank = afterglow.Afterglow(800000, lifetime, capture, 0.6)
    x, y, clip, _ = trial(cfg, waves, bank, seed, 512, scale, cal=True, bins=bins)
    if clip.any():
        raise ValueError("Clipped calibration")
    span, cut = calibrate(x, y)
    outcomes = {}
    for j, (name, reset, delay, drift) in enumerate(
        [
            ("nominal", False, GAP, 0.0),
            ("reset", True, GAP, 0.0),
            ("long_delay", False, 0.1, 0.0),
            ("gain_shift", False, GAP, 0.02),
        ]
    ):
        # Gain shift deliberately reuses the same arrival samples.
        if name != "gain_shift":
            x, y, clip, used = trial(
                cfg, waves, bank, seed + 1 + j, n, scale, reset=reset, delay_s=delay, bins=bins
            )
        if name == "nominal":
            held = x, y, clip, used
        if name == "gain_shift":
            x, y, clip, used = held
        p, q, peak = observe(
            x * np.array([1 + drift, 1 - drift]), span, cut, np.random.default_rng(seed + 10 + j)
        )
        outcomes[name] = dict(
            optical=score(p, y, clip),
            digital=score(q, y, clip),
            worst_code=min(
                float(np.mean(((p == np.isin(y, [1, 2])) & ~clip)[y == k])) for k in range(4)
            ),
            clipped=int(clip.sum()),
            peak_drive_v=peak,
            mean_incident_photons=used,
        )
    return dict(
        seed=seed,
        model=asdict(bank),
        read_bins=bins,
        inter_write_gap_s=GAP,
        late_gap_s=GAP,
        write_scale=scale,
        write_energy_j=4 * scale * WIDTH * DT * cfg["budget"]["read_power_intercepted_w"],
        carrier_j=DEVICE.laser_w * DEVICE.gate_s,
        span_e=span,
        cut_e=cut,
        outcomes=outcomes,
    )


def save(name, report, sources):
    out = ROOT / (name + ".json")
    report["physical_validation"] = False
    report["source_sha256"] = {
        str(p.resolve().relative_to(Path.cwd())): bench.digest(p) for p in sources
    }
    bench.save(out, report)
    out.with_suffix(".sha256").write_text(bench.digest(out) + "  " + out.name + "\n")


def load():
    data = ROOT / "photonic.json"
    source = ROOT / "bench_reference/profiles.csv"
    return (
        json.loads(data.read_bytes()),
        waveforms(np.loadtxt(source, delimiter=",", skiprows=1)),
        [data, source],
    )


def run():
    cfg, waves, files = load()
    cases = {}
    for i, (key, settings) in enumerate(
        [
            ("tap_only", dict(scale=0.1)),
            ("all_light", {}),
            ("fast", dict(lifetime=400e-6)),
            ("lower_capture", dict(capture=0.25)),
            ("low_capture", dict(capture=0.05)),
        ]
    ):
        cases[key] = screen(cfg, waves, 111000 + 100 * i, **settings)
        print(
            key,
            {k: round(r["optical"]["rate"], 4) for k, r in cases[key]["outcomes"].items()},
            flush=True,
        )
    save(
        "temporal",
        dict(candidate="11", cases=cases, device=asdict(DEVICE), assumed_material=True),
        [
            *files,
            Path(__file__),
            *[Path(m.__file__) for m in (afterglow, gated, interferometer, timing, storage)],
        ],
    )


if __name__ == "__main__":
    run()
