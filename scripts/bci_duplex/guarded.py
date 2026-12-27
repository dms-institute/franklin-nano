"""Candidate 13. Shared light budget and endpoint checks on dummy optical ports."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import afterglow, gated, interferometer, timing

from . import route_check, storage, temporal

DT = temporal.DT
GAP = temporal.GAP
BANK = afterglow.Afterglow(800000, 1.5e-3, 0.4, 0.6)
SPLIT = 0.8
POWER = 0.5


def integrate(cfg, waves, seed, n, *, cal=False, reset=False, split=SPLIT, bank=BANK, fault=None):
    """One waveform draw supplies two disjoint Poisson branches for each input."""
    if n < 4 or n % 4 or not 0 < split < 1:
        raise ValueError("Need balanced episodes and a nonzero fraction in each branch")
    b, t = cfg["budget"], cfg["tile"]
    rng = np.random.default_rng(seed)
    code = rng.permutation(np.arange(n) % 4)
    active = np.column_stack((code & 1, code >> 1))
    pool = waves[:4] if cal else waves[4:]
    flux = b["emitted_per_bin"] * POWER
    state = np.zeros((n, 2))
    measured = np.zeros((n, 2), int)
    clip = np.zeros(n, bool)
    valid = np.ones(n, bool)
    if fault not in (None, "silent", "pair"):
        raise ValueError("Unknown input fault")
    total = 0.0
    for j, site in enumerate(active.T):
        if j:
            state *= 0 if reset else np.exp(-GAP / bank.lifetime_s)
        event = pool[rng.integers(len(pool), size=n), rng.integers(pool.shape[1], size=n)]
        for k in range(0, n, 64):
            sl = slice(k, k + 64)
            count = len(site[sl])
            x = np.ones((count, 2, temporal.WIDTH))
            x[np.arange(count), site[sl]] = event[sl]
            if j == 0 and fault == "silent":
                x.fill(1.0)
            if j == 0 and fault == "pair":
                x[:] = event[sl, None, :]
            x *= flux
            total += x.sum()
            state[sl] = gated.advance(
                bank, state[sl].ravel(), split * x.reshape(-1, temporal.WIDTH), DT
            ).reshape(-1, 2)
            own, cross = b["image_fractions"]
            prompt = (1 - split) * b["detection_fraction"] * (x * own + x[:, ::-1] * cross)
            raw = rng.poisson(prompt + t["background_e"])
            clip[sl] |= (raw >= t["well_e"]).any((1, 2))
            adc = np.minimum(raw, t["well_e"]) + rng.normal(0, t["read_noise_e"], raw.shape)
            quiet = (1 - split) * flux * b["detection_fraction"] * (own + cross)
            calls = adc.mean(2) > t["background_e"] + 1.2 * quiet
            valid[sl] &= calls.sum(1) == 1
            measured[sl, j] = calls[:, 1]
    delayed, late_clip = gated.delayed_counts(
        bank, state, DT, 100, GAP, b["detection_fraction"], b["image_fractions"], t, rng
    )
    return dict(
        delayed=delayed,
        valid=valid,
        direct=measured,
        code=code,
        clipped=clip | late_clip,
        incident=total / n,
    )


def correct(counts, gain, tile, rng, *, samples=4096):
    """Estimate receiver gain from a separate known pedestal, with no event inputs."""
    if samples <= 0 or not np.isfinite(counts).all() or np.any(np.asarray(gain) <= 0):
        raise ValueError("Invalid reference")
    bg = tile["background_e"]
    ref = rng.poisson(bg, (samples, 2))
    if np.any(ref >= tile["well_e"]):
        raise ValueError("Clipped reference")
    estimate = ((ref + rng.normal(0, tile["read_noise_e"], ref.shape)) * gain).mean(0) / bg
    if not np.isfinite(estimate).all() or np.any(estimate <= 0):
        raise ValueError("Invalid reference estimate")
    return counts / estimate, estimate


def decode(counts, span, cut, rng):
    """Threshold the optical output and withhold ambiguous readings near the boundary."""
    m = temporal.DEVICE
    drive = m.half_wave_v * (counts[:, 0] - counts[:, 1]) / span
    read, peak = m.sequence(drive[:, None], rng, reset=True)
    boundary = (m.transmission(m.half_wave_v * cut / span) - m.floor) / (1 - m.floor)
    return (read[:, 0] < boundary).astype(int), abs(read[:, 0] - boundary) >= 0.12, peak


def endpoints(adc, tile):
    """Each dummy output checks the two-symbol address against its own index."""
    x = np.asarray(adc, float)
    if x.ndim != 3 or x.shape[1:] != (2, 2) or not np.isfinite(x).all():
        raise ValueError("Expected finite (record, port, symbol) observations")
    high = x.max(2)
    low = x.min(2)
    signal = tile["leakage_e"]
    return (
        (x.argmax(2) == np.arange(2))
        & (high - tile["background_e"] >= 0.65 * signal)
        & (high - low >= 0.5 * signal)
        & (high < tile["well_e"])
    )


def route(cfg, request, enabled, seed, mode):
    """Plant simulator. Only pilot counts and endpoint observations enter decisions."""
    if mode not in ("stable", "late_swap", "reversed", "blocked", "both", "downstream"):
        raise ValueError("Unknown routing fault")
    rng = np.random.default_rng(seed)
    n = len(request)
    t = cfg["tile"]
    bg, sig = t["background_e"], t["leakage_e"]
    spill = cfg["budget"]["command_neighbor_ratio"]
    hidden = rng.integers(0, 2, n).astype(bool)
    channel = np.broadcast_to([[1.0, spill], [spill, 1.0]], (n, 2, 2)).copy()
    channel[hidden] = channel[hidden, :, ::-1]
    raw = rng.poisson(bg + sig * channel)
    pilot, swap = route_check.identify(
        raw + rng.normal(0, t["read_noise_e"], raw.shape), bg, sig, t["well_e"]
    )
    send = enabled & pilot & (raw < t["well_e"]).all((1, 2))
    if mode == "late_swap":
        hidden ^= rng.random(n) < 0.01
    if mode == "reversed":
        hidden = ~hidden
    destination = request ^ swap ^ hidden
    amount = np.where(destination[:, None] == np.arange(2), 1.0, spill)
    if mode == "blocked":
        amount.fill(0)
    if mode == "both":
        amount.fill(1)
    symbols = request[:, None] == np.arange(2)
    mu = bg + sig * amount[:, :, None] * symbols[:, None, :] * send[:, None, None]
    raw = rng.poisson(mu)
    accepted = endpoints(raw + rng.normal(0, t["read_noise_e"], raw.shape), t)
    accepted &= (raw < t["well_e"]).all(2)
    if mode == "downstream":
        accepted = accepted[:, ::-1]
    return accepted


def rate(mask):
    return timing.interval(int(mask.sum()), len(mask))


def score_routes(accepted, request, goal):
    expected = goal[:, None] == np.arange(2)
    intended = request[:, None] == np.arange(2)
    return dict(
        correct=rate((accepted == expected).all(1)),
        quiet=rate(~accepted.any(1)),
        wrong_goal=rate((accepted & ~expected).any(1)),
        wrong_address=rate((accepted & ~intended).any(1)),
    )


def run(seed, n=4096, *, reset=False, capture=0.4):
    from dataclasses import replace

    cfg, waves, _ = temporal.load()
    model = replace(BANK, capture_fraction=capture)
    cal = integrate(cfg, waves, seed, 512, cal=True, bank=model)
    if cal["clipped"].any():
        raise ValueError("Clipped calibration")
    span, cut = temporal.calibrate(cal["delayed"], cal["code"])
    test = integrate(cfg, waves, seed + 1, n, reset=reset, bank=model)
    goal = np.isin(test["code"], [1, 2]).astype(int)
    gain = np.array([1.02, 0.98])
    disturbed = test["delayed"] * gain
    x, estimate = correct(disturbed, gain, cfg["tile"], np.random.default_rng(seed + 2))
    raw, _, _ = decode(disturbed, span, cut, np.random.default_rng(seed + 3))
    p, confident, peak = decode(x, span, cut, np.random.default_rng(seed + 4))
    unassisted = confident & ~test["clipped"]
    digital = test["direct"][:, 0] ^ test["direct"][:, 1]
    # The independent direct path is a veto. It cannot change the optical prediction.
    enabled = unassisted & (digital == p) & test["valid"]
    routes = {}
    for i, name in enumerate(("stable", "late_swap", "reversed", "blocked", "both", "downstream")):
        result = route(cfg, p, enabled, seed + 10 + i, name)
        routes[name] = score_routes(result, p, goal)
    return dict(
        seed=seed,
        model=asdict(model),
        reset=reset,
        episodes=n,
        estimate=estimate.tolist(),
        prompt_fraction=1 - SPLIT,
        storage_fraction=SPLIT,
        light_scale=POWER,
        intercepted_j=cfg["budget"]["read_power_intercepted_w"] * 4 * temporal.WIDTH * DT * POWER,
        mean_emitted_photons=test["incident"],
        read_bins=100,
        peak_v=peak,
        clipped=int(test["clipped"].sum()),
        before_correction=rate((raw == goal) & ~test["clipped"]),
        corrected=rate((p == goal) & ~test["clipped"]),
        digital=rate((digital == goal) & ~test["clipped"] & test["valid"]),
        optical_only_enabled=rate(unassisted),
        enabled=rate(enabled),
        routes=routes,
    )


def invalid_inputs():
    cfg, waves, _ = temporal.load()
    rows = {}
    for i, mode in enumerate(("silent", "pair")):
        seed = 131500 + i * 10
        data = integrate(cfg, waves, seed, 1024, fault=mode)
        # Demand inhibition even if all other checks were to pass.
        accepted = route(
            cfg, np.zeros(1024, int), data["valid"] & ~data["clipped"], seed + 1, "stable"
        )
        rows[mode] = dict(seed=seed, valid=rate(data["valid"]), any_output=rate(accepted.any(1)))
    return rows


if __name__ == "__main__":
    reports = [run(seed) for seed in (131000, 131100, 131200)]
    reports += [run(131300, reset=True), run(131400, capture=0.25)]
    for row in reports:
        print(
            row["seed"],
            *[row[k]["count"] for k in ("before_correction", "corrected", "digital", "enabled")],
            row["routes"]["stable"]["wrong_goal"]["count"],
            flush=True,
        )
    _, _, files = temporal.load()
    temporal.save(
        "guarded",
        dict(candidate="13", assumed_material=True, results=reports, invalid=invalid_inputs()),
        [
            *files,
            Path(__file__),
            *[
                Path(m.__file__)
                for m in (storage, temporal, route_check, afterglow, gated, interferometer, timing)
            ],
        ],
    )
