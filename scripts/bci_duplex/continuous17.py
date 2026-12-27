"""Continuous clocked reads and locally checked inert loads. No hardware access."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import stream

from . import matched as m

DT = m.temporal.DT
GAP = m.temporal.GAP
WIDTH = m.temporal.WIDTH
BINS = 100
CAL = 512
TRAIN = 384


def receive(
    cfg, waves, seed, *, n=1024, idle=0.0, reset=False, fault=None, post_scale=1.0, gain_shift=0.0
):
    if n < 4 or n % 4 or fault not in (None, "blank", "double"):
        raise ValueError("Invalid replay")
    rng = np.random.default_rng(seed)
    b, t = cfg["budget"], cfg["tile"]
    bank = replace(m.guarded.BANK, centers=2000 * b["units"])
    size = n + CAL
    x = np.ones((size, 2, 2, WIDTH))
    codes = []
    for start, count, pool in ((0, CAL, waves[:4]), (CAL, n, waves[4:])):
        code = rng.permutation(np.arange(count) % 4)
        codes.append(code)
        for k in range(2):
            profile = pool[rng.integers(4, size=count), rng.integers(pool.shape[1], size=count)]
            x[start + np.arange(count), k, (code >> k) & 1] = profile
            if start and k == 0 and fault:
                x[start:, 0] = 1 if fault == "blank" else profile[:, None, :]
    if not 0 <= post_scale <= 1 or not 0 <= gain_shift < 1:
        raise ValueError("Invalid post-calibration change")
    x *= b["emitted_per_bin"]
    x[CAL:] *= post_scale
    split = t["memory_fraction"]
    own, cross = b["image_fractions"]
    prompt = (1 - split) * b["detection_fraction"] * (x * own + x[:, :, ::-1] * cross)
    raw = rng.poisson(t["background_e"] + prompt)
    clip = (raw >= t["well_e"]).any((1, 2, 3))
    direct = (np.minimum(raw, t["well_e"]) + rng.normal(0, t["read_noise_e"], raw.shape)).mean(-1)
    late = stream.acquire(
        bank,
        x * split,
        DT,
        GAP,
        BINS,
        idle,
        b["detection_fraction"],
        b["image_fractions"],
        t,
        rng,
        reset=reset,
    )
    valid = ~(late.clipped | clip)
    if not valid[:CAL].all():
        raise ValueError("Clipped calibration")
    # A labeled training session sets both port thresholds, no true flux at test.
    bits = np.column_stack((codes[0][:TRAIN] & 1, codes[0][:TRAIN] >> 1))
    thresholds = []
    for port in range(2):
        obs = direct[:TRAIN, :, port]
        thresholds.append((obs[bits == port].mean() + obs[bits != port].mean()) / 2)
    calls = direct > np.array(thresholds)
    valid &= (calls.sum(2) == 1).all(1)
    parity = calls[:, 0, 1] ^ calls[:, 1, 1]
    gain = np.array([1.02, 0.98])
    measured = late.counts * gain
    measured[CAL:] *= [1 + gain_shift, 1 - gain_shift]
    # Fit an affine difference from the known same-address codes.
    diff = measured[:, 0] - measured[:, 1]
    ref = codes[0][:TRAIN]
    offset = sum(diff[:TRAIN][ref == v].mean() for v in (0, 3)) / 2
    corrected = np.column_stack((diff - offset, np.zeros(size)))
    decision = np.zeros(size, int)
    certain = np.zeros(size, bool)
    calibration_ok = False
    try:
        span, cut = m.temporal.calibrate(corrected[:TRAIN], ref)
    except ValueError:
        pass
    else:
        decision, certain, _ = m.guarded.decode(
            corrected, span, cut, np.random.default_rng(seed + 1)
        )
        check = decision[TRAIN:CAL] == np.isin(codes[0][TRAIN:], [1, 2])
        calibration_ok = m.timing.interval(int(check.sum()), len(check))["lower"] >= 0.75
    armed = valid & certain & (decision == parity) & calibration_ok
    truth = np.isin(codes[1], [1, 2]).astype(int)
    out = dict(
        calibrated=bool(calibration_ok),
        direct_correct=int(((parity[CAL:] == truth) & valid[CAL:]).sum()),
        optical_correct=int((decision[CAL:] == truth).sum()) if calibration_ok else None,
        clipped=int((late.clipped | clip)[CAL:].sum()),
        armed=int(armed[CAL:].sum()),
        mean_starting_centers=float(late.starting[CAL:].mean()),
        max_release_excess=int((late.detected + late.remaining - late.after_write).max()),
        emitted=float(x[CAL:].sum() / n),
        stored_branch=float(x[CAL:].sum() * split / n),
    )
    return out, decision[CAL:], armed[CAL:], truth


def dispatch(cfg, decision, armed, goal, seed, mode, *, local=True, capture=False):
    """A final two-slot optical address travels with each dummy token."""
    if mode not in ("stable", "crossed", "late", "relabel", "after", "duplicate", "lost"):
        raise ValueError("Invalid routing challenge")
    rng = np.random.default_rng(seed)
    t = cfg["tile"]
    n = len(decision)
    ports = m.guarded.route(cfg, decision, armed, seed + 1, "stable")
    if mode in ("crossed", "relabel"):
        ports = ports[:, ::-1]
    args = dict(
        tagged=True,
        labels_reversed=mode == "relabel",
        crossed=mode in ("crossed", "relabel"),
        repeats=1,
        transmission=float(mode != "lost"),
    )
    pre = m.return_check.readback(ports, cfg, rng, **args)
    arrived = ports.copy()
    if mode == "late":
        arrived[n // 2 :] = arrived[n // 2 :, ::-1]
    if mode == "duplicate":
        arrived = np.repeat(arrived.any(1, keepdims=True), 2, axis=1)
    if local:
        # Physical identity is assumed independent of the witness harness.
        symbol = decision[:, None] == np.arange(2)
        signal = arrived.astype(float) + cfg["budget"]["command_neighbor_ratio"] * arrived[:, ::-1]
        mu = t["background_e"] + t["leakage_e"] * signal[:, :, None] * symbol[:, None, :]
        raw = rng.poisson(mu)
        match = m.guarded.endpoints(raw + rng.normal(0, t["read_noise_e"], raw.shape), t)
        arrived &= match & (raw < t["well_e"]).all(2)
    if mode == "after":
        arrived = arrived[:, ::-1]
    post = m.return_check.readback(arrived, cfg, rng, **args)
    sent, trip = m.return_check.interlock(pre, post, decision, t, armed)
    output = arrived & sent[:, None]
    if capture:
        return output, sent, trip
    stats = m.guarded.score_routes(output, decision, goal)
    return dict(
        ok=stats["correct"]["count"],
        wrong=stats["wrong_goal"]["count"],
        quiet=stats["quiet"]["count"],
        lower=stats["correct"]["lower"],
        trips=int(trip.sum()),
        sent=int(sent.sum()),
        local_bins=int(2 * sent.sum()) if local else 0,
    )


def trial(
    b,
    t,
    waves,
    seed,
    *,
    power=1.0,
    background=1.0,
    idle=0.0,
    survival=1.0,
    n=1024,
    reset=False,
    fault=None,
):
    if not 0 < background <= 1 or not 0 <= survival <= 1:
        raise ValueError("Invalid loss")
    t = replace(t, background_e=t.background_e * background)
    budget = m.duplex.brightness(
        b.device, b.scope, b.values["particle_diameter_m"], t, read_scale=power
    )
    budget["emitted_per_bin"] *= survival
    cfg = dict(tile=asdict(t), budget=budget)
    out, d, a, truth = receive(cfg, waves, seed, n=n, idle=idle, reset=reset, fault=fault)
    routes = {
        name: dispatch(cfg, d, a, truth, seed + 10 + i * 2, name)
        for i, name in enumerate(
            ("stable", "crossed", "late", "relabel", "after", "duplicate", "lost")
        )
    }
    routes["late_no_local"] = dispatch(cfg, d, a, truth, seed + 14, "late", local=False)
    write = 4 * WIDTH * DT * budget["read_power_intercepted_w"]
    period = 2 * WIDTH * DT + 2 * GAP + BINS * DT + idle
    return dict(
        seed=seed,
        n=n,
        units=t.units,
        split=t.memory_fraction,
        read_scale=power,
        background_fraction=background,
        idle_s=idle,
        reset=reset,
        fault=fault,
        survival=survival,
        write_j=write,
        calibration_write_j=write * CAL,
        acquisition_period_s=period,
        calibration_s=period * CAL,
        routes=routes,
        **out,
    )


def run():
    b, t = m.design()
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    cases = [
        {},
        dict(power=0.5, idle=0.01),
        dict(idle=0.01),
        dict(background=1 / 16),
        dict(background=1 / 16, idle=0.003),
        dict(background=1 / 16, idle=0.003, survival=0.7),
        dict(background=1 / 16, idle=0.003, reset=True),
        dict(background=1 / 16, idle=0.003, fault="blank"),
        dict(background=1 / 16, idle=0.003, fault="double"),
    ]
    rows = []
    for seed in (170000, 170100, 170200):
        for opts in cases:
            r = trial(b, t, waves, seed, **opts)
            rows.append(r)
            print(
                seed,
                opts,
                r["optical_correct"],
                r["routes"]["stable"]["ok"],
                r["routes"]["stable"]["wrong"],
                flush=True,
            )
        rows.append(trial(b, replace(t, side=1), waves, seed, background=1 / 16, idle=0.003))
    m.temporal.save(
        "continuous17",
        dict(
            candidate="17",
            physical_test_ready=False,
            scope="Continuous synthetic optical stream and inert dummy loads",
            results=rows,
        ),
        [
            m.BASE,
            m.PROFILES,
            m.FIXTURE,
            Path(__file__),
            *[
                Path(x.__file__)
                for x in (
                    m,
                    stream,
                    m.guarded,
                    m.duplex,
                    m.afterglow,
                    m.temporal,
                    m.interferometer,
                    m.return_check,
                    m.route_check,
                    m.timing,
                )
            ],
        ],
    )


if __name__ == "__main__":
    run()
