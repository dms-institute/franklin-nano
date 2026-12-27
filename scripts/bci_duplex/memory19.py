"""Offline attribution experiment for Candidate 18. Never commands an output."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import delayed_readout as readout

from . import joint18 as j
from .joint18 import bench, c, m

SEEDS = (190000, 190100, 190200)
SIDES = (1, 4, 8, 12, 16, 20)
CAPTURE = m.ROOT / "joint18" / "capture.npz"
TRAIN = slice(None, c.TRAIN)
GATE = j.DEVICE


def schedule(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.permutation(np.arange(n) % 4) for n in (c.TRAIN, c.CAL - c.TRAIN, j.N - c.CAL)]
    )


def inputs(waves, seed, code, mode):
    rng = np.random.default_rng(seed + 1)
    x = np.ones((j.N, 2, 2, c.WIDTH))
    for lo, hi, choices in ((0, c.CAL, waves[:4]), (c.CAL, j.N, waves[4:])):
        rows = np.arange(lo, hi)
        for k in range(2):
            wave = choices[
                rng.integers(len(choices), size=len(rows)),
                rng.integers(choices.shape[1], size=len(rows)),
            ]
            x[rows, k, (code[rows] >> k) & 1] = wave
            if lo and k == 0 and mode in ("blank", "double"):
                x[rows, k] = 1.0 if mode == "blank" else wave[:, None, :]
    if mode == "loss":
        x[j.HOLD] *= 0.7
    return x


def late_gate(x, training_codes, seed):
    """Use a fixed offset and gain. The external gate sees only two delayed readings."""
    means = x[TRAIN].mean(0)
    if (means <= 0).any():
        raise ValueError("No detector reference")
    diff = x[:, 0] - x[:, 1] * (means[0] / means[1])
    offset = sum(diff[TRAIN][training_codes == s].mean() for s in (0, 3)) / 2
    signal = diff - offset
    try:
        span, cut = m.temporal.calibrate(
            np.column_stack((signal[TRAIN], np.zeros(c.TRAIN))), training_codes
        )
    except ValueError:
        return None
    drive = GATE.half_wave_v * signal / span
    read = GATE.sequence(drive[:, None], np.random.default_rng(seed), reset=True)[0][:, 0]
    threshold = (GATE.transmission(GATE.half_wave_v * cut / span) - GATE.floor) / (1 - GATE.floor)
    return read < threshold, abs(read - threshold) >= 0.12, float(abs(drive).max())


def score(x, code, seed, *, invalid=False):
    truth = np.isin(code, (1, 2))

    def linear(data):
        model = readout.LinearReadout.fit(data[TRAIN], truth[TRAIN])
        prediction = model.predict(data[j.HOLD])
        return int((prediction == truth[j.HOLD]).sum())

    stats = dict(
        linear_one_port=None if invalid else linear(x[:, :1]),
        linear_both=None if invalid else linear(x),
        attempts=j.N - c.CAL,
        calibrated=False,
        gate_correct=None,
        accepted_correct=0,
        accepted_wrong=0,
        invalid_accepted=0,
        peak_v=None,
    )
    result = late_gate(x, code[TRAIN], seed)
    if result is None:
        return stats
    decision, certain, peak = result
    check = int((decision[j.CHECK] == truth[j.CHECK]).sum())
    passed = m.timing.interval(check, c.CAL - c.TRAIN)["lower"] >= 0.75
    eligible = certain[j.HOLD] & passed
    correct = decision[j.HOLD] == truth[j.HOLD]
    stats.update(
        calibrated=bool(passed),
        check_correct=check,
        gate_correct=None if invalid else int(correct.sum()),
        peak_v=peak,
    )
    if invalid:
        stats.update(invalid_accepted=int(eligible.sum()))
    else:
        stats.update(
            accepted_correct=int((eligible & correct).sum()),
            accepted_wrong=int((eligible & ~correct).sum()),
        )
    return stats


def trial(t, z, bank, waves, seed, mode):
    if mode not in ("normal", "reset", "blank", "double", "loss", "shuffled"):
        raise ValueError("Unknown input condition")
    code = schedule(seed)
    x = inputs(waves, seed, code, mode) * z["memory_input_per_bin"]
    if mode == "shuffled":
        shuffled = np.random.default_rng(seed + 4).permutation(j.N - c.CAL)
        x[j.HOLD, 0] = x[j.HOLD, 0][shuffled]
    stream = c.stream.acquire(
        bank,
        x,
        c.DT,
        c.GAP,
        c.BINS,
        bench.IDLE,
        z["detection_fraction"],
        z["image_fractions"],
        asdict(t),
        np.random.default_rng(seed + 2),
        reset=mode == "reset",
    )
    if stream.clipped.any():
        raise ValueError("Clipped stream")
    measured = stream.counts * np.array([1.02, 0.98])
    return dict(
        seed=seed,
        mode=mode,
        units=t.units,
        span_m=z["size_m"],
        mean_starting=float(stream.starting[j.HOLD].mean()),
        detected_per_pair=float(stream.detected[j.HOLD].sum(1).mean()),
        **score(measured, code, seed + 3, invalid=mode in ("blank", "double")),
    )


def bound(t, z, bank, waves, *, ideal=False, reset=False):
    flux = z["memory_input_per_bin"]
    profiles = waves[4:].reshape(-1, c.WIDTH)
    collection = 1.0 if ideal else z["detection_fraction"] * sum(z["image_fractions"])
    ceiling = readout.delayed_ceiling(
        bank,
        profiles * flux,
        np.full(c.WIDTH, flux),
        c.DT,
        c.GAP,
        c.BINS * c.DT,
        collection,
        reset=reset,
    )
    return dict(
        units=t.units,
        profiles=ceiling.size,
        ideal=ideal,
        reset=reset,
        collection=collection,
        mean_upper=float(ceiling.mean()),
        max_upper=float(ceiling.max()),
    )


def original():
    """Run the fixed readouts on the exact recorded delayed readings from Candidate 18."""
    ref = CAPTURE.with_name("reference.npz")
    info = j.analyse(CAPTURE, ref, synthetic=True)
    if not info["screen"]:
        raise ValueError("Reference capture failed the original joint screen")
    with np.load(CAPTURE, allow_pickle=False) as raw:
        return dict(original=info, gate_seed=190999, **score(raw["late_e"], raw["code"], 190999))


def run():
    b, base = m.design()
    tile = replace(base, spacing_m=11e-6, memory_fraction=0.6)
    if asdict(tile) != j.design()[0]:
        raise ValueError("Joint geometry changed")
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    rows = []
    limits = []
    for side in SIDES:
        t = replace(tile, side=side)
        z = m.optics(b, t)
        bank = replace(m.guarded.BANK, centers=t.units * 2000)
        limits.append(bound(t, z, bank, waves))
        if side == 1:
            limits.extend(
                [bound(t, z, bank, waves, ideal=True), bound(t, z, bank, waves, reset=True)]
            )
        modes = ["normal"]
        if side in (1, 20):
            modes += ["reset", "shuffled"]
        if side == 20:
            modes += ["loss", "blank", "double"]
        for mode in modes:
            for seed in SEEDS:
                r = trial(t, z, bank, waves, seed, mode)
                rows.append(r)
                print(
                    r["units"],
                    seed,
                    mode,
                    r["linear_both"],
                    r["gate_correct"],
                    r["accepted_correct"],
                    r["accepted_wrong"],
                    r["invalid_accepted"],
                    flush=True,
                )
    sources = [
        Path(mod.__file__)
        for mod in (
            j,
            bench,
            c,
            m,
            readout,
            m.gated,
            c.stream,
            m.afterglow,
            m.guarded,
            m.temporal,
            m.interferometer,
            m.timing,
            m.duplex,
            m.pc,
            m.route_check,
            m.return_check,
            j.iso,
        )
    ]
    m.temporal.save(
        "memory19",
        dict(
            candidate="19",
            source="simulation",
            physical_test_ready=False,
            scope="Two delayed readings with frozen affine readout or external gate. No actuation.",
            seed_offsets=dict(schedule=0, profiles=1, storage=2, gate=3, shuffle=4),
            template=asdict(tile),
            bank_at_400=asdict(m.guarded.BANK),
            results=rows,
            bounds=limits,
            paired=original(),
        ),
        [
            Path(__file__),
            m.BASE,
            m.FIXTURE,
            m.PROFILES,
            CAPTURE,
            CAPTURE.with_name("reference.npz"),
            *sorted(j.iso.OUT.iterdir()),
            *sources,
        ],
    )


if __name__ == "__main__":
    run()
