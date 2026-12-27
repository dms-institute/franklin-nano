"""Synthetic paired records for the offline joint analyzer. No hardware access."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import joint18 as j
from . import matched as m
from .joint18 import bench, c, iso

OUT = m.ROOT / "joint18"
SEEDS = (181100, 181200, 181300)


def edge_target(budget):
    b, _ = m.design()
    charges = m.charge(b, budget)
    return np.array([charges["on_charge_c"], charges["off_charge_c"]])


def compact(sigma, shared):
    b, reference = m.design()
    t = replace(reference, memory_fraction=0.6, command_sigma_m=sigma)
    scale = t.beam()[0] / reference.beam()[0]
    if shared:
        t = replace(t, leakage_e=t.leakage_e * scale)
    return j.asdict(t), m.optics(b, t)


def capture(tile, budget, waves, seed, *, scale=1.0, fault=None):
    if not 0 < scale <= 1 or fault not in (None, "blank", "double", "bridge", "crossed", "stuck"):
        raise ValueError("Invalid rehearsal")
    rng = np.random.default_rng(seed)
    n = j.N
    code = j.schedule()
    x = np.ones((n, 2, 2, c.WIDTH))
    for start, end, pool in ((0, c.CAL, waves[:4]), (c.CAL, n, waves[4:])):
        for k in range(2):
            rows = np.arange(start, end)
            shape = pool[
                rng.integers(len(pool), size=len(rows)), rng.integers(pool.shape[1], size=len(rows))
            ]
            x[rows, k, (code[rows] >> k) & 1] = shape
            if start and k == 0 and fault in ("blank", "double"):
                x[rows, 0] = 1 if fault == "blank" else shape[:, None, :]
    x *= budget["emitted_per_bin"]
    x[c.CAL :] *= scale
    split = tile["memory_fraction"]
    own, cross = budget["image_fractions"]
    prompt = (1 - split) * budget["detection_fraction"] * (own * x + cross * x[:, :, ::-1])
    bg, sig = tile["background_e"], tile["leakage_e"]
    clipped = np.zeros(n, bool)

    def adc(signal):
        value = rng.poisson(bg + signal)
        clipped[:] |= (value >= tile["well_e"]).reshape(n, -1).any(1)
        return value + rng.normal(0, tile["read_noise_e"], signal.shape)

    direct = adc(prompt).mean(-1)
    bank = replace(m.guarded.BANK, centers=tile["reporters_per_unit"] * budget["units"])
    stream = c.stream.acquire(
        bank,
        x * split,
        c.DT,
        c.GAP,
        c.BINS,
        bench.IDLE,
        budget["detection_fraction"],
        budget["image_fractions"],
        tile,
        rng,
    )
    clipped |= stream.clipped
    late = stream.counts * [1.02, 0.98]
    drive, _, _, _ = j.receiver(direct, late, tile)
    gate = j.DEVICE.sequence(drive[:, None], rng, reset=True)[0][:, 0]
    d, armed, _, _ = j.decode(direct, late, gate, tile)
    spill = budget["command_neighbor_ratio"]
    hidden = rng.integers(2, size=n)
    sites = np.arange(2)
    pilot = adc(sig * np.where((sites[None, :, None] ^ hidden[:, None, None]) == sites, 1.0, spill))
    good, swap = m.route_check.identify(pilot, bg, sig, tile["well_e"])
    address = np.where(good & armed, d ^ swap, -1)
    ports = (address[:, None] >= 0) & ((address[:, None] ^ hidden[:, None]) == sites)

    def mixed(values):
        return values + spill * values[:, ::-1]

    symbols = d[:, None] == sites
    # Independent time tags discard the other return. Record selected channels.
    pre = adc(sig * ports)
    local = adc(sig * mixed(ports)[:, :, None] * symbols[:, None, :])
    accepted = m.guarded.endpoints(local, tile)
    ready = armed & good & m.return_check.confirmed(pre, d, tile) & (accepted == symbols).all(1)
    delivered = accepted & ready[:, None]
    if fault == "crossed":
        delivered = delivered[:, ::-1]
    post = adc(sig * delivered)
    # Smaller spots at fixed peak intensity reduce collected command energy.
    q = edge_target(budget)
    noise = rng.normal(0, bench.SD / np.sqrt(iso.BINS), (n, 2, 2, iso.BINS))
    transfer = mixed(delivered)
    if fault == "bridge":
        transfer = delivered.sum(1, keepdims=True) * np.ones((1, 2))
    if fault == "stuck":
        transfer[c.CAL :, 0] = 1
    # Simulate the latch chronologically. Only the controlled source goes dark.
    # An independent stuck load remains active through all later records.
    signal = transfer[:, :, None, None] * q[None, None, :, None] / iso.BINS
    active, uncertain = bench.measure((noise + signal).sum(3), q, bench.SD)
    trip = (
        (active != (symbols & ready[:, None])).any(1)
        | uncertain.any(1)
        | (ready & ~m.return_check.confirmed(post, d, tile))
    )
    clear = np.r_[True, np.logical_and.accumulate(~trip)[:-1]]
    signal[~clear] = 0
    if fault == "stuck":
        signal[~clear, 0] = q[:, None] / iso.BINS
    post[~clear] = adc(np.zeros_like(post))[~clear]
    return dict(
        row_id=np.arange(n),
        code=code,
        dropped=np.zeros(n, int),
        clipped=clipped.astype(int),
        slot_s=j.timestamps(),
        direct_e=direct,
        late_e=late,
        gate=gate,
        pilot_e=pilot,
        address=address,
        local_e=local,
        pre_e=pre,
        post_e=post,
        dispatch=np.where(ready & clear, d, -1),
        current_a=(noise + signal) / c.DT,
    )


def export(folder, raw, seed):
    spec, _, rows = iso.plan()
    base = iso.fixture_data(spec, rows, iso.verify(iso.OUT), seed + 1, "nominal")
    ids = dict(acquisition_id=np.asarray(f"simulation-{seed}"), source=np.asarray("simulation"))
    ref = folder / "reference.npz"
    file = folder / "capture.npz"
    np.savez_compressed(ref, **base, **ids)
    np.savez_compressed(
        file,
        **raw,
        **ids,
        fixture_id=base["fixture_id"],
        reference_sha256=np.asarray(m.pc.digest(ref)),
        plan_sha256=np.asarray(sha256(j.plan_bytes(j.design()[0])).hexdigest()),
    )
    return j.analyse(file, ref, synthetic=True)


def run():
    OUT.mkdir(exist_ok=True)
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    q = iso.plan()[0]["edge_target_c"]
    (OUT / "plan.json").write_bytes(j.plan_bytes(j.design()[0]))
    results = []
    for label, spacing, split, background, scale, fault in (
        ("wide", 11, 0.60, 1, 1, None),
        ("original_spacing", 5, 0.60, 1, 1, None),
        ("intermediate", 9, 0.60, 1, 1, None),
        ("original_split", 11, 0.20, 1, 1, None),
        ("lower_background", 11, 0.20, 1 / 16, 1, None),
        ("loss", 11, 0.60, 1, 0.70, None),
        ("severe_loss", 11, 0.60, 1, 0.4, None),
        *((f, 11, 0.60, 1, 1, f) for f in ("blank", "double", "bridge", "crossed", "stuck")),
    ):
        tile, budget = j.design(spacing * 1e-6, background, split)
        for seed in SEEDS:
            raw = capture(tile, budget, waves, seed, scale=scale, fault=fault)
            stats = j.assess(raw, tile, q)
            if label == "wide" and seed == SEEDS[0]:
                saved = export(OUT, raw, seed)
                if any(saved[k] != v for k, v in stats.items()):
                    raise ValueError("Round trip changed verdict")
            results.append(
                dict(
                    label=label,
                    seed=seed,
                    spacing_m=tile["spacing_m"],
                    background_fraction=background,
                    memory_fraction=split,
                    post_scale=scale,
                    fault=fault,
                    spill=budget["command_neighbor_ratio"],
                    **stats,
                )
            )
            print(
                label,
                seed,
                stats["correct"],
                stats["wrong"],
                stats["inconsistent"],
                stats["after_alarm"],
                stats["screen"],
                flush=True,
            )
    # Change command width without increasing the peak or reusing the wide edge target.
    for width in (1.25, 1.0, 0.9):
        for shared in (True, False):
            tile, budget = compact(width * 1e-6, shared)
            expected = edge_target(budget)
            for seed in SEEDS:
                raw = capture(tile, budget, waves, seed)
                stats = j.assess(raw, tile, expected)
                label = f"compact_{width}_{'shared' if shared else 'independent'}"
                results.append(
                    dict(
                        label=label,
                        seed=seed,
                        spacing_m=tile["spacing_m"],
                        background_fraction=1.0,
                        memory_fraction=tile["memory_fraction"],
                        post_scale=1.0,
                        fault=None,
                        spill=budget["command_neighbor_ratio"],
                        command_sigma_m=tile["command_sigma_m"],
                        leakage_e=tile["leakage_e"],
                        reference_c=expected.tolist(),
                        **stats,
                    )
                )
                print(label, seed, stats["correct"], stats["wrong"], stats["screen"], flush=True)
    sources = [
        Path(mod.__file__)
        for mod in (
            j,
            bench,
            c,
            iso,
            m,
            m.temporal,
            c.stream,
            m.pc,
            m.guarded,
            m.duplex,
            m.afterglow,
            m.interferometer,
            m.return_check,
            m.route_check,
            m.timing,
        )
    ]
    m.temporal.save(
        "joint18",
        dict(
            candidate="18",
            physical_test_ready=False,
            source="simulation",
            seed_schedule=j.SEED,
            reference_seed=SEEDS[0] + 1,
            results=results,
            example=saved,
        ),
        [
            Path(__file__),
            m.BASE,
            m.FIXTURE,
            m.PROFILES,
            *sources,
            *sorted(iso.OUT.iterdir()),
            *sorted(OUT.iterdir()),
        ],
    )


if __name__ == "__main__":
    run()
