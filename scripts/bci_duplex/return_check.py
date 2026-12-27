"""Candidate 14. Independent optical witness at two inert dummy loads."""

from pathlib import Path

import numpy as np

from . import guarded, route_check, temporal


def observe(ports, cfg, rng, *, crossed=False, transmission=1.0):
    """Return detector measurements only. The controller never sees the load state."""
    x = np.asarray(ports)
    if x.dtype != bool or x.ndim != 2 or x.shape[1] != 2 or not 0 <= transmission <= 1:
        raise ValueError("Invalid two-load plant or transmission")
    t = cfg["tile"]
    leak = cfg["budget"]["command_neighbor_ratio"]
    levels = x.astype(float) + leak * x[:, ::-1]
    if crossed:
        levels = levels[:, ::-1]
    raw = rng.poisson(t["background_e"] + transmission * t["leakage_e"] * levels)
    adc = np.minimum(raw, t["well_e"]) + rng.normal(0, t["read_noise_e"], raw.shape)
    return np.where(raw >= t["well_e"], np.nan, adc)


def readback(ports, cfg, rng, *, tagged, repeats, labels_reversed, **options):
    """A fixed time slot identifies each load independently of the return wiring."""
    if repeats < 1 or not isinstance(repeats, int) or labels_reversed and not tagged:
        raise ValueError("Invalid witness configuration")
    total = np.zeros(ports.shape, float)
    for _ in range(repeats):
        if not tagged:
            total += observe(ports, cfg, rng, **options)
            continue
        # One bright slot per active load. Check all four channel/slot pairs.
        for slot in range(2):
            mask = np.arange(2) == (slot ^ int(labels_reversed))
            adc = observe(ports & mask, cfg, rng, **options)
            total[:, slot] += adc[:, slot]
            other = adc[:, 1 - slot]
            t = cfg["tile"]
            invalid = (
                ~np.isfinite(other)
                | (other >= t["well_e"])
                | (other > t["background_e"] + 0.5 * t["leakage_e"])
            )
            total[invalid] = np.nan
    return total / repeats


def confirmed(adc, request, tile):
    """Require positive evidence on one return and a quiet neighboring return."""
    x = np.asarray(adc, float)
    q = np.asarray(request)
    if x.ndim != 2 or x.shape[1] != 2 or q.shape != (len(x),) or not np.isin(q, [0, 1]).all():
        raise ValueError("Invalid return or request")
    level = (x - tile["background_e"]) / tile["leakage_e"]
    expected = q[:, None] == np.arange(2)
    return (
        np.isfinite(x).all(1)
        & (x < tile["well_e"]).all(1)
        & np.where(expected, level >= 0.65, level <= 0.5).all(1)
    )


def interlock(pre, post, request, tile, armed):
    """One record of feedback latency. A failed check latches until the run ends."""
    before = confirmed(pre, request, tile)
    after = confirmed(post, request, tile)
    eligible = np.asarray(armed)
    if eligible.dtype != bool or eligible.shape != before.shape or not len(before):
        raise ValueError("Invalid arm sequence")
    # A pre-check refusal is local to this trial. Only a dispatched load can trip.
    ready = eligible & before
    clear = np.logical_and.accumulate(~(ready & ~after))
    sent = ready & np.r_[True, clear[:-1]]
    return sent, sent & ~after


def screen(cfg, seed, mode, n=4096, *, tagged=False, repeats=1):
    if mode not in (
        "stable",
        "crossed",
        "common",
        "lost",
        "weak",
        "late",
        "duplicated",
        "relabeled",
    ):
        raise ValueError("Unknown witness fault")
    if n < 4 or n % 2:
        raise ValueError("Expected an even number of attempts")
    rng = np.random.default_rng(seed)
    q = rng.permutation(np.arange(n) % 2)
    armed = np.ones(n, bool)
    ports = guarded.route(cfg, q, armed, seed + 1, "stable")
    if mode in ("crossed", "common", "relabeled"):
        ports = ports[:, ::-1]
    if mode == "duplicated":
        ports = np.repeat(ports.any(1, keepdims=True), 2, axis=1)
    options = dict(
        tagged=tagged,
        repeats=repeats,
        labels_reversed=mode == "relabeled",
        crossed=mode in ("common", "relabeled"),
        transmission={"lost": 0, "weak": 0.7}.get(mode, 1.0),
    )
    pre = readback(ports, cfg, rng, **options)
    loads = ports.copy()
    if mode == "late":
        loads[n // 2 :] = loads[n // 2 :, ::-1]
    # Pre-sample potential responses for vectorization. Mask unsent records below.
    post = readback(loads, cfg, rng, **options)
    sent, trip = interlock(pre, post, q, cfg["tile"], armed)
    results = guarded.score_routes(loads & sent[:, None], q, q)
    results.update(
        mode=mode,
        seed=seed,
        attempts=n,
        tagged=tagged,
        repeats=repeats,
        pilot_bins=n * (1 + int(tagged)) * repeats,
        feedback_bins=int(sent.sum()) * (1 + int(tagged)) * repeats,
        first_alarm=int(np.flatnonzero(trip)[0]) if trip.any() else None,
        unmonitored_wrong=int((loads & (q[:, None] != np.arange(2))).any(1).sum()),
    )
    return results


if __name__ == "__main__":
    cfg, _, sources = temporal.load()
    cases = ["stable", "crossed", "common", "lost", "weak", "late", "duplicated"]
    rows = [screen(cfg, seed, case) for seed in (141000, 141100, 141200) for case in cases]
    for seed in (141000, 141100, 141200):
        rows.extend(screen(cfg, seed, case, tagged=True) for case in [*cases, "relabeled"])
        rows.append(screen(cfg, seed, "weak", tagged=True, repeats=32))
    for r in rows[-9:]:
        print(r["mode"], r["correct"]["count"], r["wrong_goal"]["count"], r["first_alarm"])
    temporal.save(
        "return_check",
        dict(
            candidate="14",
            dummy_loads_only=True,
            assumed_independent_return=True,
            first_alarm_index_base=0,
            results=rows,
        ),
        [
            sources[0],
            Path(__file__),
            *[
                Path(m.__file__)
                for m in (guarded, temporal, route_check, guarded.timing, temporal.bench)
            ],
        ],
    )
