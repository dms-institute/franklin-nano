"""Isolated two-port optical continuity check on a hypothetical dummy load."""

import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import timing

from . import bench

ROOT = Path("runs/bci_duplex")


def identify(counts, background, signal, well):
    """Two sequential pilot samples, one per input, two independent output taps."""
    x = np.asarray(counts, float)
    if (
        x.ndim != 3
        or x.shape[1:] != (2, 2)
        or not np.isfinite(x).all()
        or not np.isfinite([background, signal, well]).all()
        or background < 0
        or signal <= 0
        or well <= 0
    ):
        raise ValueError("Expected finite pilot matrices and calibrated levels")
    high = x.argmax(axis=2)
    diff = abs(x[:, :, 0] - x[:, :, 1])
    admissible = (x.max(axis=2) - background >= 0.50 * signal) & (diff >= 0.35 * signal)
    valid = admissible.all(1) & (high[:, 0] != high[:, 1]) & (x.max(axis=(1, 2)) < well)
    return valid, high[:, 0].astype(bool)


def run(n=65536):
    prior = ROOT / "reuse_heldout.json"
    prev = json.loads(prior.read_bytes())
    t = prev["tile"]
    bg, sig = t["background_e"], t["leakage_e"]
    spill = prev["base"]["command_neighbor_ratio"]
    result = {}
    for i, name in enumerate(
        ("stable", "dim", "blocked", "same_port", "clipped", "stale", "unobserved_swap")
    ):
        seed = 93001 + i
        rng = np.random.default_rng(seed)
        route = rng.integers(0, 2, n).astype(bool)
        path = np.broadcast_to([[1.0, spill], [spill, 1.0]], (n, 2, 2)).copy()
        path[route] = path[route, :, ::-1]
        if name == "same_port":
            path[:, 1] = path[:, 0]
        scale = {"dim": 0.2, "blocked": 0.0, "clipped": 30.0}.get(name, 1.0)
        measured = rng.poisson(bg + scale * sig * path)
        adc = measured + rng.normal(0, t["read_noise_e"], path.shape)
        accept, pred = identify(adc, bg, sig, t["well_e"])
        accept &= (measured < t["well_e"]).all(axis=(1, 2))
        # Hidden faults outside the monitored path can still invalidate a correct pilot.
        if name == "stale":
            route ^= rng.random(n) < 0.01
        if name == "unobserved_swap":
            route = ~route
        wrong = accept & (pred != route)
        result[name] = dict(
            seed=seed,
            accepted=timing.interval(int(accept.sum()), n),
            wrong_per_attempt=timing.interval(int(wrong.sum()), n),
            wrong_given_accepted=timing.interval(int(wrong.sum()), int(accept.sum())),
        )
    return dict(
        physical_validation=False,
        candidate="09-routing",
        cases=result,
        pilot_s=2 * t["exposure_s"],
        assumed_signal_e=sig,
        assumed_background_e=bg,
        assumed_spill=spill,
        source_sha256={
            str(p.resolve().relative_to(Path.cwd())): bench.digest(p)
            for p in (prior, Path(__file__), Path(timing.__file__))
        },
    )


if __name__ == "__main__":
    r = run()
    p = ROOT / "route_check.json"
    bench.save(p, r)
    p.with_suffix(".sha256").write_text(bench.digest(p) + "  " + p.name + "\n")
    for name, row in r["cases"].items():
        print(name, row["accepted"]["count"], row["wrong_per_attempt"]["count"])
