"""Combined held-out check. Calibrate once, then score every block against intent."""

import hashlib
import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.timing import calibrate_reference, capture, interval

from physical_agent.hardware.nano_microscope import Bench

from . import library, trial
from .shared import OFFSETS, OUTPUT, TILE, charge_states, classify, tap


def intent(records, name):
    """Require the requested number, site, order and interval, even on a Bio miss."""
    first = records["first_site"]
    live = np.zeros_like(records["truth_s"], dtype=bool)
    if name == "dual":
        live[:] = True
    elif name == "actuated":
        live[np.arange(len(live)), first] = True
    elif name != "blank":
        raise ValueError("Unknown task")
    truth = records["truth_s"]
    pred = records["prediction_s"]
    valid = (live == np.isfinite(truth)).all(1) & ~records["clipped"]
    valid &= np.where(live, abs(pred - truth) <= 25e-6, ~np.isfinite(pred)).all(1)
    if name == "dual":
        sign = 1 - 2 * first
        actual = sign * (truth[:, 1] - truth[:, 0])
        measured = sign * (pred[:, 1] - pred[:, 0])
        valid &= (abs(actual - library.DELAY) <= 25e-6) & (abs(measured - library.DELAY) <= 25e-6)
        valid &= abs(measured - actual) <= 25e-6
    return valid


def run(seed=48012, n=256):
    raw = OUTPUT.with_name("clock.json").read_bytes()
    plan = {(a, b): d for a, b, d in json.loads(raw)["plan_s"]}
    b = Bench()
    cat = library.build(b, TILE, pair_clock=plan)
    budget = brightness(b.device, b.scope, b.values["particle_diameter_m"], TILE)
    optical, reader = cat.observations(b, TILE, budget)
    scale = 0.9
    correction = calibrate_reference(TILE, np.random.default_rng(seed), reference_scale=scale)
    result = dict(
        physical_validation=False,
        clock_sha256=hashlib.sha256(raw).hexdigest(),
        seed=seed,
        scale=scale,
        estimate=correction,
        n=n,
        conditions={},
    )

    def batch(key, count):
        rng = np.random.default_rng([key, 99])
        blocks, labels, passed = [], [], []

        def observe(source, leakage, shifts):
            idx = np.rint((shifts + 0.0069) / library.DT).astype(int)[:, None] + OFFSETS

            def window(a):
                return np.take_along_axis(a, idx[:, None, :], axis=2)

            photons = tap(window(source), TILE, budget)
            # Same reference drift and correction on the tap and timing receiver.
            signal = photons.transpose(0, 2, 1) * TILE.quantum_efficiency
            leak = window(leakage) * TILE.memory_fraction / (1 - TILE.memory_fraction)
            counts, clipped = capture(
                signal, leak, TILE, rng, reference_scale=scale, correction=correction
            )
            if clipped.any():
                raise ValueError("Tap clipped")
            blocks.append(
                counts[:, :, 100:].transpose(0, 2, 1).reshape(len(counts), 20, 10, 2).sum(2)
            )

        for name, mult in (("blank", 1), ("actuated", 2), ("dual", 1)):
            stats, records, _ = trial.run_condition(
                cat,
                optical,
                reader,
                b,
                TILE,
                budget,
                name,
                True,
                mult * count,
                key,
                observe=observe,
                reference_scale=scale,
                correction=correction,
            )
            labels.append(np.full(mult * count, name == "actuated"))
            passed.append(intent(records, name))
            if key == seed + 2:
                result["conditions"][name] = stats
        return np.concatenate(blocks), np.concatenate(labels), np.concatenate(passed)

    train, y, _ = batch(seed + 1, n // 2)
    test, labels, valid = batch(seed + 2, n)
    x = charge_states(np.concatenate((train, test)), len(y))
    correct = classify(x, y, len(y)) == labels
    for name, sl in (
        ("blank", slice(0, n)),
        ("actuated", slice(n, 3 * n)),
        ("dual", slice(3 * n, None)),
        ("all", slice(None)),
    ):
        result[name] = {
            k: interval(v[sl].sum(), len(v[sl]))
            for k, v in (("xor", correct), ("timing", valid), ("joint", correct & valid))
        }
        print(name, result[name]["joint"], flush=True)
    return result


if __name__ == "__main__":
    r = run()
    r["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.with_name("joint.json").write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
