"""Calibrate a simulated pair clock from noisy detector estimates only."""

import hashlib
import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.timing import interval

from physical_agent.hardware.nano_microscope import Bench

from . import library, trial
from .shared import OUTPUT, TILE


def fit_clock(catalog, records):
    """Index fixed site identities by their catalog keys. Never read true spike times."""
    shifts = records["command_origin_s"]
    fitted = []
    for role in ("first", "second"):
        offsets = {}
        for gain in library.GAINS:
            mask = (records["codes"] == catalog.index((role, gain))) & ~records["clipped"][:, None]
            latency = (records["prediction_s"] - shifts[:, None])[mask]
            latency = latency[np.isfinite(latency)]
            if len(latency) < 10:
                raise ValueError("Insufficient clock calibration data")
            offsets[gain] = float(np.median(latency))
        fitted.append(offsets)
    left, right = fitted
    slope = np.median([(right[g] - left[g]) / library.DELAY for g in library.GAINS])
    if not 0.1 < slope < 2:
        raise ValueError("Unidentifiable timing response")
    return {
        (a, b): float(
            np.round((library.DELAY + (library.DELAY - (right[b] - left[a])) / slope) / 10e-6)
            * 10e-6
        )
        for a in left
        for b in right
    }


def measure(records):
    sign = 1 - 2 * records["first_site"]
    truth = records["truth_s"]
    predicted = records["prediction_s"]
    actual = sign * (truth[:, 1] - truth[:, 0])
    read = sign * (predicted[:, 1] - predicted[:, 0])
    good = abs(actual - library.DELAY) <= 25e-6
    seen = (abs(read - library.DELAY) <= 25e-6) & (abs(read - actual) <= 25e-6)
    hit = (abs(predicted - truth) <= 25e-6).all(1) & ~records["clipped"]
    return dict(
        reversed=int((actual <= 0).sum()),
        actual=interval(good.sum(), len(good)),
        joint=interval((good & seen & hit).sum(), len(good)),
        gap_quantiles_s=np.quantile(actual, [0, 0.5, 1]).tolist(),
    )


def run(n=384, seed=47001):
    bench = Bench()
    budget = brightness(bench.device, bench.scope, bench.values["particle_diameter_m"], TILE)

    def sample(cat, seed):
        optical, reader = cat.observations(bench, TILE, budget)
        return trial.run_condition(
            cat, optical, reader, bench, TILE, budget, "dual", True, n, seed
        )[1]

    base = library.build(bench, TILE)
    plan = fit_clock(base, sample(base, seed))
    fixed = library.build(bench, TILE, pair_clock=plan)
    result = dict(
        seed=seed,
        n=n,
        physical_validation=False,
        plan_s=[[a, b, d] for (a, b), d in plan.items()],
        raw=measure(sample(base, seed + 1)),
        corrected=measure(sample(fixed, seed + 1)),
    )
    print(result["raw"], result["corrected"], flush=True)
    return result


if __name__ == "__main__":
    r = run()
    r["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.with_name("clock.json").write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
