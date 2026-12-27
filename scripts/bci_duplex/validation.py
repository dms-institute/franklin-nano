"""Fresh held-out calibration and delayed-memory checks for Candidate 04."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.timing import calibrate_reference

from physical_agent.hardware.nano_microscope import Bench

from . import learning, library
from .shared import BANK, OUTPUT, TILE, optical_counts, tap, timing_only


def delayed(budget, seeds=range(46100, 46124)):
    """Pay background for the entire gate. Read one accumulated count per channel."""
    seeds = list(seeds)
    light = learning.task_light(budget) / budget["memory_input_per_bin"]
    data = dict(seeds=seeds, modes={})

    def record(name, x, bins, product=False):
        sensor = replace(TILE, background_e=TILE.background_e * bins, exposure_s=bins * library.DT)
        runs = np.array(
            [
                learning.episode(x * sensor.quantum_efficiency, sensor, s, product=product)
                for s in seeds
            ]
        )
        data["modes"][name] = dict(
            phase_means=runs.mean(0).tolist(),
            adaptive=float(runs[:, 0].mean()),
            bins=bins,
            scores=runs.tolist(),
        )

    for mode, mix, model in (
        ("optical", 0.0, BANK),
        ("mixed", 0.1, BANK),
        ("dark", 0.0, replace(BANK, pair_yield=0.0)),
        ("no_pairs", 0.0, replace(BANK, pair_rate_s_inv=0.0)),
    ):
        collected = tap(light.transpose(0, 2, 1), TILE, budget, mix)
        emitted, _ = optical_counts(collected, model, substeps=16)
        record(mode, emitted[:, 8:14].sum(1), 6)
        if mode == "optical":
            record("late_direct", collected[:, 8:14].sum(1), 6)
            record("late_product", collected[:, 8:14].sum(1), 6, True)
            full = np.column_stack((collected[:, :6, 0].sum(1), collected[:, 8:14, 1].sum(1)))
            record("two_gates_product", full, 6, True)
            record("two_gates_linear", full, 6)
            reset = model.propagate(collected, library.DT, substeps=16, reset_at=8)
            channels = np.stack([reset["emitted"].sum(2), reset["paired"]], axis=2)
            record("reset", channels[:, 8:14].sum(1), 6)
    return data


def run(n=256, seed=46000):
    bench = Bench()
    catalog = library.build(bench, TILE)
    budget = brightness(bench.device, bench.scope, bench.values["particle_diameter_m"], TILE)
    result = dict(
        physical_validation=False,
        seed=seed,
        n=n,
        calibration_samples=512,
        memory=delayed(budget),
        baseline_sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        timing={},
    )
    print({k: round(v["adaptive"], 4) for k, v in result["memory"]["modes"].items()}, flush=True)
    for i, scale in enumerate((0.9, 1.1)):
        rng = np.random.default_rng(seed + i + 1)
        est = calibrate_reference(TILE, rng, reference_scale=scale)
        checks = {}
        for name, correction in (("raw", 1.0), ("calibrated", est)):
            stats = timing_only(catalog, bench, TILE, budget, n, seed, scale, correction)
            checks[name] = stats
            print(
                scale,
                est,
                name,
                [v["stats"]["pair_recovery"]["rate"] for v in stats.values()],
                flush=True,
            )
        result["timing"][str(scale)] = dict(estimate=est, checks=checks)
    return result


if __name__ == "__main__":
    result = run()
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.with_name("validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
