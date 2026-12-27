"""Candidate 06: same detector samples for timing, digital and optical computation."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.timing import calibrate_reference

from physical_agent.hardware.nano_microscope import Bench

from . import library, trial
from .clock_check import fit_clock
from .joint import intent
from .photonic import MZM, assess, geometry
from .shared import OFFSETS, OUTPUT, classify


def features(data, shifts):
    idx = np.rint((shifts + 0.0069) / library.DT).astype(int)[:, None] + OFFSETS[100:200]
    if idx.min() < 0 or idx.max() >= data.shape[2]:
        raise ValueError("Missing detector samples")
    windows = np.take_along_axis(data, idx[:, None, :], axis=2)
    return windows[:, :, 50:].sum(2) - windows[:, :, :50].sum(2)


def batch(cat, b, t, budget, n, key, correction):
    optical, reader = cat.observations(b, t, budget)
    x, labels, valid, calls = [], [], [], []
    timing = {}

    def sample(data, shifts):
        x.append(features(data, shifts))

    for name, mult in (("blank", 1), ("actuated", 2), ("dual", 1)):
        timing[name], records = trial.run_condition(
            cat,
            optical,
            reader,
            b,
            t,
            budget,
            name,
            True,
            mult * n,
            key,
            observe_counts=sample,
            reference_scale=0.9,
            correction=correction,
        )[:2]
        labels.append(np.full(mult * n, name == "actuated"))
        valid.append(intent(records, name))
        calls.append(np.logical_xor(*np.isfinite(records["prediction_s"]).T))
    return (*[np.concatenate(a) for a in (x, labels, valid, calls)], timing)


def run(seed=61010, n=160, levels=(1.0, 0.8, 0.65, 0.5)):
    b = Bench()
    t = replace(geometry(b), memory_fraction=0.0)

    def budget(scale):
        return brightness(b.device, b.scope, b.values["particle_diameter_m"], t, read_scale=scale)

    correction = calibrate_reference(t, np.random.default_rng(seed), reference_scale=0.9)
    base = library.build(b, t)
    ref = budget(0.8)
    optical, reader = base.observations(b, t, ref)
    _, cal, _ = trial.run_condition(
        base,
        optical,
        reader,
        b,
        t,
        ref,
        "dual",
        True,
        384,
        seed + 1,
        reference_scale=0.9,
        correction=correction,
    )
    plan = fit_clock(base, cal)
    cat = library.build(b, t, pair_clock=plan)
    train, y, *_ = batch(cat, b, t, ref, 128, seed + 2, correction)
    zero = train[:128].mean(0)
    span = (train[y] - zero).sum(1).mean()
    if span <= 0:
        raise ValueError("No single-site response")
    report = dict(
        candidate="06",
        seed=seed,
        n_per_code=n,
        physical_validation=False,
        calibration_scale=0.8,
        monitor_estimate=correction,
        tile=asdict(t),
        clock_s=[[a, g, d] for (a, g), d in plan.items()],
        base=budget(1.0),
        runs={},
    )

    def drive(x):
        return (x[:, 1:] - x[:, :1]) * MZM.half_wave_v

    normalized = (train - zero) / span
    trained, _ = MZM.sequence(drive(normalized), np.random.default_rng(seed + 3))
    for scale in levels:
        power = budget(scale)
        test, labels, valid, calls, timing = batch(cat, b, t, power, n, seed + 4, correction)
        # Known attenuation compensation. No labels or held-out statistics.
        x = (test * 0.8 / scale - zero) / span
        v = drive(x)
        z, peak = MZM.sequence(v, np.random.default_rng(seed + 5))
        score = {}
        for name, pred in (
            ("event_xor", calls),
            ("product", classify(np.vstack((normalized, x)), y, len(y), quadratic=True)),
            ("one_pass", classify(np.vstack((trained, z)), y, len(y))),
        ):
            score[name] = assess(pred, labels, valid)
        report["runs"][str(scale)] = dict(
            scores=score,
            timing=timing,
            direct_e=power["direct_e"],
            read_j_per_two_site_block=2 * power["read_power_intercepted_w"] * library.BLOCK,
            carrier_j=MZM.laser_w * MZM.gate_s,
            peak_drive_v=peak,
            mean_square_drive_v2=float(np.mean(v * v)),
        )
        print(
            scale,
            [
                (name, r["dual"]["joint"]["rate"], r["all"]["joint"]["rate"])
                for name, r in score.items()
            ],
            flush=True,
        )
    return report


if __name__ == "__main__":
    r = run(seed=62010, n=512, levels=(0.65, 0.8))
    r["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.with_name("reuse_heldout.json").write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
    )
