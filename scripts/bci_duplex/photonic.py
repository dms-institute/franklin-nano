"""Candidate 05. Lower local reporter loading and a receiver-side optical loop."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.interferometer import Interferometer
from franklin_nano.simulation.optical_link.timing import calibrate_reference, capture, interval
from scipy.constants import c, h

from physical_agent.hardware.nano_microscope import Bench

from . import library, trial
from .clock_check import fit_clock
from .joint import intent
from .shared import OFFSETS, OUTPUT, TILE, classify, tap

MZM = Interferometer()


def geometry(bench, side=20):
    old = bench.scope
    bench.scope = replace(old, numerical_aperture=1.2, emission_wavelength_m=536e-9)
    # Scale background with collection solid angle and image area.
    factor = (4.8e-6 / TILE.bin_width_m) ** 2 * bench.scope.collection / old.collection
    tile = replace(
        TILE,
        side=side,
        reporters_per_unit=2000,
        pitch_m=220e-9,
        bin_width_m=4.8e-6,
        background_e=TILE.background_e * factor,
        leakage_e=TILE.leakage_e * factor,
    )
    fraction = TILE.units * TILE.actuator_fraction * TILE.beam()[0] / (tile.units * tile.beam()[0])
    return replace(tile, actuator_fraction=float(fraction))


def acquire(cat, b, t, budget, n, key, correction, *, flat=False):
    """Record tap voltages without exposing crossing times to the computer."""
    optical, reader = cat.observations(b, t, budget)
    if flat:
        optical = np.zeros_like(optical)
    rng = np.random.default_rng([key, 55])
    x, y, valid = [], [], []
    stats = {}

    def observer(source, leakage, shifts):
        idx = np.rint((shifts + 0.0069) / library.DT).astype(int)[:, None] + OFFSETS[100:200]

        def window(a):
            return np.take_along_axis(a, idx[:, None, :], axis=2)

        q = tap(window(source), t, budget).transpose(0, 2, 1) * t.quantum_efficiency
        leak = window(leakage) * t.memory_fraction / (1 - t.memory_fraction)
        data, clipped = capture(q, leak, t, rng, reference_scale=0.9, correction=correction)
        if clipped.any():
            raise ValueError("Clipped tap")
        x.append(data[:, :, 50:].sum(2) - data[:, :, :50].sum(2))

    for name, mult in (("blank", 1), ("actuated", 2), ("dual", 1)):
        stats[name], records, _ = trial.run_condition(
            cat,
            optical,
            reader,
            b,
            t,
            budget,
            name,
            True,
            n * mult,
            key,
            observe=observer,
            reference_scale=0.9,
            correction=correction,
        )
        valid.append(intent(records, name))
        y.append(np.full(n * mult, name == "actuated"))
    return np.concatenate(x), np.concatenate(y), np.concatenate(valid), stats


def assess(pred, y, valid):
    n = len(y) // 4
    out = {}
    for name, sl in (
        ("blank", slice(0, n)),
        ("single", slice(n, 3 * n)),
        ("dual", slice(3 * n, None)),
        ("all", slice(None)),
    ):
        ok = pred[sl] == y[sl]
        out[name] = {
            k: interval(v.sum(), len(v))
            for k, v in (("xor", ok), ("timing", valid[sl]), ("joint", valid[sl] & ok))
        }
    return out


def screen(source):
    # Optimistic monochromatic diffraction peak estimate for total received light.
    wave = 536e-9
    area = wave**2 / (np.pi * 1.2**2)
    power = source * h * c / (wave * library.DT)
    return dict(
        average_tap_w=float(power),
        peak_estimate_w_m2=float(power / area),
        mos2_ratio=float(power / area / 1770),
    )


def delayed(tile, budget, seeds):
    """Separate synthetic delayed XOR. Only the final optical sample is read out."""
    from .learning import task_light

    source = task_light(budget) / budget["memory_input_per_bin"]
    incident = tap(source.transpose(0, 2, 1), tile, budget) * tile.quantum_efficiency
    pulses = np.column_stack((incident[:, :6, 0].sum(1), incident[:, 8:14, 1].sum(1)))
    seeds = list(seeds)
    scores = {k: [] for k in ("loop", "reset", "digital", "late_only")}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        codes = np.concatenate([rng.permutation(np.arange(256) % 4) for _ in range(4)])
        y = (codes == 1) | (codes == 2)
        scale = rng.choice([0.94, 0.98, 1.02, 1.06], size=(len(y), 1))
        scale[:256] = 1.0
        charge = rng.poisson(pulses[codes] * scale + 6 * tile.background_e)
        if np.any(charge >= tile.well_e):
            raise ValueError("Input exceeded detector well")
        v = (
            charge + rng.normal(0, tile.read_noise_e, charge.shape) - 6 * tile.background_e
        ) / pulses.max()
        for key in scores:
            if key in ("loop", "reset"):
                state, _ = MZM.sequence(
                    v * MZM.half_wave_v, rng, feedback=-1.0, reset=key == "reset"
                )
                x = state[:, 1:]
            else:
                x = v if key == "digital" else v[:, 1:]
            pred = classify(x, y[:256], 256, quadratic=key == "digital")
            scores[key].append(float((pred == y[256:]).mean()))
    return dict(seeds=seeds, mean={k: float(np.mean(a)) for k, a in scores.items()}, runs=scores)


def run(seed=53001, n=384):
    b = Bench()
    t = geometry(b)
    budget = brightness(b.device, b.scope, b.values["particle_diameter_m"], t)
    estimate = calibrate_reference(t, np.random.default_rng(seed), reference_scale=0.9)
    base = library.build(b, t)
    optical, reader = base.observations(b, t, budget)
    _, cal, _ = trial.run_condition(
        base,
        optical,
        reader,
        b,
        t,
        budget,
        "dual",
        True,
        384,
        seed + 1,
        reference_scale=0.9,
        correction=estimate,
    )
    plan = fit_clock(base, cal)
    cat = library.build(b, t, pair_clock=plan)
    train, y, _, _ = acquire(cat, b, t, budget, 128, seed + 2, estimate)
    test, labels, valid, stats = acquire(cat, b, t, budget, n, seed + 3, estimate)
    # Equal linear gain for both inputs, fixed from blank and single training blocks.
    zero = train[:128].mean(0)
    span = (train[y] - zero).sum(1).mean()
    if span <= 0:
        raise ValueError("No positive single-site response")
    features = (np.concatenate([train, test]) - zero) / span
    result = dict(
        candidate="05",
        seed=seed,
        n_per_code=n,
        physical_validation=False,
        tile=asdict(t),
        budget=budget,
        scope_na=b.scope.numerical_aperture,
        estimate=estimate,
        mzm=asdict(MZM),
        span_e=float(span),
        zero_e=zero.tolist(),
        clock_s=[[a, b, d] for (a, b), d in plan.items()],
        timing=stats,
        actuation=library.actuation_report(base),
        scores={},
        absorber=screen(
            2
            * sum(budget["direct_e"])
            * t.memory_fraction
            / (1 - t.memory_fraction)
            / t.quantum_efficiency,
        ),
    )

    def report(name, z, peak=None, product=False):
        pred = classify(z, y, len(y), quadratic=product)
        s = assess(pred, labels, valid)
        result["scores"][name] = dict(results=s, peak_drive_v=peak)
        print(name, [round(s[k]["joint"]["rate"], 4) for k in s], flush=True)

    report("linear", features)
    report("digital", features, product=True)
    # Negative feedback limits voltage excursions. All stress tests use
    # identical nominal training observations and frozen linear readout.
    nominal, train_peak = MZM.sequence(
        features[: len(y)] * MZM.half_wave_v, np.random.default_rng(seed + 4), feedback=-1.0
    )
    for name, params in (
        ("optical", {}),
        ("reset", dict(reset=True)),
        ("feedback_loss", dict(feedback=-0.9)),
        ("gain_low", dict(gain=0.9)),
        ("gain_high", dict(gain=1.1)),
        ("negative_bias", dict(bias_v=-0.05 * MZM.half_wave_v)),
        ("bias", dict(bias_v=0.05 * MZM.half_wave_v)),
    ):
        params.setdefault("feedback", -1.0)
        z, peak = MZM.sequence(
            features[len(y) :] * MZM.half_wave_v, np.random.default_rng(seed + 5), **params
        )
        report(name, np.concatenate((nominal, z))[:, 1:], max(train_peak, peak))
    # A nonrecurrent optical comparator can also process both stored samples.
    single, peak = MZM.sequence(
        features.sum(1, keepdims=True) * MZM.half_wave_v, np.random.default_rng(seed + 6)
    )
    report("stored_sum", single, peak)
    difference, peak = MZM.sequence(
        (features[:, 1:] - features[:, :1]) * MZM.half_wave_v, np.random.default_rng(seed + 6)
    )
    report("stored_difference", difference, peak)
    # The gain and classifier stay fixed when the second detector degrades.
    for noise in (100, 250, 500):
        model = replace(MZM, read_noise_e=float(noise))
        noisy, peak = model.sequence(
            features[len(y) :] * MZM.half_wave_v, np.random.default_rng(seed + 9), feedback=-1.0
        )
        report(f"noise_{noise}", np.concatenate((nominal, noisy))[:, 1:], max(peak, train_peak))
    flat, truth, _, _ = acquire(cat, b, t, budget, 64, seed + 7, estimate, flat=True)
    flat_z, _ = MZM.sequence(
        (flat - zero) / span * MZM.half_wave_v, np.random.default_rng(seed + 8), feedback=-1.0
    )
    flat_pred = classify(np.concatenate((nominal, flat_z))[:, 1:], y, len(y))
    result["flat_voltage"] = interval((flat_pred == truth).sum(), len(truth))
    result["delayed"] = delayed(t, budget, range(seed + 10, seed + 34))
    result["carrier_energy_j"] = 2 * MZM.laser_w * MZM.gate_s
    result["peak_detector_e"] = MZM.peak_e
    return result


if __name__ == "__main__":
    r = run()
    r["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.with_name("photonic.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
