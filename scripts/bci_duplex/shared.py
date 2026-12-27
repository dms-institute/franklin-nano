"""Candidate 04. Joint synthetic Bio/Nano measurements with a receiver-side tap."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.optical_memory import OpticalBank
from franklin_nano.simulation.optical_link.timing import interval

from physical_agent.hardware.nano_microscope import Bench

from . import library, trial
from .run import DEFAULT_TILE, _passes_timing

BANK = OpticalBank(512, 100e-6, 0.0, 0.6, 1e5, 0.6)
TILE = replace(DEFAULT_TILE, reporter="vf_ome_cl_proxy", reporters_per_unit=12000)
OUTPUT = Path("runs/bci_duplex/shared.json")
# Begin with 1 ms of warm-up, then read 2 ms in fixed 100 us windows.
OFFSETS = np.arange(-150, 150)
WARM = 100


def tap(source, tile, budget, mix=0.0):
    """Collection precedes external processing. Both branches pay the same PSF loss."""
    if not 0 <= mix <= 0.5:
        raise ValueError("Invalid mixing fraction")
    same, cross = budget["image_fractions"]
    transfer = np.array([[same, cross], [cross, same]])
    photons = (
        (transfer @ source)
        * budget["memory_input_per_bin"]
        * budget["detection_fraction"]
        / tile.quantum_efficiency
    )
    return np.swapaxes((1 - mix) * photons + mix * photons[:, ::-1], 1, 2)


def optical_counts(light, bank=BANK, substeps=4):
    """Optimistic external receiver, perfect capture of both output bands."""
    result = bank.propagate(light, library.DT, substeps=substeps)
    ordinary = result["emitted"].sum(2)
    pair = result["paired"]
    error = abs(
        light.sum((1, 2)) - (ordinary + pair).sum(1) - result["lost"] - result["stored"].sum(1)
    ).max()
    if error > 1e-6:
        raise ArithmeticError("Lost track of excitation counts")
    return np.stack((ordinary, pair), axis=2), float(error)


def collect(
    catalog, bench, tile, budget, n, seed, *, testing, evoked, reference_scale=1.0, flat=False
):
    """Use an experimental clock shared across all codes, independent of spike times."""
    optical, reader = catalog.observations(bench, tile, budget)
    if flat:
        optical = np.zeros_like(optical)
    offset = 0.0069 if evoked else 0.004
    sources, leaks, target, calls, valid = [], [], [], [], []
    timing = {}

    def observe(source, leakage, shifts):
        idx = np.rint((shifts + offset) / library.DT).astype(int)[:, None] + OFFSETS
        for array, output in ((source, sources), (leakage, leaks)):
            output.append(np.take_along_axis(array, idx[:, None, :], axis=2))

    names = ("blank", "actuated", "dual") if evoked else ("blank", "single", "pair")
    for name, mult in zip(names, (1, 2, 1), strict=True):
        stats, records, _ = trial.run_condition(
            catalog,
            optical,
            reader,
            bench,
            tile,
            budget,
            name,
            True,
            n * mult,
            seed,
            testing=testing,
            observe=observe,
            reference_scale=reference_scale,
        )
        truth = records["truth_s"]
        pred = records["prediction_s"]
        target.append(np.isfinite(truth).sum(1) == 1)
        calls.append(np.isfinite(pred).sum(1) == 1)
        live = np.isfinite(truth)
        correct = np.where(live, abs(pred - truth) <= 25e-6, ~np.isfinite(pred)).all(1)
        if mult == 1 and name != "blank":
            gap = truth[:, 1] - truth[:, 0]
            measured = pred[:, 1] - pred[:, 0]
            correct &= (gap * measured > 0) & (abs(gap - measured) <= 25e-6)
        valid.append(correct & ~records["clipped"])
        timing[name] = dict(
            stats=stats, checks=_passes_timing(stats, require_pair=name in ("dual", "pair"))
        )
    return dict(
        source=np.concatenate(sources),
        leak=np.concatenate(leaks).transpose(0, 2, 1),
        labels=np.concatenate(target),
        calls=np.concatenate(calls),
        valid=np.concatenate(valid),
        timing=timing,
    )


def read(signal, leak, tile, seed):
    """Independent detector and reference noise, even on empty bins."""
    rng = np.random.default_rng(seed)
    adc = rng.poisson(signal * tile.quantum_efficiency + leak + tile.background_e)
    ref = rng.poisson(leak * tile.reference_gain)
    if np.any(adc >= tile.well_e) or np.any(ref >= tile.well_e):
        raise ValueError("Tap clipped")

    def noisy(a):
        return a + rng.normal(0, tile.read_noise_e, a.shape)

    samples = noisy(adc) - noisy(ref) / tile.reference_gain - tile.background_e
    return samples[:, WARM:].reshape(len(signal), 20, 10, 2).sum(2).reshape(len(signal), -1)


def classify(x, y, ntrain, *, quadratic=False):
    """Fit only to training records. Optional electronic product on the two channels."""
    train = x[:ntrain]
    z = (x - train.mean(0)) / np.maximum(train.std(0), 1.0)
    if quadratic:
        prod = z[:, ::2] * z[:, 1::2]
        z = np.column_stack((z, prod - prod[:ntrain].mean(0)))
    a = z[:ntrain]
    w = np.linalg.solve(a.T @ a + 0.01 * ntrain * np.eye(a.shape[1]), a.T @ (2.0 * y[:ntrain] - 1))
    return z[ntrain:] @ w >= 0


def charge_states(features, ntrain):
    """Two electronic states, a signed integral and its rectified excess.

    The experimental clock chooses equal pre-event and event windows. No
    per-trial peak selection. Calibrate the knee on the training mean only.
    """
    blocks = features.reshape(len(features), 20, 2)
    total = blocks[:, 5:10].sum((1, 2)) - blocks[:, :5].sum((1, 2))
    excess = total - total[:ntrain].mean()
    return np.column_stack((total, np.maximum(0.0, excess)))


def score(pred, test):
    correct = pred == test["labels"]
    return dict(
        xor=interval(correct.sum(), len(pred)),
        simultaneous=interval((correct & test["valid"]).sum(), len(pred)),
    )


def benchmark(train, test, tile, budget, seed):
    """All alternatives see the same light. Each is a separate counterfactual receiver."""
    source = np.concatenate([r["source"] for r in (train, test)])
    leak = (
        np.concatenate([r["leak"] for r in (train, test)])
        * tile.memory_fraction
        / (1 - tile.memory_fraction)
    )
    y = np.concatenate([r["labels"] for r in (train, test)])
    n = len(train["labels"])
    scores = {"timing_xor": score(test["calls"], test)}
    errors = {}
    for mode, mix, bank in [
        ("resolved", 0.0, BANK),
        ("mixed", 0.1, BANK),
        ("no_pairs", 0.0, replace(BANK, pair_rate_s_inv=0.0)),
    ]:
        light = tap(source, tile, budget, mix)
        if mode == "resolved":
            direct = read(light, leak, tile, seed)
            for name, product in (("linear", False), ("digital_product", True)):
                scores[name] = score(classify(direct, y, n, quadratic=product), test)
            scores["charge"] = score(classify(charge_states(direct, n), y, n), test)
        signal, errors[mode] = optical_counts(light, bank)
        # Same total detector leakage split equally across the two output bands.
        noise = np.broadcast_to(leak.mean(2, keepdims=True), signal.shape)
        obs = read(signal, noise, tile, seed + 1)
        scores[mode] = score(classify(obs, y, n), test)
        scores[mode + "_charge"] = score(classify(charge_states(obs, n), y, n), test)
    return dict(scores=scores, ledger_errors=errors, timing=test["timing"])


def timing_only(catalog, bench, tile, budget, n, seed, scale, correction=1.0):
    optical, reader = catalog.observations(bench, tile, budget)
    cases = {}
    for name in ("pair", "dual", "actuated"):
        stats, _, _ = trial.run_condition(
            catalog,
            optical,
            reader,
            bench,
            tile,
            budget,
            name,
            True,
            n,
            seed,
            reference_scale=scale,
            correction=correction,
        )
        cases[name] = dict(
            stats=stats, checks=_passes_timing(stats, require_pair=name != "actuated")
        )
    return cases


def run(n=160, seed=45010):
    bench = Bench()
    catalog = library.build(bench, TILE)

    def photons(tile):
        return brightness(bench.device, bench.scope, bench.values["particle_diameter_m"], tile)

    budget = photons(TILE)
    report = dict(
        candidate="04",
        physical_validation=False,
        tile=asdict(TILE),
        bank=asdict(BANK),
        budget=budget,
        base_seed=seed,
        n_per_code=n,
        actuation=library.actuation_report(catalog),
    )
    for i, mode in enumerate(("probe", "evoked")):
        args = (catalog, bench, TILE, budget)
        train = collect(*args, n, seed + 10 * i, testing=False, evoked=bool(i))
        test = collect(*args, n, seed + 10 * i + 1, testing=True, evoked=bool(i))
        report[mode] = benchmark(train, test, TILE, budget, seed + 10 * i + 2)
        print(
            mode,
            {k: round(v["xor"]["rate"], 3) for k, v in report[mode]["scores"].items()},
            flush=True,
        )
        print(
            {k: v["stats"]["pair_recovery"]["rate"] for k, v in test["timing"].items()}, flush=True
        )
        # A new validation run with no voltage-dependent light. Preserve the
        # command leak and secondary pump, so artifact shortcuts remain visible.
        flat = collect(*args, n // 4, seed + 10 * i + 3, testing=True, evoked=bool(i), flat=True)
        joined = np.concatenate([r["source"] for r in (train, flat)])
        leak = (
            np.concatenate([r["leak"] for r in (train, flat)])
            * TILE.memory_fraction
            / (1 - TILE.memory_fraction)
        )
        obs = read(tap(joined, TILE, budget), leak, TILE, seed + 10 * i + 2)
        nt = len(train["labels"])
        pred = classify(charge_states(obs, nt), train["labels"], nt)
        report[mode]["flat_voltage_charge"] = interval((pred == flat["labels"]).sum(), len(pred))
    report["stress"] = {}
    for label, t, scale in (
        ("original_population", DEFAULT_TILE.reporters_per_unit, 1.0),
        ("reduced_population", 6000, 1.0),
        ("reference_low", 12000, 0.9),
        ("reference_high", 12000, 1.1),
        ("no_tap", 12000, 1.0),
    ):
        tile = replace(
            TILE,
            reporters_per_unit=t,
            memory_fraction=0.0 if label == "no_tap" else TILE.memory_fraction,
        )
        b = photons(tile)
        result = timing_only(catalog, bench, tile, b, n, seed + 41, scale)
        report["stress"][label] = dict(
            tile=asdict(tile), reference_scale=scale, direct_e=b["direct_e"], results=result
        )
        print(label, [v["stats"]["pair_recovery"]["rate"] for v in result.values()], flush=True)
    return report


if __name__ == "__main__":
    report = run()
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
