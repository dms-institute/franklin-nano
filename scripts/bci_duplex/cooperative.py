"""Candidate 03. Synthetic two-band readout of a shared excitation bank."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.duplex import Tile
from franklin_nano.simulation.optical_link.optical_memory import OpticalBank

from .learning import DT, STEPS, episode, task_light

SOURCE = Path("runs/bci_duplex/report.json")


def responses(bank, budget, *, leak=0.0, reset=False, history=False, substeps=8):
    """Route a fraction of each pump to the opposite pool at fixed total flux."""
    if not 0 <= leak <= 0.5:
        raise ValueError("Leakage outside [0, 0.5]")
    light = task_light(budget)
    light = light * (1 - leak) + light[:, :, ::-1] * leak
    if history:
        light = np.concatenate((np.repeat(light, 4, axis=0), np.tile(light, (4, 1, 1))), axis=1)
    result = bank.propagate(
        light, DT, substeps=substeps, reset_at=light.shape[1] - STEPS + 8 if reset else None
    )
    ordinary = result["emitted"].sum(2)
    pair = result["paired"]
    residual = (
        light.sum((1, 2)) - (ordinary + pair).sum(1) - result["lost"] - result["stored"].sum(1)
    )
    error = float(abs(residual).max())
    if error > 1e-7:
        raise ArithmeticError("Unbalanced photon ledger")
    scale = budget["detection_fraction"] * budget["image_fractions"][0]
    bands = np.concatenate([ordinary[:, -STEPS:], pair[:, -STEPS:]], axis=1) * scale
    return bands.reshape(4, 4, -1) if history else bands, error


def evaluate(source=SOURCE, seeds=range(3100, 3124)):
    raw = source.read_bytes()
    r = json.loads(raw)
    tile, budget = Tile(**r["tile"]), r["budget"]
    if tile.units % 2 or tile.exposure_s != DT:
        raise ValueError("Need equal pools and the original clock")
    bank = OpticalBank(64 * tile.units // 2, 100e-6, 0.0, 0.6, 1e5, 0.6)
    seeds = list(seeds)
    data = dict(
        candidate="03",
        physical_validation=False,
        source=str(source),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        model=asdict(bank),
        seeds=seeds,
        duration_s=STEPS * DT,
        input_photons=task_light(budget).sum((1, 2)).tolist(),
        modes={},
    )

    def score(name, signal, *, replay=False, product=False, integrate=False, error=None):
        runs = np.array(
            [
                episode(signal, tile, seed, replay=replay, product=product, integrate=integrate)
                for seed in seeds
            ]
        )
        scores = runs[:, 0].mean(1)
        data["modes"][name] = dict(
            adaptive=float(scores.mean()),
            seed_sd=float(scores.std(ddof=1)),
            phase_means=runs.mean(0).tolist(),
            seed_scores=runs.tolist(),
            ledger_max_error=error,
            mean_signal_e=float(signal.sum(-1).mean()),
        )

    base, err = responses(bank, budget)
    fine, _ = responses(bank, budget, substeps=32)
    data["relative_l2_8_vs_32"] = float(np.linalg.norm(base - fine) / np.linalg.norm(fine))
    data["pair_e_by_code"] = base[:, STEPS:].sum(1).tolist()
    score("resolved", base, error=err)
    score("merged", base[:, :STEPS] + base[:, STEPS:], error=err)
    score("replay", base, replay=True, error=err)
    direct = task_light(budget).sum(2) * budget["detection_fraction"] * budget["image_fractions"][0]
    score("digital_product", direct, product=True)
    for name, model, settings in [
        ("disabled", replace(bank, pair_rate_s_inv=0.0), {}),
        ("dark_pairs", replace(bank, pair_yield=0.0), {}),
        ("slow", replace(bank, pair_rate_s_inv=2e4), {}),
        ("exchange", replace(bank, exchange_s_inv=2e4), {}),
        ("reset", bank, dict(reset=True)),
        ("history", bank, dict(history=True)),
        ("history_leak_10", bank, dict(history=True, leak=0.1)),
        *[(f"leak_{pct}", bank, dict(leak=pct / 100)) for pct in (1, 5, 10, 25, 50)],
    ]:
        signal, error = responses(model, budget, **settings)
        score(name, signal, error=error)
    for name, settings in [
        ("integrated", {}),
        ("integrated_history", dict(history=True)),
        ("integrated_stress", dict(history=True, leak=0.1)),
        ("integrated_reset", dict(reset=True)),
    ]:
        signal, error = responses(bank, budget, **settings)
        score(name, signal, error=error, integrate=True)
    return data


if __name__ == "__main__":
    report = evaluate()
    SOURCE.with_name("cooperative.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["relative_l2_8_vs_32"])
    for name, row in report["modes"].items():
        print(name, round(row["adaptive"] * 100, 2), round(row["seed_sd"] * 100, 2))
