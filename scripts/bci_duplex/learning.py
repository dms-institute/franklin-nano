"""Does material exchange contribute to a goal-directed task?

A delayed two-symbol reward task. Four input combinations are repeated with
new nuisance parameters and noise. Only the controller updates its rule.
"""

from dataclasses import asdict, replace

import numpy as np
from franklin_nano.simulation.optical_link.optical_memory import OpticalBank

from .library import DT

SEGMENT = 256
STEPS = 32
PATTERNS = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


def task_light(budget):
    """Separate spatial masks on the memory tap. Never access individual nodes."""
    # Fixed gaps in this artificial task. No gate time comes from the spike decoder.
    light = np.zeros((len(PATTERNS), STEPS, 2))
    half = budget["memory_input_per_bin"] / 2
    light[:, 0:6, 0] = PATTERNS[:, 0, None] * half
    light[:, 8:14, 1] = PATTERNS[:, 1, None] * half
    return light


def optical_responses(tile, budget, bank, mode, *, substeps=4):
    light = task_light(budget)
    if mode == "direct":
        result = dict(emitted=light, stored=np.zeros((4, 2)), lost=np.zeros(4))
    else:
        if mode == "independent":
            bank = replace(bank, exchange_s_inv=0.0)
        elif mode not in ("reset", "coupled"):
            raise ValueError("Unknown memory control")
        result = bank.propagate(
            light, DT, substeps=substeps, reset_at=8 if mode == "reset" else None
        )
    if "paired" in result:
        result["emitted"] = np.dstack((result["emitted"], result["paired"]))
    input_photons = light.sum(axis=(1, 2))
    accounted = result["stored"].sum(1) + result["emitted"].sum(axis=(1, 2)) + result["lost"]
    error = float(np.max(abs(input_photons - accounted)))
    if not np.allclose(input_photons, accounted, rtol=1e-9):
        raise ArithmeticError("Unbalanced photon ledger")
    scale = budget["detection_fraction"] * budget["image_fractions"][0]
    return result["emitted"].sum(2) * scale, error


def trials(rng, expected, tile, groups):
    """Balanced inputs, independent draws, hidden test-set changes in throughput."""
    count = groups * SEGMENT
    codes = np.concatenate([rng.permutation(np.arange(SEGMENT) % 4) for _ in range(groups)])
    # Multiplicative collection uncertainty is introduced only on held-out data.
    scales = rng.choice([0.94, 0.98, 1.02, 1.06], size=(count, 1)) if groups > 1 else 1.0
    # Optional previous-symbol axis for continuous records.
    signal = (
        expected[rng.integers(len(expected), size=count), codes]
        if expected.ndim == 3
        else expected[codes]
    )
    adc = rng.poisson(signal * scales + tile.background_e)
    if np.any(adc >= tile.well_e):
        raise ValueError("Memory channel clipped")
    obs = adc + rng.normal(0, tile.read_noise_e, adc.shape) - tile.background_e
    # Both inputs are needed to determine whether to choose action +1 or -1.
    goals = np.where((codes == 1) | (codes == 2), 1, -1)
    return obs, goals


def episode(expected, tile, seed, *, product=False, replay=False, integrate=False):
    """Ridge readout, then a one-state external learner receiving binary reward."""
    train_seed, test_seed, perm_seed = np.random.SeedSequence(seed).spawn(3)
    train, y = trials(np.random.default_rng(train_seed), expected, tile, 1)
    test, rule = trials(np.random.default_rng(test_seed), expected, tile, 3)
    rule[SEGMENT : 2 * SEGMENT] *= -1
    if replay:
        test = test[np.random.default_rng(perm_seed).permutation(len(test))]
    if integrate:
        # Fixed linear integration after shot and read noise on every exposure.
        def windows(x):
            bands = x.reshape(len(x), -1, STEPS)
            return np.add.reduceat(bands, [0, 6, 8, 14, 20], axis=2).reshape(len(x), -1)

        train, test = windows(train), windows(test)
    if product:
        # Explicitly stronger digital comparison, with the same direct observations.
        def add_product(x):
            if x.shape[1] == 2:
                return np.column_stack((x, x[:, 0] * x[:, 1]))
            return np.column_stack((x, x[:, :6].sum(1) * x[:, 8:14].sum(1)))

        train, test = add_product(train), add_product(test)
    mu, sd = train.mean(0), np.maximum(train.std(0), 1.0)
    a = (train - mu) / sd
    w = np.linalg.solve(a.T @ a + 0.01 * len(a) * np.eye(a.shape[1]), a.T @ y)
    raw = np.where(((test - mu) / sd) @ w >= 0.0, 1.0, -1.0)
    frozen = raw == rule
    adaptive = []
    belief = 1.0
    for decision, goal in zip(raw, rule, strict=True):
        action = decision if belief >= 0 else -decision
        reward = 1 if action == goal else -1
        adaptive.append(reward > 0)
        # The update sees the action, predicted sign and binary reward only.
        belief = 0.9 * belief + 0.1 * reward * action * decision
    return np.stack([adaptive, frozen]).reshape(2, 3, SEGMENT).mean(axis=2)


def evaluate(
    tile, budget, seeds, *, centers=64, tau_s=100e-6, exchange_s_inv=2.0e4, radiative_yield=0.6
):
    if tile.units % 2:
        raise ValueError("The two pools require equal counts")
    bank = OpticalBank(centers * tile.units // 2, tau_s, exchange_s_inv, radiative_yield)
    data = dict(
        model=asdict(bank),
        seeds=list(seeds),
        duration_s=STEPS * DT,
        segment_size=SEGMENT,
        training_examples=SEGMENT,
        modes={},
    )
    for mode in ("direct", "independent", "reset", "coupled", "replay", "digital_product"):
        source = {"replay": "coupled", "digital_product": "direct"}.get(mode, mode)
        expected, err = optical_responses(tile, budget, bank, source)
        runs = np.array(
            [
                episode(
                    expected, tile, seed, product=mode == "digital_product", replay=mode == "replay"
                )
                for seed in seeds
            ]
        )
        data["modes"][mode] = dict(
            mean=runs.mean(axis=0).tolist(),
            seed_scores=runs.tolist(),
            ledger_max_error=err,
            mean_signal_e_per_record=float(expected.sum(1).mean()),
        )
    high, _ = optical_responses(tile, budget, bank, "coupled", substeps=16)
    base, _ = optical_responses(tile, budget, bank, "coupled")
    data["substep_relative_l2"] = float(np.linalg.norm(base - high) / np.linalg.norm(high))
    return data
