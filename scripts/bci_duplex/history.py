"""Causal four-way optical controller and held-out history controls."""

import numpy as np
from franklin_nano.simulation.optical_link.ring import OpticalRing
from franklin_nano.simulation.optical_link.timing import interval

RING = OpticalRing(nodes=96)
TASKS = ("xor_lag2", "xor_lag1", "recall_lag2", "parity3")


def tasks(bits):
    """Each column requires history, even with perfect knowledge of the last bit."""
    bits = np.asarray(bits)
    if bits.ndim != 2 or bits.shape[1] < 3 or not np.isin(bits, [0, 1]).all():
        raise ValueError("Need binary histories with at least three ticks")
    a, b, c = bits[:, -3:].astype(bool).T
    return np.column_stack([a ^ c, b ^ c, a, a ^ b ^ c])


def histories(seed, n):
    if type(n) is not int or n < 64 or n % 64:
        raise ValueError("Need a balanced number of six-bit histories")
    ids = np.random.default_rng(seed).permutation(np.arange(n) % 64)
    return ((ids[:, None] >> np.arange(5, -1, -1)) & 1).astype(bool)


def fit(x, y):
    a = np.column_stack([np.ones(len(x)), x])
    return np.linalg.solve(a.T @ a + 0.0001 * len(x) * np.eye(a.shape[1]), a.T @ (2.0 * y - 1))


def classify(x, w):
    return np.column_stack([np.ones(len(x)), x]) @ w >= 0


def features(bits, seed, ring=RING, **kwargs):
    return ring.observe(2.0 * bits - 1, np.random.default_rng(seed), **kwargs)


def train(seed, ring=RING, **kwargs):
    # Ideal site flags are used for calibration only. The held-out path gets decoded flags.
    bits = np.random.default_rng(seed).integers(0, 2, (4096, 6))
    x, _ = features(bits, seed + 1, ring, **kwargs)
    return fit(x, tasks(bits))


def scores(y, p):
    correct = y == p
    return {
        k: interval(int(col.sum()), len(col))
        for k, col in zip(
            (*TASKS, "both_actions"), [*correct.T, correct[:, :2].all(1)], strict=True
        )
    }


def compare(bits, observed, seed, ring=RING):
    y = tasks(bits)
    w = train(seed, ring)
    report = {}
    reference = None
    perm = np.random.default_rng(seed + 2).permutation(len(bits))
    shuffled = observed.copy()
    shuffled[:, :-1] = observed[perm, :-1]
    for i, (name, samples, settings) in enumerate(
        [
            ("ring", observed, {}),
            ("reset", observed, dict(retention=0.0)),
            ("shuffled_history", shuffled, {}),
            ("hold_loss", observed, dict(retention=0.85)),
            ("gain_error", observed, dict(gain=1.05)),
            ("bias_error", observed, dict(bias_v=0.25)),
        ]
    ):
        x, peak = features(samples, seed + 10 + i, ring, **settings)
        weights = train(seed, ring, **settings) if name == "reset" else w
        p = classify(x, weights)
        report[name] = dict(scores=scores(y, p), peak_v=peak, settings=settings)
        if name == "ring":
            reference = p
    report["digital"] = dict(scores=scores(y, tasks(observed)))
    return reference, report
