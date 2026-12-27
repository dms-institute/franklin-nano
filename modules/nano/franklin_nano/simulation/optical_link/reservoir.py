"""Dimensionless leaky reservoir surrogate, with no material calibration."""

import numpy as np


def states(samples, *, feedback=0.7, seed=42, nodes=16):
    """Independent trials x time x detectors. Reset all states between trials."""
    x = np.asarray(samples, dtype=float)
    if (x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all()
            or not 0 <= feedback < 1 or nodes < 1):
        raise ValueError("Need finite trial traces and contractive feedback")
    weights = np.random.default_rng(seed).normal(size=(x.shape[2], nodes)) / np.sqrt(x.shape[2])
    leak = np.geomspace(0.06, 0.9, nodes)
    state = np.zeros((len(x), nodes))
    history = np.empty((*x.shape[:2], nodes))
    for t in range(x.shape[1]):
        drive = x[:, t] @ weights + feedback * np.roll(state, 1, axis=1)
        state += leak * (np.tanh(drive) - state)
        history[:, t] = state
    return history
