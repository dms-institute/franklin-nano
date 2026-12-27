"""Continuous finite-center replay. Each detected carrier is removed from the bank."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Capture:
    counts: np.ndarray
    starting: np.ndarray
    after_write: np.ndarray
    remaining: np.ndarray
    detected: np.ndarray
    clipped: np.ndarray


def acquire(
    bank, writes, dt, gap, bins, idle, efficiency, mixing, tile, rng, *, initial=(0, 0), reset=False
):
    """Two writes and a late gate per record. Carry the actual survivor count forward.

    The state at the end of an illuminated interval has two binomial terms,
    one for initially empty centers and one for initially occupied centers.
    """
    x = np.asarray(writes, float)
    state = np.asarray(initial)
    if (
        x.ndim != 4
        or x.shape[1:3] != (2, 2)
        or not x.size
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or state.shape != (2,)
        or state.dtype.kind not in "iu"
        or np.any(state < 0)
        or np.any(state > bank.centers)
    ):
        raise ValueError(
            "Expected two finite nonnegative port traces per write and valid initial occupancy"
        )
    own, cross = mixing
    if (
        not np.isfinite([dt, gap, idle, efficiency, own, cross]).all()
        or dt <= 0
        or min(gap, idle) < 0
        or type(bins) is not int
        or bins <= 0
        or not 0 <= efficiency <= 1
        or not 0 <= cross < own
        or own + cross > 1
    ):
        raise ValueError("Invalid timing or collection")
    n, _, _, width = x.shape
    flux = x.reshape(-1, width)
    occupancy = bank.occupation(flux, dt).reshape(n, 2, 2)
    carry = np.exp(
        -flux.sum(1) * bank.capture_fraction / bank.centers - width * dt / bank.lifetime_s
    ).reshape(n, 2, 2)
    if reset:
        carry[:, 1] = 0
    # The first gap thins the population before the second write.
    p0 = occupancy[:, 1] + carry[:, 1] * np.exp(-gap / bank.lifetime_s) * occupancy[:, 0]
    p1 = p0 + carry[:, 1] * np.exp(-gap / bank.lifetime_s) * carry[:, 0]
    start = np.empty((n, 2), int)
    full = np.empty_like(start)
    left = np.empty_like(start)
    emitted = np.empty_like(start)
    decay = -np.expm1(-bins * dt / bank.lifetime_s)
    until_gate = np.exp(-gap / bank.lifetime_s)
    until_next = np.exp(-idle / bank.lifetime_s)
    for i in range(n):
        start[i] = state
        full[i] = rng.binomial(bank.centers - state, p0[i]) + rng.binomial(
            state, np.clip(p1[i], 0, 1)
        )
        available = rng.binomial(full[i], until_gate)
        emitted[i] = rng.binomial(available, decay)
        left[i] = rng.binomial(available - emitted[i], until_next)
        state = left[i]
    detected = rng.binomial(emitted, bank.radiative_yield * efficiency * (own + cross))
    pending = detected.copy()
    summed = np.zeros((n, 2))
    clipped = np.zeros(n, bool)
    for k in range(bins, 0, -1):
        p = -np.expm1(-dt / bank.lifetime_s) / -np.expm1(-k * dt / bank.lifetime_s)
        count = rng.binomial(pending, min(1.0, p))
        pending -= count
        same = rng.binomial(count, own / (own + cross))
        frame = same + (count - same)[:, ::-1] + rng.poisson(tile["background_e"], (n, 2))
        clipped |= (frame >= tile["well_e"]).any(1)
        summed += np.minimum(frame, tile["well_e"])
    if pending.any() or np.any(left + detected > full):
        raise ArithmeticError("Invalid release ledger")
    summed += rng.normal(0, tile["read_noise_e"] * np.sqrt(bins), summed.shape)
    return Capture(summed, start, full, left, detected, clipped)
