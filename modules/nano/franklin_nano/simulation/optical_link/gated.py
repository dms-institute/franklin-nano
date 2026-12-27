"""Clocked optical acquisition for inert replay. No hidden state in the readout."""

import numpy as np


def advance(bank, initial, photons, dt_s):
    """Affine continuation of a finite two-state population through another write.

    With a nonzero initial probability, the homogeneous part of the solution
    decays at the sum of the release and incident capture rates.
    """
    light = np.asarray(photons, float)
    fresh = bank.occupation(light, dt_s)
    initial = np.asarray(initial, float)
    if (
        initial.shape != fresh.shape
        or not np.isfinite(initial).all()
        or np.any((initial < 0) | (initial > 1))
    ):
        raise ValueError("Invalid initial excitation probability")
    exponent = (
        light.sum(1) * bank.capture_fraction / bank.centers
        + light.shape[1] * dt_s / bank.lifetime_s
    )
    return fresh + initial * np.exp(-exponent)


def delayed_counts(bank, occupied, dt_s, bins, gap_s, detect, mixing, tile, rng):
    """Single late gate, resolving clipping per frame. No write-time samples returned."""
    p = np.asarray(occupied, float)
    same, cross = mixing
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or not len(p)
        or type(bins) is not int
        or bins <= 0
        or not np.isfinite([dt_s, gap_s, detect, same, cross]).all()
        or not 0 <= cross < same
        or same + cross > 1
        or not 0 <= detect <= 1
        or gap_s < 0
        or dt_s <= 0
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Invalid array, gate or optical collection")
    # One multinomial draw per center, factored as sequential binomial draws.
    # First select eventual detections, then the bin and receiving port.
    pending = rng.binomial(
        bank.centers, bank.delayed(p, gap_s, bins * dt_s, detect * (same + cross))
    )
    counts = np.zeros_like(p)
    clipped = np.zeros(len(p), bool)
    release = -np.expm1(-dt_s / bank.lifetime_s)
    for left in range(bins, 0, -1):
        q = release / (-np.expm1(-left * dt_s / bank.lifetime_s))
        emitted = rng.binomial(pending, min(1.0, q))
        pending -= emitted
        own = rng.binomial(emitted, same / (same + cross))
        adc = own + (emitted - own)[:, ::-1] + rng.poisson(tile["background_e"], p.shape)
        clipped |= (adc >= tile["well_e"]).any(1)
        counts += np.minimum(adc, tile["well_e"])
    if pending.any():
        raise ArithmeticError("Missing detected photons")
    counts += rng.normal(0, tile["read_noise_e"] * np.sqrt(bins), p.shape)
    return counts, clipped


def mix_line(signal, own, spill):
    """Line of receivers. Split neighbor spill equally left and right, lose outer spill."""
    x = np.asarray(signal, float)
    if (
        x.ndim < 2
        or x.shape[1] < 2
        or not np.isfinite(x).all()
        or x.min() < 0
        or not 0 <= spill < own
        or own + spill > 1
    ):
        raise ValueError("Invalid array or mixing fractions")
    y = own * x
    y[:, 1:] += 0.5 * spill * x[:, :-1]
    y[:, :-1] += 0.5 * spill * x[:, 1:]
    return y
