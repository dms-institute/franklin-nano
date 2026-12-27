"""Causal illumination-weighted EWMA receiver and masked confirmation.

Kept separate from phase_receiver.py and confirmation.py so earlier archived
reports (Candidates 28–29) retain exact SHA-256 provenance.
"""

import numpy as np


def causal_ewma_decode(
    counts,
    clipped,
    illumination,
    calibration,
    background,
    slope,
    tau_bins,
    *,
    delayed=True,
    min_power=0.15,
    bleach_per_unit_bin=0.0,
):
    """Causal illumination-weighted EWMA voltage estimator using completed exposures only.

    Weighting by illumination suppresses dark-bin noise amplification during
    modulated read patterns. Setting ``bleach_per_unit_bin`` applies a causal
    cumulative-exposure survival correction using only past and current drive.
    """
    y = np.asarray(counts, float)
    d = np.asarray(illumination, float)
    a = np.asarray(calibration, float)
    if (
        y.ndim != 2
        or y.shape[0] != 2
        or y.shape[1] < 2
        or d.shape != y.shape
        or clipped.shape != y.shape
        or clipped.dtype != bool
        or a.shape != (2, 2)
        or not np.isfinite([y, d]).all()
        or not np.isfinite(a).all()
        or (d < 0).any()
        or not np.isfinite([slope, background, tau_bins, min_power, bleach_per_unit_bin]).all()
        or slope <= 0
        or background < 0
        or tau_bins <= 0
        or min_power <= 0
        or bleach_per_unit_bin < 0
    ):
        raise ValueError("Invalid causal EWMA receiver inputs")
    selection = slice(1, None) if delayed else slice(None, -1)
    if clipped[:, selection].any():
        raise ValueError("Clipped receiver capture")
    sig = np.linalg.solve(a, y[:, selection] - background)
    drv = d[:, selection]
    if bleach_per_unit_bin > 0:
        drv = drv * np.exp(-np.cumsum(drv, axis=1) * bleach_per_unit_bin)
    alpha = np.exp(-1.0 / tau_bins)
    num = np.empty_like(sig)
    den = np.empty_like(drv)
    num[:, 0] = sig[:, 0]
    den[:, 0] = drv[:, 0]
    for k in range(1, sig.shape[1]):
        num[:, k] = alpha * num[:, k - 1] + sig[:, k]
        den[:, k] = alpha * den[:, k - 1] + drv[:, k]
    return -0.065 + (num / np.maximum(den, min_power) - 1.0) / slope


def sustained_masked(est, ends, samples, *, threshold_v=0.0, rearm_v=-0.040, mask=None):
    """Require uninterrupted high readings and low readings to rearm over illuminated bins."""
    x = np.asarray(est, float)
    times = np.asarray(ends, float)
    if (
        times.ndim != 1
        or x.shape != (2, len(times))
        or not np.isfinite(x).all()
        or not np.isfinite(times).all()
        or not np.isfinite([threshold_v, rearm_v]).all()
        or rearm_v >= threshold_v
        or (np.diff(times) <= 0).any()
        or type(samples) is not int
        or not 1 <= samples <= len(times)
    ):
        raise ValueError("Invalid sample clock or duration")
    if mask is not None:
        m = np.asarray(mask, bool)
        if m.shape != x.shape:
            raise ValueError("Mask shape must match estimates")
    else:
        m = np.ones_like(x, dtype=bool)

    def runs(cond, n):
        indices = np.arange(1, n + 1)
        return indices - np.maximum.accumulate(np.where(cond, 0, indices)) == samples

    calls = []
    for trace, keep in zip(x, m, strict=True):
        v = trace[keep]
        ts = times[keep]
        if len(v) < samples:
            calls.append([])
            continue
        high = runs(v >= threshold_v, len(v))
        low = runs(v < rearm_v, len(v))
        edges = np.flatnonzero(high | low)
        state = high[edges]
        calls.append(ts[edges[state & ~np.r_[False, state][:-1]]].tolist())
    return calls
