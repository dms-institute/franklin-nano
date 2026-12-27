"""Transient heat diffusion from externally specified stationary source patterns."""

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import erfc

from . import thermal


def kernels(
    xyz_m,
    patterns_w,
    probes,
    *,
    radius_m,
    dt_s,
    bins,
    k=thermal.WATER_CONDUCTIVITY_W_M_K,
    cv=thermal.WATER_VOLUMETRIC_HEAT_CAPACITY_J_M3_K,
):
    """Infinite homogeneous medium. Self distance uses the source radius.

    Return per-bin impulse responses at probes, and steady responses at all
    centers. Each pattern is one row of source powers. Initial excess is zero.
    """
    xyz = np.asarray(xyz_m, float)
    p = np.asarray(patterns_w, float)
    idx = np.asarray(probes)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not xyz.size
        or not np.isfinite(xyz).all()
        or p.ndim != 2
        or p.shape[1] != len(xyz)
        or not p.size
        or not np.isfinite(p).all()
        or p.min() < 0
        or idx.ndim != 1
        or not idx.size
        or idx.dtype.kind not in "iu"
        or idx.min() < 0
        or idx.max() >= len(xyz)
        or type(bins) is not int
        or bins < 1
        or not np.isfinite([radius_m, dt_s, k, cv]).all()
        or min(radius_m, dt_s, k, cv) <= 0
    ):
        raise ValueError("Invalid source geometry, probe list, timebase or medium")
    distance = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    if distance.min() < 2 * radius_m * (1 - 1e-12):
        raise ValueError("Overlapping heat sources")
    np.fill_diagonal(distance, radius_m)
    steady = 1 / (4 * np.pi * k * distance)
    impulse = np.empty((len(idx), len(p), bins))
    for i, site in enumerate(idx):
        factors = p * steady[site]
        last = np.zeros(len(p))
        for start in range(0, bins, 128):
            stop = min(start + 128, bins)
            t = np.arange(start + 1, stop + 1) * dt_s
            step = factors @ erfc(distance[site, :, None] / np.sqrt(4 * k * t / cv))
            impulse[i, :, start:stop] = np.diff(step, axis=1, prepend=last[:, None])
            last = step[:, -1]
    return impulse, steady @ p.T


def replay(impulse, weights):
    """Causal convolution, sampled at the end of each light bin."""
    h = np.asarray(impulse, float)
    w = np.asarray(weights, float)
    if (
        h.ndim != 3
        or w.shape != h.shape[1:]
        or not w.size
        or not np.isfinite(h).all()
        or not np.isfinite(w).all()
        or w.min() < 0
    ):
        raise ValueError("Invalid response or source time course")
    return fftconvolve(h, w[None], axes=-1)[..., : w.shape[1]].sum(1)
