"""Estimate repeat-pulse pickup from a completed first pulse, using camera data only."""

import numpy as np

from . import pulse_background


def features(trace, gate, window=24):
    """Return two edge contrasts and the first usable repeat index."""
    starts = np.flatnonzero(np.diff(np.r_[False, gate > 0].astype(int)) == 1)
    if len(starts) < 2:
        return None
    first, second = starts[:2]
    off = first + np.flatnonzero(gate[first:] == 0)[0]
    start = first + int(gate[first] < 1)
    end = off - int(gate[off - 1] < 1)
    if first < window or end - start < window or off + window > second:
        return None
    up = trace[start : start + window].mean() - trace[first - window : first].mean()
    down = trace[end - window : end].mean() - trace[off : off + window].mean()
    return np.array([1.0, up, down]), second


def fit(samples):
    """Least squares on independent training exposures, one fit per detector."""
    coefs = np.empty((2, 2, 3))
    for key in np.ndindex(2, 2):
        values = np.asarray(samples[key], dtype=float)
        if values.ndim != 2 or values.shape[1] != 4 or not np.isfinite(values).all():
            raise ValueError("Invalid calibration pairs")
        coeff, _, rank, _ = np.linalg.lstsq(values[:, :3], values[:, 3], rcond=None)
        if rank != 3:
            raise ValueError("Insufficient calibration diversity")
        coefs[key] = coeff
    return coefs


def correct(frames, blanks, gates, coefs):
    result = pulse_background.correct(frames, blanks, gates)
    if np.shape(coefs) != (2, 2, 3) or not np.isfinite(coefs).all():
        raise ValueError("Invalid repeat calibration")
    frames = np.asarray(frames)
    for key in np.ndindex(2, 2):
        pair = features(frames[key], gates[key])
        if pair is None:
            continue
        features_in, start = pair
        level = features_in @ coefs[key]
        if level > 0:
            result[key][start:] = frames[key][start:] - level * gates[key][start:]
    return result
