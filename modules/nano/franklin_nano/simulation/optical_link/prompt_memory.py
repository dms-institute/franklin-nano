"""Two-site prompt receiver. Memory resides in the external detector."""

import numpy as np


def mixing(direct_e):
    a = np.asarray(direct_e, float)
    if a.shape != (2,) or not np.isfinite(a).all() or not a[0] > a[1] >= 0:
        raise ValueError("Need two distinguishable nonnegative ports")
    return np.stack((a, a[::-1]))


def parity_limit(profiles, direct_e, background_e):
    """Optimistic known-profile Poisson TV bound for two independent fresh bits."""
    x = np.asarray(profiles, float)
    if (
        x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or x.min() < 0
        or not np.isfinite(background_e)
        or background_e < 0
    ):
        raise ValueError("Invalid light profile or background")
    own, cross = mixing(direct_e)[0]
    a = background_e + own * x + cross
    b = background_e + cross * x + own
    distance = np.square(np.sqrt(a) - np.sqrt(b)).sum(axis=1)
    tv = np.sqrt(-np.expm1(-2 * distance))
    return float((1 + tv.mean() ** 2) / 2)


def observe(x, tile, budget, rng):
    """Last two axes are site and exposure. Return noisy electrons and clip mask."""
    x = np.asarray(x, float)
    if x.ndim < 2 or x.shape[-2] != 2 or not x.size or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Invalid site intensities")
    mean = mixing(budget["direct_e"]) @ x + tile.background_e
    counts = rng.poisson(mean)
    clipped = counts >= tile.well_e
    return np.minimum(counts, tile.well_e) + rng.normal(0, tile.read_noise_e, mean.shape), clipped


def decode(counts, clipped, labels):
    """Fit a differential threshold on the labeled prefix only."""
    y = np.asarray(counts, float)
    labels = np.asarray(labels)
    if (
        y.ndim != 4
        or y.shape[1:3] != (2, 2)
        or not y.shape[-1]
        or clipped.shape != y.shape
        or clipped.dtype != bool
        or not np.isfinite(y).all()
        or labels.ndim != 1
        or labels.dtype.kind not in "iu"
        or not np.array_equal(np.unique(labels), np.arange(4))
        or len(labels) >= len(y)
        or clipped[: len(labels)].any()
    ):
        raise ValueError("Invalid capture or training set")
    diff = (y[:, :, 0] - y[:, :, 1]).sum(-1)
    bits = np.column_stack((labels & 1, labels >> 1))
    hi, lo = (diff[: len(labels)][bits == bit].mean() for bit in (0, 1))
    if hi <= lo:
        raise ValueError("No training contrast")
    d = diff - (hi + lo) / 2
    accept = (abs(d) > (hi - lo) / 4).all(1) & ~clipped.any((1, 2, 3))
    return (d[:, 0] < 0) ^ (d[:, 1] < 0), accept


def frame_checksums(counts, clipped):
    """CRC of each captured slot before buffering. Detect accidental data corruption."""
    from zlib import crc32

    y = np.ascontiguousarray(counts, dtype="<f8")
    if y.ndim != 4 or y.shape[1:3] != (2, 2) or clipped.shape != y.shape or clipped.dtype != bool:
        raise ValueError("Invalid frame layout")
    bits = np.ascontiguousarray(clipped)
    return np.array(
        [[crc32(bits[i, k], crc32(y[i, k])) for k in range(2)] for i in range(len(y))],
        dtype=np.uint32,
    )
