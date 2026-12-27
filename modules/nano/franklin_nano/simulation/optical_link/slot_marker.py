"""External two-beam illumination code. No particle storage or instrument control."""

import numpy as np


def pattern(n, width, seed):
    """Unique balanced on/off pairs for each write with opposite signs at the two sites."""
    if n < 1 or width < 2 or width % 2:
        raise ValueError("Need complete exposure pairs")
    bits = np.random.default_rng(seed + 31).integers(2, size=(n, 2, width // 2), dtype=np.int8)
    packed = np.packbits(bits.reshape(-1, width // 2), axis=1)
    if len(np.unique(packed, axis=0)) != 2 * n:
        raise ValueError("Repeated write code")
    left = np.stack((bits, 1 - bits), axis=-1).reshape(n, 2, width)
    return np.stack((left, 1 - left), axis=2)


def verify(y, seed):
    """Check measured within-pair signs before looking at event identity."""
    if y.ndim != 4 or y.shape[1:3] != (2, 2) or not np.isfinite(y).all():
        raise ValueError("Invalid two-site capture")
    tag = pattern(len(y), y.shape[-1], seed)
    high = y[..., ::2] > y[..., 1::2]
    return (high == tag[..., ::2]).all((1, 2, 3)) & (y[..., ::2] != y[..., 1::2]).all((1, 2, 3))
