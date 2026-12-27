"""Validate both camera streams before fusion on a common detector clock."""

import numpy as np


def merge(frames, ids, ends, invalid, ports, period_s, expected_ids):
    """Return summed electrons and latest completion time, before processing."""
    x, ids, ends, invalid, expected = map(np.asarray, (frames, ids, ends, invalid, expected_ids))
    n = expected.size
    if (
        n < 2
        or expected.shape != (n,)
        or expected.dtype.kind not in "iu"
        or (expected[1:] <= expected[:-1]).any()
        or (np.diff(expected) != 1).any()
        or ids.shape != (2, n)
        or ids.dtype.kind not in "iu"
        or not (ids == expected).all()
    ):
        raise ValueError("Missing or reordered frame")
    if tuple(ports) != ("AB", "AB"):
        raise ValueError("Unregistered port order")
    if (
        x.shape != (2, 2, n)
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        or invalid.shape != x.shape
        or invalid.dtype.kind != "b"
        or invalid.any()
    ):
        raise ValueError("Clipped, dropped or invalid camera frame")
    if (
        ends.shape != (2, n)
        or ends.dtype.kind not in "fiu"
        or not np.isfinite(ends).all()
        or not np.isfinite(period_s)
        or period_s <= 0
        or not np.allclose(np.diff(ends, axis=1), period_s, rtol=1e-9, atol=0)
        or (abs(ends[0] - ends[1]) >= period_s).any()
    ):
        raise ValueError("Incompatible camera clocks")
    return x.sum(axis=0, dtype=float), ends.max(axis=0)
