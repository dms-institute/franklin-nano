"""Linear exposure overlap for piecewise constant photon rates."""

import numpy as np


def overlap(start_s, end_s, bins, dt_s):
    """Fraction of each source bin seen in each exposure, including partial bins."""
    start = np.asarray(start_s, float)
    end = np.asarray(end_s, float)
    if (
        type(bins) is not int
        or bins < 1
        or not np.isfinite(dt_s)
        or dt_s <= 0
        or start.ndim != 1
        or not start.size
        or end.shape != start.shape
        or not np.isfinite([start, end]).all()
        or (end <= start).any()
    ):
        raise ValueError("Invalid acquisition windows")
    left = np.arange(bins) * dt_s
    return (
        np.maximum(0, np.minimum(left + dt_s, end[:, None]) - np.maximum(left, start[:, None]))
        / dt_s
    )


def rolling(rows, line_s, period_s, exposure_s, bins, dt_s):
    """Include all rows touching a write, even frames begun before time zero."""
    if (
        type(rows) is not int
        or rows < 1
        or not np.isfinite([line_s, period_s, exposure_s]).all()
        or line_s < 0
        or not 0 < exposure_s <= period_s
    ):
        raise ValueError("Invalid camera geometry")
    first = -int(np.ceil(((rows - 1) * line_s + exposure_s) / period_s))
    frames = np.arange(first, int(np.ceil(bins * dt_s / period_s)))
    starts = (frames[:, None] * period_s + np.arange(rows) * line_s).ravel()
    keep = (starts < bins * dt_s) & (starts + exposure_s > 0)
    return overlap(starts[keep], starts[keep] + exposure_s, bins, dt_s)


def diagnostics(matrix):
    """Give the camera every row as an independent, noiseless measurement."""
    a = np.asarray(matrix, float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Invalid exposure matrix")
    rank = int(np.linalg.matrix_rank(a, tol=1e-9))
    indistinguishable = (
        np.flatnonzero((abs(a[:, ::2] - a[:, 1::2]) < 1e-10).all(0))
        if a.shape[1] % 2 == 0
        else None
    )
    return dict(
        bins=a.shape[1],
        measurements=len(a),
        rank=rank,
        unresolved_dimensions=a.shape[1] - rank,
        blind_pairs=None if indistinguishable is None else indistinguishable.tolist(),
    )
