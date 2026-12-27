"""Resolve optical drive on identical copies before pooling their conductance."""

import numpy as np

from .planar_patch import disk


def fields(xy, radius, tile, order=8):
    """Site, copy, beam. Positive x points from site A to B."""
    xy = np.asarray(xy, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("Invalid copy coordinates")
    x, y, w = disk(radius, order)
    x = x + xy[:, 0, None]
    y = y + xy[:, 1, None]

    def avg(offset):
        return np.exp(-((x + offset) ** 2 + y**2) / (2 * tile.command_sigma_m**2)) @ w

    center = avg(0)
    return np.stack(
        [
            np.column_stack((center, avg(-tile.spacing_m))),
            np.column_stack((avg(tile.spacing_m), center)),
        ]
    )


def sources(field, cmd):
    """Recover the two nonnegative incident beams from the site-mean command."""
    matrix = field.mean(axis=1)
    if not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e8:
        raise ValueError("Unresolved beam mixing")
    beam = np.linalg.solve(matrix, cmd)
    if not np.isfinite(beam).all() or beam.min() < -1e-12 * max(1.0, abs(beam).max()):
        raise ValueError("Unphysical incident beam")
    return np.maximum(0.0, beam)


def pooled(channel, local_fields, incident, read, dt, steps):
    """Exact two-state update over constant illumination segments.

    Return mean occupancy at each solver half-step with closed initial state.
    Bound temporary memory independently of the number of frames.
    """
    if (
        type(steps) is not int
        or steps < 1
        or not np.isfinite(dt)
        or dt <= 0
        or incident.ndim != 2
        or not incident.size
        or not np.isfinite(incident).all()
        or np.min(incident) < 0
        or np.min(local_fields) < 0
        or np.min(read) < 0
    ):
        raise ValueError("Invalid drive or time grid")
    intervals = np.r_[
        0, np.flatnonzero(np.any(np.diff(incident, axis=1) != 0, axis=0)) + 1, incident.shape[1]
    ]
    out = np.empty(incident.shape[1] * steps)
    state = np.zeros(len(local_fields))
    for start, end in zip(intervals[:-1], intervals[1:], strict=True):
        opening = channel.opening_rate_s_inv(local_fields @ incident[:, start] + read)
        rate = opening + 1 / channel.closing_tau_s
        eq = opening / rate
        for left in range(start * steps, end * steps, 256):
            right = min(left + 256, end * steps)
            times = np.arange(1, right - left + 1) * dt / steps
            decay = np.exp(-rate[:, None] * times)
            out[left:right] = eq.mean() + (state - eq) @ decay / len(state)
            state = eq + (state - eq) * decay[:, -1]
    return np.clip(out, 0, 1)
