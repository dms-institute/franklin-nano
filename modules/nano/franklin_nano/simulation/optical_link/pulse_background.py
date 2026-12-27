"""Causal optical pickup correction from scheduled pulses and detector blanks."""

import numpy as np


def correct(frames, blanks, gates, window=8):
    """Use a unit-on blank until the first full pulse samples are available.

    Gates are scheduled exposure fractions per camera and port. The first
    completed window estimates the excess over the immediately preceding
    baseline. Only subsequent frames use that estimate, including repeats.
    """
    frames, blanks, gates = (np.asarray(a, dtype=float) for a in (frames, blanks, gates))
    if (
        frames.ndim != 3
        or frames.shape[:2] != (2, 2)
        or frames.shape != gates.shape
        or blanks.shape != (2, 2, 2, 256)
        or type(window) is not int
        or window < 1
        or not all(np.isfinite(x).all() for x in (frames, blanks, gates))
        or np.any((gates < 0) | (gates > 1))
    ):
        raise ValueError("Invalid pulse capture")
    bg, on = blanks.mean(-1).transpose(1, 0, 2)
    prior = on - bg
    if np.any(prior <= 0):
        raise ValueError("Missing positive blank contrast")
    out = frames - gates * prior[:, :, None]
    for camera, port in np.ndindex(2, 2):
        gate = gates[camera, port]
        active = np.flatnonzero(gate > 0)
        if not active.size:
            continue
        edge = active[0]
        first = edge + int(gate[edge] < 1)
        stop = first + window
        if edge < window or stop > len(gate) or not np.all(gate[first:stop] == 1):
            continue
        trace = frames[camera, port]
        level = trace[first:stop].mean() - trace[edge - window : edge].mean()
        if level > 0:
            out[camera, port, stop:] = trace[stop:] - gate[stop:] * level
    return out
