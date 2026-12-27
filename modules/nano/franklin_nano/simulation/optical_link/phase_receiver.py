"""Forward integration and finite-window readout on an offset detector clock."""

import numpy as np


def exposures(signal, phase):
    """N source bins plus one real continuation bin. Start with a dark prefix."""
    x = np.asarray(signal, float)
    if (
        x.ndim != 2
        or x.shape[0] != 2
        or x.shape[1] < 2
        or not np.isfinite(x).all()
        or (x < 0).any()
        or not 0 <= phase < 1
    ):
        raise ValueError("Invalid source or phase")
    return phase * x + (1 - phase) * np.pad(x[:, :-1], ((0, 0), (1, 0)))


def decode(
    counts, clipped, illumination, calibration, background, slope, size, delayed, *, sliding=False
):
    """Estimate a drive-weighted voltage using only completed detector exposures."""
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
        or type(size) is not int
        or size <= 0
        or (y.shape[1] - 1) % size
        or not np.isfinite([y, d]).all()
        or not np.isfinite(a).all()
        or (d < 0).any()
        or not np.isfinite([slope, background]).all()
        or slope <= 0
        or background < 0
    ):
        raise ValueError("Invalid receiver samples")
    selection = slice(1, None) if delayed else slice(None, -1)
    if clipped[:, selection].any():
        raise ValueError("Clipped receiver capture")

    def gates(x):
        if sliding:
            return np.lib.stride_tricks.sliding_window_view(x[:, selection], size, axis=1).sum(-1)
        return x[:, selection].reshape(2, -1, size).sum(-1)

    power = gates(d)
    if (power <= 0).any():
        raise ValueError("Unilluminated gate")
    signal = np.linalg.solve(a, gates(y - background))
    return -0.065 + (signal / power - 1) / slope


def crossings(est, end_times, lag):
    """Confirm a crossing on two estimates separated by lag detector steps."""
    if (
        est.shape != (2, len(end_times))
        or not np.isfinite(est).all()
        or not np.isfinite(end_times).all()
        or (np.diff(end_times) <= 0).any()
        or type(lag) is not int
        or lag < 1
        or lag >= len(end_times)
    ):
        raise ValueError("Invalid receiver clock")
    calls = []
    for trace in est:
        up = (trace[lag:] >= 0) & (trace[:-lag] >= 0)
        down = (trace[lag:] < -0.040) & (trace[:-lag] < -0.040)
        # Only changes of state can cause a call or rearm.
        indices = np.flatnonzero(up | down)
        active = up[indices]
        rising = indices[active & ~np.r_[False, active][:-1]]
        calls.append(end_times[rising + lag].tolist())
    return calls
