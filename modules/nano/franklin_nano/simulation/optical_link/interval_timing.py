"""Estimate threshold crossings between completed frames without changing delivery time."""

import numpy as np


def crossings(signal, available_s, calls_s, threshold):
    """Interpolate a rising edge using only the samples up through its call."""
    y = np.asarray(signal, float)
    times = np.asarray(available_s, float)
    if (
        times.ndim != 1
        or len(times) < 2
        or y.shape != times.shape
        or not np.isfinite(y).all()
        or not np.isfinite(times).all()
        or not np.isfinite(threshold)
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Invalid detector samples")
    estimates = []
    last = -1
    for call in calls_s:
        i = int(np.searchsorted(times, call))
        if i == len(times) or times[i] != call or i <= last or y[i] < threshold:
            raise ValueError("Call not at a completed threshold sample")
        if i == 0:
            estimates.append(float(call))
        else:
            if y[i - 1] >= threshold:
                raise ValueError("Expected rising edge")
            alpha = (threshold - y[i - 1]) / (y[i] - y[i - 1])
            estimates.append(float(times[i - 1] + alpha * (times[i] - times[i - 1])))
        last = i
    return estimates
