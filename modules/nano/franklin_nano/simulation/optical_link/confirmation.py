"""Causal confirmation and strict deadline accounting for optical traces."""

import numpy as np


def sustained(est, ends, samples):
    """Require uninterrupted high readings, and uninterrupted low readings to rearm."""
    x = np.asarray(est, float)
    times = np.asarray(ends, float)
    if (
        times.ndim != 1
        or x.shape != (2, len(times))
        or not np.isfinite(x).all()
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
        or type(samples) is not int
        or not 1 <= samples <= len(times)
    ):
        raise ValueError("Invalid sample clock or duration")

    def runs(mask):
        # Count consecutive true readings through the current frame only.
        indices = np.arange(1, len(times) + 1)
        return indices - np.maximum.accumulate(np.where(mask, 0, indices)) == samples

    calls = []
    for trace in x:
        high = runs(trace >= 0)
        low = runs(trace < -0.040)
        edges = np.flatnonzero(high | low)
        state = high[edges]
        calls.append(times[edges[state & ~np.r_[False, state][:-1]]].tolist())
    return calls


def deadline(calls, truth, limit_s):
    """Ordered one-to-one matching. Every unmatched report and event is retained."""
    if not np.isfinite(limit_s) or limit_s <= 0 or len(calls) != 2 or len(truth) != 2:
        raise ValueError("Invalid deadline or site count")
    delays = []
    unmatched = []
    missed = []
    for port, (pred, actual) in enumerate(zip(calls, truth, strict=True)):
        for series in (pred, actual):
            if (
                np.ndim(series) != 1
                or not np.isfinite(series).all()
                or (np.diff(series) <= 0).any()
            ):
                raise ValueError("Invalid event timestamps")
        j = 0
        for call in pred:
            while j < len(actual) and call > actual[j] + limit_s:
                missed.append([port, actual[j]])
                j += 1
            if j < len(actual) and actual[j] <= call:
                delays.append(call - actual[j])
                j += 1
            else:
                unmatched.append([port, call])
        missed.extend([port, t] for t in actual[j:])
    return dict(on_time=len(delays), delays_s=delays, unmatched=unmatched, missed=missed)
