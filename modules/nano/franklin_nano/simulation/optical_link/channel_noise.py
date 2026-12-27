"""Independent two-state channels in piecewise constant light fields."""

import numpy as np


def counts(rng, channel, fields, beams, read, channels_per_copy, period, steps):
    """Sample continuous jump times, then count open channels at solver nodes.

    Disks can have different illumination. Each microscopic channel starts
    closed and retains its state when the external field changes. The
    exponential holding time can be redrawn at each boundary by memorylessness.
    """
    fields, beams, read = (np.asarray(x, float) for x in (fields, beams, read))
    if (
        fields.ndim != 2
        or beams.ndim != 2
        or fields.shape[1] != beams.shape[0]
        or not fields.size
        or not beams.size
        or read.shape != (len(fields),)
        or any(not np.isfinite(x).all() or np.any(x < 0) for x in (fields, beams, read))
        or type(channels_per_copy) is not int
        or channels_per_copy < 1
        or type(steps) is not int
        or steps < 1
        or not np.isfinite(period)
        or period <= 0
    ):
        raise ValueError("Invalid channel grid")
    edges = np.r_[
        0, np.flatnonzero(np.any(np.diff(beams, axis=1) != 0, axis=0)) + 1, beams.shape[1]
    ]
    state = np.zeros(len(fields) * channels_per_copy, bool)
    changes = np.zeros(beams.shape[1] * steps + 1, np.int32)
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        rates = channel.opening_rate_s_inv(fields @ beams[:, start] + read)
        rates = np.repeat(rates, channels_per_copy)
        ids = np.arange(len(state))
        times = np.zeros(len(ids))
        duration = (end - start) * period
        while ids.size:
            hazard = np.where(state[ids], 1 / channel.closing_tau_s, rates[ids])
            waiting = np.divide(
                rng.exponential(size=len(ids)),
                hazard,
                out=np.full(len(ids), np.inf),
                where=hazard > 0,
            )
            times += waiting
            active = times < duration
            ids = ids[active]
            times = times[active]
            nodes = start * steps + np.ceil(times * steps / period).astype(int)
            np.add.at(changes, nodes, np.where(state[ids], -1, 1))
            state[ids] = ~state[ids]
    result = np.cumsum(changes, dtype=np.int32)
    if result.min() < 0 or result.max() > len(state) or result[-1] != state.sum():
        raise ArithmeticError("Channel count imbalance")
    return result
