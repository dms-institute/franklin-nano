"""Phase-dependent observability of pulsed light under rolling exposures."""

import numpy as np

from .exposure_matrix import overlap


def windows(rows, line, period, exposure, bins, dt, phase=0):
    """Integer ticks. Return overlap fractions and earliest possible availability."""
    values = (rows, line, period, exposure, bins, dt, phase)
    if (
        any(type(x) is not int for x in values)
        or min(rows, dt, bins) < 1
        or line < 0
        or not 0 < exposure <= period
    ):
        raise ValueError("Invalid clock or geometry")
    offsets = (phase + np.arange(rows) * line) % period
    starts = (np.arange(-1, 1 + bins * dt // period)[:, None] * period + offsets).ravel()
    starts = np.sort(starts[(starts < bins * dt) & (starts + exposure > 0)])
    ends = starts + exposure
    matrix = overlap(starts, ends, bins, dt) if len(starts) else np.empty((0, bins))
    return matrix, ends


def blind_range(rows, line, period, bins, dt):
    """Exact phase extrema for full-duty shutters with pair duration <= period.

    A pair is visible iff some row boundary falls strictly inside it.
    Test the boundaries and open intervals separately in doubled ticks.
    """
    if (
        any(type(x) is not int for x in (rows, line, period, bins, dt))
        or min(rows, bins, dt) < 1
        or line < 0
        or bins % 2
        or period < 2 * dt
    ):
        raise ValueError("Invalid full-duty timing")
    offsets = np.unique(np.arange(rows) * line % period)
    left = np.arange(0, bins, 2) * dt
    # Merge overlapping open intervals per pair before sweeping their endpoints.
    gaps = np.diff(np.r_[offsets, offsets[0] + period])
    # Between consecutive boundaries a pair is blind when both bins fit
    # inside that gap, including exact endpoint coincidences.
    start = (left[:, None] + 2 * dt - (offsets + gaps)[gaps >= 2 * dt]) % period
    width = gaps[gaps >= 2 * dt] - 2 * dt
    if not start.size:
        return dict(minimum=0, maximum=0, best_phase_twice=0, worst_phase_twice=0)
    stop = (start + width) % period
    ticks = np.unique(np.r_[0, start.ravel(), stop.ravel()])
    add = np.bincount(np.searchsorted(ticks, start.ravel()), minlength=len(ticks))
    remove = np.bincount(np.searchsorted(ticks, stop.ravel()), minlength=len(ticks))
    after = np.count_nonzero(stop < start) + np.cumsum(add - remove)
    counts = np.column_stack((after + remove, after)).ravel()
    phases = np.column_stack((2 * ticks, ticks + np.r_[ticks[1:], period])).ravel()
    return dict(
        minimum=int(counts.min()),
        maximum=int(counts.max()),
        best_phase_twice=int(phases[counts.argmin()]),
        worst_phase_twice=int(phases[counts.argmax()]),
    )


def gate_screen(a, ends, dt, size):
    """Recover arbitrary gate sums only if the sum lies in the observation row space."""
    if (
        a.ndim != 2
        or ends.shape != (len(a),)
        or size < 1
        or a.shape[1] % size
        or dt <= 0
        or not np.isfinite(a).all()
        or not np.isfinite(ends).all()
    ):
        raise ValueError("Invalid gate dimensions")
    targets = np.eye(a.shape[1] // size).repeat(size, axis=1)

    def resolved(matrix, t):
        weights = np.linalg.lstsq(matrix.T, t.T, rcond=1e-10)[0]
        return np.max(abs(matrix.T @ weights - t.T), axis=0) < 1e-8

    offline = resolved(a, targets)
    immediate = [
        bool(resolved(a[ends <= (i + 1) * size * dt], t[None])[0]) for i, t in enumerate(targets)
    ]
    return dict(gates=len(targets), offline=int(offline.sum()), by_gate_end=sum(immediate))


def causal_noise_gain(bins, size, fraction):
    """Single full-duty bin clock. RMS gain vs aligned independent equal read noise."""
    if not 0 <= fraction < 1 or size < 1 or bins < size or bins % size:
        raise ValueError("Invalid bin camera")
    if fraction == 0:
        return [1.0] * (bins // size)
    # Only a fraction of the current bin has arrived by the gate deadline.
    # Back substitution gives the unique causal estimator, even when the
    # inverse is too unstable for the numerical least-squares screen.
    gains = []
    for end in range(size, bins + 1, size):
        w = 0.0
        norm = 0.0
        for i in reversed(range(end)):
            w = (float(i >= end - size) - (1 - fraction) * w) / fraction
            norm = np.hypot(norm, w)
        gains.append(float(norm / np.sqrt(size)))
    return gains
