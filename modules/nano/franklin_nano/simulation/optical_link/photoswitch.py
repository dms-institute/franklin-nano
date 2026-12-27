"""Photon-limited passive memory, independent of any biological preparation."""

from dataclasses import dataclass

import numpy as np


def late_ceiling(photons, effective_yield):
    """Equal prior bit, Poisson write pulse versus dark, no direct access to pulse.

    Even an oracle distinguishing one switch event from zero cannot detect a
    write if the state is unchanged. Perfect state retention is assumed.
    """
    if (
        not np.isfinite([photons, effective_yield]).all()
        or photons < 0
        or not 0 <= effective_yield <= 1
    ):
        raise ValueError("Invalid photons or probability")
    return 1 - 0.5 * np.exp(-photons * effective_yield)


@dataclass(frozen=True)
class PhotoSwitch:
    """Optimistic two-state center with exclusive fluorescence and off events."""

    dark_yield: float
    fluorescence: float
    interception: float
    centers: int

    def __post_init__(self):
        if (
            not 0 <= self.dark_yield <= 1
            or not 0 <= self.fluorescence <= 1 - self.dark_yield
            or not 0 <= self.interception <= 1
            or type(self.centers) is not int
            or self.centers < 1
        ):
            raise ValueError("Invalid center count or branching probabilities")

    def collect(self, pulses, rng, *, detection, reset=False):
        """Sum fluorescence over two pulses. A dark center stays dark until reset.

        Poisson thinning gives independent clocks for absorption leading to
        switching and emission. Sample the first switch in exposure units,
        then integrate the fluorescent process up to that random time.
        No saturation of the cycling transition or recovery between pulses.
        """
        p = np.asarray(pulses, dtype=float)
        if (
            p.ndim != 2
            or p.shape[1] != 2
            or not p.size
            or not np.isfinite(p).all()
            or p.min() < 0
            or not 0 <= detection <= 1
        ):
            raise ValueError("Need nonnegative photon pairs and a detection probability")
        exposure = p * (self.interception / self.centers)
        live = np.ones((len(p), self.centers), dtype=bool)
        counts = np.zeros_like(p)
        for j in range(2):
            if reset:
                live.fill(True)
            limit = exposure[:, j, None]
            if self.dark_yield:
                stop = rng.exponential(1 / self.dark_yield, live.shape)
                dwell = np.minimum(stop, limit) * live
                live &= stop > limit
            else:
                dwell = limit * live
            counts[:, j] = rng.poisson(dwell.sum(1) * self.fluorescence * detection)
        return counts
