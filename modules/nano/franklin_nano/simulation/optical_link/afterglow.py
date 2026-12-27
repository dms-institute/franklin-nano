"""Delayed photon counting after a finite optical write. Independent two-state centers."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Afterglow:
    centers: int
    lifetime_s: float
    capture_fraction: float
    radiative_yield: float

    def __post_init__(self):
        if (
            type(self.centers) is not int
            or self.centers < 1
            or not np.isfinite(self.lifetime_s)
            or self.lifetime_s <= 0
            or not 0 <= self.capture_fraction <= 1
            or not 0 <= self.radiative_yield <= 1
        ):
            raise ValueError("Invalid storage, capture or release parameters")

    def occupation(self, photons, dt_s):
        """Exact end-of-write probability for Poisson excitation and exponential decay.

        The tap illuminates identical centers uniformly. Hits on occupied
        centers are lost. An early release can be followed by re-excitation.
        """
        flux = np.asarray(photons, float)
        if (
            flux.ndim != 2
            or not flux.size
            or not np.isfinite(flux).all()
            or flux.min() < 0
            or not np.isfinite(dt_s)
            or dt_s <= 0
        ):
            raise ValueError("Expected nonnegative incident photons and positive clock")
        p = np.zeros(len(flux))
        for row in flux.T:
            pump = row * self.capture_fraction / self.centers
            rate = pump + dt_s / self.lifetime_s
            p += (pump / rate - p) * (-np.expm1(-rate))
        return p

    def delayed(self, p, gap_s, window_s, detect):
        """Probability of a detected photon per center in a dark read gate."""
        p = np.asarray(p, float)
        if (
            not np.isfinite([gap_s, window_s, detect]).all()
            or gap_s < 0
            or window_s <= 0
            or not 0 <= detect <= 1
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise ValueError("Invalid occupation or delayed gate")
        return (
            p
            * np.exp(-gap_s / self.lifetime_s)
            * (-np.expm1(-window_s / self.lifetime_s))
            * self.radiative_yield
            * detect
        )
