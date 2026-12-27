"""Independent molecular centers with a dark-state write and destructive fluorescence probe."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import Avogadro
from scipy.special import gammaln

from .photoswitch import late_ceiling


def cross_section_m2(extinction):
    """Convert decadic molar extinction in M^-1 cm^-1 to area per center."""
    if not np.isfinite(extinction) or extinction <= 0:
        raise ValueError("Expected positive molar extinction")
    return np.log(10) * 0.1 * extinction / Avogadro


def poisson_peak(background):
    """Total variation between a Poisson count and that count shifted by one."""
    if not np.isfinite(background) or background < 0:
        raise ValueError("Expected nonnegative background")
    if background == 0:
        return 1.0
    k = np.floor(background)
    return float(np.exp(k * np.log(background) - background - gammaln(k + 1)))


@dataclass(frozen=True)
class LateProbe:
    off_yield: float
    fluorescence: float
    detection: float
    background: float

    def __post_init__(self):
        if (
            not 0 < self.off_yield <= 1
            or not 0 <= self.fluorescence <= 1 - self.off_yield
            or not 0 <= self.detection <= 1
        ):
            raise ValueError("Invalid branching or detection probability")
        poisson_peak(self.background)

    def upper(self, write, probe, per_center):
        """Single integrated late count. Bound valid for any number of centers.

        Couple two histories using common probe noise for unchanged centers.
        A changed center can remove at most probe * per_center absorptions
        in expectation. Total potential write events cannot exceed q * write.
        Each missing count shifts independent Poisson background by one.
        """
        if not np.isfinite([write, probe, per_center]).all() or min(write, probe, per_center) < 0:
            raise ValueError("Invalid photon budget")
        p = min(1.0, per_center)
        lost = min(write * self.off_yield * p, 1.0) * probe * self.fluorescence * self.detection
        return float(
            min(
                late_ceiling(write, self.off_yield),
                0.5 + 0.5 * lost * poisson_peak(self.background),
            )
        )

    def exposure(self, centers, per_center):
        """Fixed, equal sharing of the intercepted flux with no rerouting after switching."""
        if (
            type(centers) is not int
            or centers <= 0
            or not np.isfinite(per_center)
            or per_center < 0
        ):
            raise ValueError("Invalid count or interception")
        return -np.expm1(-centers * per_center) / centers

    def expected(self, write, probe, centers, per_center):
        self.upper(write, probe, per_center)
        f = self.exposure(centers, per_center)
        live = centers * np.exp(-write * f * self.off_yield)
        emitted = -np.expm1(-probe * f * self.off_yield) * self.fluorescence / self.off_yield
        return float(live * emitted * self.detection + self.background)

    def sample(self, write, probe, centers, per_center, rng, *, read_noise=0.0):
        """Exact aggregate sampler for fixed exposure, independent Poisson thinning.

        Sample the switching subset only. Conditioned on switching, its
        first-event times follow a truncated exponential in exposure units.
        """
        w = np.asarray(write, dtype=float)
        if (
            w.ndim != 1
            or not w.size
            or not np.isfinite(w).all()
            or w.min() < 0
            or not np.isfinite(read_noise)
            or read_noise < 0
        ):
            raise ValueError("Need finite nonnegative records")
        self.upper(w.max(), probe, per_center)
        f = self.exposure(centers, per_center)
        live = rng.binomial(centers, np.exp(-w * f * self.off_yield))
        duration = probe * f
        prob = -np.expm1(-duration * self.off_yield)
        stopped = rng.binomial(live, prob)
        dwell = (live - stopped) * duration
        if stopped.sum():
            idx = np.repeat(np.arange(len(w)), stopped)
            times = -np.log1p(-rng.random(len(idx)) * prob) / self.off_yield
            dwell += np.bincount(idx, weights=times, minlength=len(w))
        adc = rng.poisson(dwell * self.fluorescence * self.detection + self.background)
        return adc + rng.normal(0.0, read_noise, len(w))
