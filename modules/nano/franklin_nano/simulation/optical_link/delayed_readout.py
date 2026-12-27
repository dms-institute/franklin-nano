"""Delayed optical observations without access to prompt light or test labels."""

from dataclasses import dataclass

import numpy as np

from . import gated


def _observations(values):
    x = np.asarray(values, float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty matrix of detector readings")
    return x


@dataclass(frozen=True)
class LinearReadout:
    """A fixed least-squares readout. Only an affine map precedes the decision."""

    center: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, counts, target):
        x = _observations(counts)
        y = np.asarray(target)
        if y.shape != (len(x),) or not np.isin(y, (0, 1)).all() or y.sum() * 2 != len(y):
            raise ValueError("Need balanced binary training labels")
        center = x.mean(0)
        weights = np.linalg.lstsq(x - center, y.astype(float) - 0.5, rcond=None)[0]
        return cls(center, weights)

    def predict(self, counts):
        x = _observations(counts)
        if x.shape[1:] != self.center.shape:
            raise ValueError("Detector count changed")
        return (x - self.center) @ self.weights > 0


def delayed_ceiling(bank, pulses, baseline, dt_s, gap_s, gate_s, collection, *, reset=False):
    """Bound equal-prior, two-site parity accuracy with arbitrary known starting states.

    Grant the second site choice, both profiles, and each detection's source
    center. Conditional on its initial state each center has one Bernoulli
    opportunity. Minimize affinity over both initial states separately per
    site. The product is a lower bound on affinity for any starting pattern
    independent of the current message. No prompt or future observations.
    """
    x = _observations(pulses)
    baseline = np.asarray(baseline, float)
    if (
        baseline.shape != x.shape[1:]
        or not np.isfinite(gap_s)
        or gap_s < 0
        or not np.isfinite(gate_s)
        or gate_s <= 0
    ):
        raise ValueError("Invalid rest waveform or gate")
    light = np.vstack((x, baseline))
    fresh = gated.advance(bank, np.zeros(len(light)), light, dt_s)
    carry = gated.advance(bank, np.ones(len(light)), light, dt_s) - fresh
    survive = 0.0 if reset else np.exp(-gap_s / bank.lifetime_s)
    shape = (len(x), len(x))
    log_overlap = np.zeros(shape)
    # By symmetry take the second symbol to be at A. At B the second write rests.
    for second in (slice(None, -1), slice(-1, None)):
        minimal = np.ones(shape)
        for initial in (0, 1):
            first = (fresh + initial * carry) * survive

            def events(p, second=second):
                end = fresh[second][None, :] + p * carry[second][None, :]
                return bank.delayed(end, gap_s, gate_s, collection)

            a = events(first[:-1, None])
            b = events(first[-1])
            # Squared root differences avoid cancellation when a and b nearly agree.
            distance = ((np.sqrt(a) - np.sqrt(b)) ** 2 + (np.sqrt(1 - a) - np.sqrt(1 - b)) ** 2) / 2
            minimal = np.minimum(minimal, np.maximum(0.0, 1 - distance))
        with np.errstate(divide="ignore"):
            log_overlap += bank.centers * np.log(minimal)
    return (1 + np.sqrt(-np.expm1(2 * log_overlap))) / 2
