"""Photon-limited two-pool approximation to a coupled optical state bank.

Each pool can hold one excitation per center. No center emits more than once
per release. Transfer only redistributes stored excitations. This upper-level
model does not supply a microscopic material or a fitted transfer rate.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OpticalBank:
    centers_per_pool: int
    lifetime_s: float
    exchange_s_inv: float
    radiative_yield: float
    pair_rate_s_inv: float = 0.
    pair_yield: float = 0.

    def __post_init__(self):
        if (type(self.centers_per_pool) is not int or self.centers_per_pool <= 0
                or not np.isfinite([self.lifetime_s, self.exchange_s_inv,
                                    self.radiative_yield, self.pair_rate_s_inv,
                                    self.pair_yield]).all()
                or self.pair_rate_s_inv < 0 or not 0 <= self.pair_yield <= 1
                or self.lifetime_s <= 0 or self.exchange_s_inv < 0
                or not 0 <= self.radiative_yield <= 1):
            raise ValueError("Invalid center count, rates or yield")

    def propagate(self, incident, dt_s, *, substeps=4, reset_at=None):
        """Integrate batch x time x two optical inputs. Units are photon counts.

        Within a substep the per-center pump is p and the release rate is b.
        Solve x' = p*(1-x) - b*x for occupancy x including its time integral.
        Exchange conserves the mean and damps the difference at twice the
        exchange rate. Use symmetric splitting, checking convergence separately.
        A reset moves any discarded excitation into the loss ledger.
        """
        incident = np.asarray(incident, dtype=float)
        if (incident.ndim != 3 or not incident.size or incident.shape[2] != 2
                or not np.all(np.isfinite(incident)) or incident.min() < 0
                or not np.isfinite(dt_s) or dt_s <= 0
                or type(substeps) is not int or substeps < 1):
            raise ValueError("Need finite, nonnegative two-pool records and a positive clock")
        if reset_at is not None and not 0 < reset_at < incident.shape[1]:
            raise ValueError("Reset must be inside the record")
        c = self.centers_per_pool
        release = dt_s / (self.lifetime_s * substeps)
        transfer = -.5 * np.expm1(-self.exchange_s_inv * dt_s / substeps)
        x = np.zeros((len(incident), 2))
        emitted = np.zeros_like(incident)
        losses = np.zeros(len(x))
        paired = np.zeros(incident.shape[:2])
        half_rate = self.pair_rate_s_inv * dt_s / (2 * substeps)

        def interact(state, frame):
            # Exact half step for dx/dt = dy/dt = -k*x*y. The difference
            # is invariant. Each event consumes two excitations and emits
            # at most one photon in a separate band (count ledger only).
            lo = np.minimum(state[:, 0], state[:, 1])
            hi = np.maximum(state[:, 0], state[:, 1])
            diff = hi - lo
            ratio = np.divide(-np.expm1(-half_rate * diff), diff,
                              out=np.full_like(diff, half_rate), where=diff > 0)
            take = np.minimum(lo, hi * lo * ratio / (1 + lo * ratio))
            paired[:, frame] += c * self.pair_yield * take
            losses[:] += c * (2 - self.pair_yield) * take
            return state - take[:, None]


        def swap(a):
            return a + transfer * (a[:, ::-1] - a)

        for i in range(incident.shape[1]):
            if i == reset_at:
                losses += c * x.sum(axis=1)
                x.fill(0)
            load = incident[:, i] / substeps
            pump = load / c
            equilibrium = pump / (pump + release)
            fraction = -np.expm1(-pump - release)
            for _ in range(substeps):
                if half_rate:
                    x = interact(x, i)
                x = swap(x)
                avg = equilibrium + (x - equilibrium) * (fraction / (pump + release))
                released = c * release * avg
                emitted[:, i] += self.radiative_yield * released
                losses += (load * avg + (1 - self.radiative_yield) * released).sum(1)
                x = swap(x + (equilibrium - x) * fraction)
                if half_rate:
                    x = interact(x, i)
        return dict(emitted=emitted, paired=paired, lost=losses, stored=c*x)
