"""A dimensionless feedback-loop fixture. No hardware or tissue backend."""

from typing import Callable

import numpy as np


class SimulatedPopulation:
    """Independent leaky states with saturating inputs and seeded innovations.

    This is a synthetic control for checking time alignment and coupling
    diagnostics. Its coefficients and unitless samples have no physical fit.
    Reusing an instance continues the same state and random sequence.
    """

    def __init__(self, *, coupling_gain: float, seed: int, channels: int = 1):
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not np.isscalar(coupling_gain) or np.iscomplexobj(coupling_gain):
            raise ValueError("Require a scalar real coupling gain")
        if not np.isfinite(float(coupling_gain)):
            raise ValueError("Require finite coupling gain")
        self.coupling_gain = float(coupling_gain)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._state = np.zeros(channels)

    def available(self) -> tuple[bool, str]:
        return True, "Synthetic feedback model"

    def observe(self) -> np.ndarray:
        return self._state.copy()

    def step(self, stimulus) -> np.ndarray:
        """Advance one tick. Zero gain isolates the population from the substrate."""
        drive = np.asarray(stimulus, dtype=float)
        if drive.shape != self._state.shape or not np.isfinite(drive).all():
            raise ValueError("Expected one finite stimulus per population channel")
        noise = self._rng.normal(0.0, 0.1, size=drive.shape)
        self._state = 0.5 * self._state + 0.5 * np.tanh(self.coupling_gain * drive) + noise
        return self.observe()


class TissueInterface:
    """Explicitly unavailable marker. All executable loops are simulated."""

    def available(self) -> tuple[bool, str]:
        return False, "No regulated tissue interface or IRB workflow is implemented"

    def observe(self) -> np.ndarray:
        raise NotImplementedError(self.available()[1])

    def step(self, stimulus):
        raise NotImplementedError(self.available()[1])


def bidirectional_session(
    substrate: Callable[[np.ndarray], np.ndarray],
    population: SimulatedPopulation | TissueInterface,
    *,
    samples: int,
) -> dict:
    """Record aligned sample-by-channel arrays and the simulation seed.

    At tick t the substrate observes population[t]. Its return value becomes
    substrate[t] and drives population[t+1]. The caller owns any substrate
    randomness and must record its seed separately.
    """
    ok, reason = population.available()
    if not ok:
        raise RuntimeError(f"Population unavailable: {reason}")
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    neural = np.empty((samples, population.observe().size))
    drives = np.empty_like(neural)
    for t in range(samples):
        neural[t] = population.observe()
        drive = np.asarray(substrate(neural[t].copy()), dtype=float)
        population.step(drive)
        drives[t] = drive
    return {
        "substrate": drives,
        "population": neural,
        "seed": population.seed,
        "coupling_gain": population.coupling_gain,
        "physical_validation": False,
    }
