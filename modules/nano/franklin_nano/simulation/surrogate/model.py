"""Level 5 response surfaces for screening, never a substitute for verification.

Fit one observable per model. All values for a given name must use consistent
units. The store accepts numeric simulation outputs, not physical observations
with a claim of measured provenance. Reserve a separate set of design points
for evaluation before training or using a model to rank candidates.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...core.provenance import Quantity, inferred
from ...core.question import Question
from ...core.system import NanoSystem
from ..ladder import Level

MIN_TRAINING_POINTS = 8
Record = tuple[dict[str, float], dict[str, float]]


def _numbers(values: Mapping[str, float]) -> dict[str, float]:
    if not values or not all(isinstance(key, str) and key for key in values):
        raise ValueError("Provide nonempty, named design coordinates and observations")
    result = {k: float(v) for k, v in values.items()}
    if not all(map(math.isfinite, result.values())):
        raise ValueError("Training data and queries must be finite")
    return result


def _quadratic(x: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((np.ones(len(x)), x, x[:, i] * x[:, j]))


class _Surface:
    """Scaled quadratic ridge regression, including pairwise interactions."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        low, high = x.min(0), x.max(0)
        self.center = low / 2 + high / 2
        self.scale = high / 2 - low / 2
        # An invariant feature supplies no information in this fold.
        self.scale[self.scale == 0] = np.inf
        features = _quadratic((x - self.center) / self.scale)
        penalty = np.eye(features.shape[1]) * 1e-4
        penalty[0, 0] = 0  # preserve the intercept
        self.weights = np.linalg.solve(
            features.T @ features + penalty, features.T @ y
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _quadratic((x - self.center) / self.scale) @ self.weights


class Surrogate:
    """Full-data prediction plus a diagnostic spread from grouped cross-validation.

    Sigma combines the out-of-fold RMSE with instability across the fold fits.
    This heuristic is in the target's units and is not a calibrated interval.
    """

    def __init__(self, features: Sequence[str], target: str, *, seed: int = 0):
        if not features or len(set(features)) != len(features) or not target:
            raise ValueError("Require distinct feature names and a target")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.features = tuple(features)
        self.target = target
        self.seed = seed
        self.fitted = False

    def _row(self, design: Mapping[str, float]) -> list[float]:
        values = _numbers(design)
        if values.keys() != set(self.features):
            raise ValueError(f"Expected exactly the features {self.features}")
        return [values[name] for name in self.features]

    def fit(self, data: Sequence[Record]) -> Surrogate:
        self.fitted = False
        rows = [(self._row(d), _numbers(y)[self.target]) for d, y in data if self.target in y]
        x = np.array([d for d, _ in rows])
        designs, group = np.unique(x, axis=0, return_inverse=True)
        if len(designs) < MIN_TRAINING_POINTS:
            raise ValueError(f"Distinct designs below the minimum of {MIN_TRAINING_POINTS}")
        self.lower, self.upper = x.min(0), x.max(0)
        y = np.array([value for _, value in rows])
        self.y_scale = float(np.max(np.abs(y))) or 1.0
        y /= self.y_scale

        # Replicates of a point always share a fold. Each fold fits its own
        # feature normalization without using held-out coordinates.
        order = np.random.default_rng(self.seed).permutation(len(designs))
        prediction = np.empty_like(y)
        self._folds = []
        for indices in np.array_split(order, 4):
            test = np.isin(group.ravel(), indices)
            surface = _Surface(x[~test], y[~test])
            prediction[test] = surface(x[test])
            self._folds.append(surface)
        self.validation_rmse = float(np.sqrt(np.mean((prediction - y) ** 2))) * self.y_scale
        if not math.isfinite(self.validation_rmse):
            raise ValueError("Nonfinite validation error")
        self._model = _Surface(x, y)
        self.distinct_points = len(designs)
        payload = json.dumps([self.features, self.target, self.seed, rows], allow_nan=False)
        self.training_digest = hashlib.sha256(payload.encode()).hexdigest()
        self.fitted = True
        return self

    def in_domain(self, design: Mapping[str, float]) -> bool:
        """Test the observed axis-aligned range. Interior gaps are not detected."""
        if not self.fitted:
            raise ValueError("Untrained surrogate")
        x = self._row(design)
        return bool(np.all(self.lower <= x) and np.all(self.upper >= x))

    def predict(self, design: Mapping[str, float]) -> tuple[float, float]:
        """Return mean and spread. Outside the training box both are exploratory."""
        if not self.fitted:
            raise ValueError("Untrained surrogate")
        x = np.array([self._row(design)])
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(self._model(x)[0]) * self.y_scale
            spread = float(np.std([m(x)[0] for m in self._folds])) * self.y_scale
            sigma = math.hypot(self.validation_rmse, spread)
        if not (math.isfinite(mean) and math.isfinite(sigma)):
            raise ValueError("Nonfinite prediction. Check query scale and training support")
        return mean, sigma


class SurrogateStore:
    """Collect a consistent design schema, allowing partially observed outputs."""

    def __init__(self):
        self.data: list[Record] = []

    def observe(self, design: Mapping[str, float], outputs: Mapping[str, float]) -> None:
        if self.data and self.data[0][0].keys() != design.keys():
            raise ValueError("Inconsistent design coordinates")
        self.data.append((_numbers(design), _numbers(outputs)))

    def ready_for(self, target: str) -> tuple[bool, str]:
        n = len({tuple(sorted(d.items())) for d, y in self.data if target in y})
        if n < MIN_TRAINING_POINTS:
            return False, f"untrained: {n} of {MIN_TRAINING_POINTS} distinct designs for {target}"
        return True, ""

    def train(self, target: str, *, seed: int = 0) -> Surrogate:
        ready, why = self.ready_for(target)
        if not ready:
            raise ValueError(why)
        return Surrogate(sorted(self.data[0][0]), target, seed=seed).fit(self.data)


class SurrogateBackend:
    """Register a fitted response surface with a declared unit and feature map.

    The generic ladder starts untrained and cannot silently supply predictions.
    A caller must supply the mapping from NanoSystem to the training units.
    """

    level = Level.SURROGATE

    def __init__(
        self,
        model: Surrogate | None = None,
        *,
        unit: str = "",
        design: Callable[[NanoSystem], Mapping[str, float]] | None = None,
    ):
        self.model, self.unit, self.design = model, unit, design
        self.name = f"surrogate:quadratic:{model.target if model else 'untrained'}"

    def produces(self) -> frozenset[str]:
        return frozenset([self.model.target]) if self.model else frozenset()

    def requires(self) -> frozenset[str]:
        return frozenset()

    def availability(self) -> tuple[bool, str]:
        if self.model is None or not self.model.fitted:
            return False, "untrained surrogate"
        if not self.unit or self.design is None:
            return False, "missing output unit or feature map"
        return True, ""

    def cost_seconds(self, system: NanoSystem, question: Question) -> float:
        return 0.001  # planning estimate for evaluating an already fitted model

    def _estimate(self, system: NanoSystem) -> Quantity:
        ready, why = self.availability()
        if not ready:
            raise RuntimeError(why)
        assert self.model is not None and self.design is not None
        point = self.design(system)
        if not self.model.in_domain(point):
            raise ValueError("Design outside the training range")
        mean, spread = self.model.predict(point)
        return inferred(
            mean, self.unit, source=f"{self.name}:{self.model.training_digest}",
            sigma=spread or None,
        )

    def expected_sigma(self, system: NanoSystem, question: Question) -> float:
        try:
            return self._estimate(system).relative_sigma()
        except (ValueError, RuntimeError):
            return math.inf

    def run(self, system: NanoSystem, question: Question, inputs: dict[str, Any]) -> dict:
        estimate = self._estimate(system)
        assert self.model is not None
        return {self.model.target: estimate}
