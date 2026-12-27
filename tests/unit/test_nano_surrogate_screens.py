"""Screening estimates have to survive withheld points and retain their provenance."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / "nano"))

from franklin_nano.core.provenance import Provenance  # noqa: E402
from franklin_nano.core.question import Question  # noqa: E402
from franklin_nano.core.system import Geometry, Medium, NanoSystem  # noqa: E402
from franklin_nano.optimization.loop import DesignSpace, optimise  # noqa: E402
from franklin_nano.simulation.ladder import Ladder, Level, default_ladder  # noqa: E402
from franklin_nano.simulation.surrogate.model import (  # noqa: E402
    MIN_TRAINING_POINTS,
    Surrogate,
    SurrogateBackend,
    SurrogateStore,
)


def _grid():
    store = SurrogateStore()
    for x in np.linspace(1, 3, 5):
        for y in np.linspace(1000, 5000, 5):
            store.observe({"x": x * 1e-9, "y": y}, {"signal": x * y + y + x**2})
    return store


def test_quadratic_recovers_withheld_points_with_unequal_units():
    store = _grid()
    model = store.train("signal", seed=103)
    assert model.distinct_points == 25
    assert model.validation_rmse < 2
    for x, y in [(1.5, 1750), (2.25, 3700), (2.7, 2100)]:
        point = {"y": y, "x": x * 1e-9}
        assert model.in_domain(point)
        mean, sigma = model.predict(point)
        assert mean == pytest.approx(x * y + y + x**2, abs=1)
        assert sigma >= model.validation_rmse
        repeat = store.train("signal", seed=103)
        assert repeat.training_digest == model.training_digest
        assert repeat.predict(point) == (mean, sigma)


def test_repeats_and_missing_observables_cannot_fake_design_coverage():
    store = SurrogateStore()
    for i in range(MIN_TRAINING_POINTS):
        store.observe({"x": 0}, {"ok": i})
        store.observe({"x": i}, {"other": i})
    assert not store.ready_for("ok")[0]
    assert store.ready_for("other")[0]
    model = store.train("other")
    with pytest.raises(ValueError, match="below the minimum"):
        model.fit([])
    with pytest.raises(ValueError, match="Untrained"):
        model.predict({"x": 1})


def test_noise_in_repeated_observations_survives_in_spread():
    store = SurrogateStore()
    for n in range(12):
        for noise in (-1, 1):
            store.observe({"x": n}, {"value": 5 + noise})
    mean, sigma = store.train("value").predict({"x": 3})
    assert mean == pytest.approx(5)
    assert sigma >= 1


def test_training_and_queries_guard_against_invalid_inputs():
    store = _grid()
    with pytest.raises(ValueError, match="finite"):
        store.observe({"x": 1, "y": 0}, {"signal": np.nan})
    with pytest.raises(ValueError, match="Inconsistent"):
        store.observe({"x": 1}, {"signal": 1})
    with pytest.raises(ValueError, match="Untrained"):
        Surrogate(["x"], "signal").in_domain({"x": 0})
    model = store.train("signal")
    with pytest.raises(ValueError, match="features"):
        model.predict({"x": 0, "wrong": 1})
    with pytest.raises(ValueError, match="finite"):
        model.predict({"x": math.inf, "y": 0})


def test_ladder_requires_calibration_and_labels_its_output():
    backend = next(b for b in default_ladder().backends() if b.level == Level.SURROGATE)
    assert not backend.availability()[0]
    model = _grid().train("signal")
    question = Question("signal")
    system = NanoSystem("probe", Geometry((2e-9, 1e-6, 1e-6)), Medium("air"))
    backend = SurrogateBackend(
        model, unit="1", design=lambda s: {"x": s.geometry.extent_m[0], "y": 3500}
    )
    ladder = Ladder([backend])
    plan = ladder.plan(system, question)
    assert plan.satisfiable and plan.within_tolerance
    value = ladder.execute(plan, system)["signal"]
    assert value.provenance == Provenance.INFERRED
    assert model.training_digest in value.source
    assert value.sigma is not None and value.sigma > 0
    system.geometry.extent_m = (1e-6, 1e-6, 1e-6)
    assert math.isinf(backend.expected_sigma(system, question))
    with pytest.raises(ValueError, match="outside"):
        ladder.execute(plan, system)


def test_optimizer_verifies_predictions_against_the_objective():
    def objective(point):
        return 1 - (point["x"] - .35) ** 2, {}

    space = DesignSpace({"x": (0., 1.)}, lambda system, design: design)
    result = optimise(None, space, objective, baseline={"x": 0.}, surrogate_candidates=40)
    assert result.evaluations_by_level["surrogate"] == 40
    assert result.evaluations_by_level["verification"] == 2
    assert result.best_score == objective(result.best_design)[0]
