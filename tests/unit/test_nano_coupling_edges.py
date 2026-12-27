"""Degenerate traces, nonlinear dependence and simulation timing controls."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / "nano"))

from franklin_nano.neural_field.coupling import (  # noqa: E402
    coupling_report,
    granger_causality,
    transfer_entropy,
)
from franklin_nano.neural_field.interface import (  # noqa: E402
    SimulatedPopulation,
    bidirectional_session,
)


def test_constant_source_has_no_phase_or_information():
    report = coupling_report(np.full(300, 7.), np.random.default_rng(27).normal(size=300))
    assert report.direction() == "no detectable coupling"
    assert report.granger_reverse == report.phase_locking == 0
    assert report.transfer_entropy_forward == report.transfer_entropy_reverse == 0
    with pytest.raises(ValueError):
        report.direction(alpha=0)


def test_nonlinear_dependency_can_escape_linear_estimator():
    x = np.random.default_rng(421).uniform(-1, 1, size=5000)
    y = np.r_[0, x[:-1] ** 2]
    assert granger_causality(x, y) < .01
    assert transfer_entropy(x, y) > .5
    assert transfer_entropy(y, x) < .05


def test_linear_measure_is_scale_invariant_for_exact_driver():
    x = np.random.default_rng(0).normal(size=400)
    y = np.r_[0, x[:-1]]
    score = granger_causality(x, y)
    assert 1 < score < np.inf
    assert granger_causality(1e-80 * x, 1e90 * y) == pytest.approx(score)
    assert granger_causality(x, x) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize(
    "invalid", [np.ones(4), np.ones(11), np.full(10, np.nan), np.ones((10, 1))]
)
def test_reject_short_unaligned_or_invalid_traces(invalid):
    with pytest.raises(ValueError):
        coupling_report(invalid, np.ones(10))


def test_one_tick_delay_seed_and_mutable_substrate_buffers():
    def session(gain):
        population = SimulatedPopulation(coupling_gain=gain, seed=17, channels=2)
        command = np.zeros(2)

        def substrate(obs):
            obs[:] = np.nan  # Writing to the observation must not mutate the trace.
            command[0] += 1
            return command

        return bidirectional_session(substrate, population, samples=20)

    isolated, driven = session(0), session(1)
    assert not driven["physical_validation"] and driven["seed"] == 17
    np.testing.assert_array_equal(driven["substrate"][:, 0], np.arange(1, 21))
    np.testing.assert_array_equal(driven["population"], session(1)["population"])
    diff = driven["population"] - isolated["population"]
    np.testing.assert_array_equal(diff[:, 1], 0)
    assert diff[0, 0] == 0
    assert diff[1, 0] == pytest.approx(.5 * np.tanh(1))


def test_reject_bad_stimulus_before_advancing():
    pop = SimulatedPopulation(coupling_gain=1, seed=12)
    for bad in ([np.inf], [1, 1], []):
        with pytest.raises(ValueError):
            pop.step(bad)
    fresh = SimulatedPopulation(coupling_gain=1, seed=12)
    np.testing.assert_array_equal(pop.step([1]), fresh.step([1]))
