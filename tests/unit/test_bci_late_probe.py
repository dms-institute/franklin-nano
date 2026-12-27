"""Independent checks of single-count passive memory."""

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.late_probe import (
    LateProbe,
    cross_section_m2,
    poisson_peak,
)
from franklin_nano.simulation.optical_link.photoswitch import PhotoSwitch
from scipy.stats import poisson

from scripts.bci_duplex.late_probe import trial

MODEL = LateProbe(0.002, 0.57, 0.12, 355.0)


@pytest.mark.parametrize("mu", [0.0, 0.1, 1.0, 3.3, 355.0])
def test_background_shift(mu):
    pmf = poisson.pmf(np.arange(1000), mu)
    assert np.abs(np.diff(np.r_[0.0, pmf, 0.0])).sum() / 2 == pytest.approx(poisson_peak(mu))


def test_bound():
    p = cross_section_m2(45000) / ((470e-9) ** 2 / (np.pi * 1.2**2))
    assert p == pytest.approx(3.52e-7, rel=0.01)
    assert MODEL.upper(4301, 4301, p) < 0.50001
    assert MODEL.upper(0.0, 1000.0, p) == 0.5
    assert MODEL.upper(4301.0, 0.0, p) == 0.5
    assert 800000 * MODEL.exposure(800000, p) == pytest.approx(0.24565, abs=0.0001)


def test_aggregate_matches_independent_centers():
    model = LateProbe(0.1, 0.6, 0.8, 0)
    ratio = 0.2
    centers = 12
    fraction = centers * model.exposure(centers, ratio)
    pulses = np.full((40000, 2), 140.0)
    baseline = PhotoSwitch(0.1, 0.6, fraction, centers).collect(
        pulses, np.random.default_rng(1), detection=0.8
    )
    aggregate = model.sample(pulses[:, 0], 140.0, centers, ratio, np.random.default_rng(2))
    mean = model.expected(140.0, 140.0, centers, ratio)
    assert aggregate.mean() == pytest.approx(mean, rel=0.02)
    assert aggregate.mean() == pytest.approx(baseline[:, 1].mean(), rel=0.02)
    assert aggregate.var() == pytest.approx(baseline[:, 1].var(), rel=0.04)


def test_strong_control_and_reset():
    assert trial(MODEL, 4301, 4, 20.0, 12, 1.2) > 0.80
    assert abs(trial(MODEL, 4301, 4, 20.0, 12, 1.2, reset=True) - 0.5) < 0.03


def test_invalid_inputs():
    with pytest.raises(ValueError):
        MODEL.exposure(0, 0.2)
    with pytest.raises(ValueError):
        MODEL.upper(2, 1, np.nan)
    with pytest.raises(ValueError):
        LateProbe(0.9, 0.2, 0.1, 1)
    with pytest.raises(ValueError):
        MODEL.sample(np.array([0.0, -1.0]), 10.0, 1, 0.1, np.random.default_rng(0))


def test_hypothetical_control_needs_collective_response():
    from scripts.bci_duplex.late_probe import collective_control

    def check(s):
        return collective_control(MODEL, 4301, 800000, 3.52e-7, range(4), 1.2, s)["mean"]

    assert 0.48 < check(0) < 0.52
    assert 0.88 < check(1) < 0.95
