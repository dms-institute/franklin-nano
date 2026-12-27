"""Receiver nonlinearity, feedback, geometry and independent optical controls."""

from dataclasses import replace

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.interferometer import Interferometer

from physical_agent.hardware.nano_microscope import Bench
from scripts.bci_duplex.photonic import MZM, TILE, assess, delayed, geometry, screen


def test_transfer_and_energy():
    w = MZM.half_wave_v
    np.testing.assert_allclose(
        MZM.transmission(np.array([0, w, 2 * w, -w])), [MZM.floor, 1, MZM.floor, 1]
    )
    assert 1700 < MZM.peak_e < 1800
    assert replace(MZM, laser_w=2 * MZM.laser_w).peak_e == 2 * MZM.peak_e
    assert replace(MZM, loss_db=25).peak_e == pytest.approx(0.1 * MZM.peak_e)


@pytest.mark.parametrize(
    "bad", [dict(loss_db=-1), dict(half_wave_v=0), dict(efficiency=1.1), dict(gate_s=np.nan)]
)
def test_invalid_device(bad):
    with pytest.raises(ValueError):
        Interferometer(**bad)


def test_feedback_and_reset():
    drive = MZM.half_wave_v * np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    for reset, expected in ((False, [0, 1, 1, 0]), (True, [0, 1, 0, 1])):
        out, peak = MZM.sequence(drive, np.random.default_rng(1), feedback=-1.0, reset=reset)
        np.testing.assert_allclose(out[:, 1], expected, atol=0.1)
        assert peak < 1.2 * MZM.half_wave_v
    with pytest.raises(ValueError, match="clipped"):
        replace(MZM, well_e=100).sequence(drive, np.random.default_rng(5))


def test_geometry_and_memory():
    b = Bench()
    t = geometry(b)
    assert t.reporters_per_unit == 2000
    assert t.units * t.actuator_fraction * t.beam()[0] == pytest.approx(
        TILE.units * TILE.actuator_fraction * TILE.beam()[0]
    )
    budget = brightness(b.device, b.scope, b.values["particle_diameter_m"], t)
    assert budget["size_m"] < t.spacing_m
    assert sum(budget["image_fractions"]) <= 1
    scores = delayed(t, budget, range(6))["mean"]
    assert scores["loop"] > 0.95 and scores["digital"] > 0.95
    assert 0.44 < scores["reset"] < 0.56 and 0.44 < scores["late_only"] < 0.56
    assert screen(100)["mos2_ratio"] == pytest.approx(2 * screen(50)["mos2_ratio"])


def test_joint_score_does_not_hide_timing_misses():
    y = np.array([False, True, True, False])
    result = assess(y, y, np.array([True, True, True, False]))
    assert result["dual"]["joint"]["count"] == 0
    assert result["all"]["xor"]["count"] == 4
