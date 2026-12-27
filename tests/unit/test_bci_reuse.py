"""Bound the physical assumptions and check measurement reuse."""

from dataclasses import replace

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.photoswitch import PhotoSwitch, late_ceiling

from physical_agent.hardware.nano_microscope import Bench
from scripts.bci_duplex import library, trial
from scripts.bci_duplex.limits import compare_energy
from scripts.bci_duplex.photonic import geometry
from scripts.bci_duplex.reuse import features


def test_photon_bound():
    assert late_ceiling(0, 1) == 0.5
    assert late_ceiling(1000, 0) == 0.5
    assert late_ceiling(1000, np.log(5) / 1000) == pytest.approx(0.9)
    assert late_ceiling(4301, 6.9e-6) < 0.52
    with pytest.raises(ValueError):
        late_ceiling(10, 1.1)


def test_photoswitch_ensemble_mean():
    # With one center, mean fluorescent dwell is the integrated survival function.
    q = 0.05
    bank = PhotoSwitch(q, 0.6, 1.0, 1)
    pulses = np.full((50000, 2), 20.0)
    first = 0.6 * (1 - np.exp(-1)) / q
    out = bank.collect(pulses, np.random.default_rng(6), detection=1.0)
    np.testing.assert_allclose(out.mean(0), [first, first * np.exp(-1)], rtol=0.03)
    reset = bank.collect(pulses, np.random.default_rng(6), detection=1.0, reset=True)
    np.testing.assert_allclose(reset.mean(0), [first, first], rtol=0.03)
    for bad in (dict(centers=0), dict(interception=-1.0), dict(dark_yield=0.9)):
        with pytest.raises(ValueError):
            replace(bank, **bad)


def test_shared_readout():
    b = Bench()
    t = replace(geometry(b), memory_fraction=0.0)

    def optical(f):
        return brightness(b.device, b.scope, b.values["particle_diameter_m"], t, read_scale=f)

    with pytest.raises(ValueError):
        optical(0.0)
    full = optical(1.0)
    low = optical(0.65)
    assert low["memory_input_per_bin"] == 0
    assert low["read_power_intercepted_w"] == pytest.approx(0.65 * full["read_power_intercepted_w"])
    np.testing.assert_allclose(low["direct_e"], np.array(full["direct_e"]) * 0.65, rtol=0.001)
    catalog = library.build(b, t)
    curves, reader = catalog.observations(b, t, low)
    observed = []

    def save(counts, shifts):
        observed.append((counts.copy(), shifts.copy()))

    args = (catalog, curves, reader, b, t, low, "actuated", True, 4, 55444)
    _, record, example = trial.run_condition(*args, observe_counts=save, keep_example=True)
    _, control, _ = trial.run_condition(*args)
    np.testing.assert_array_equal(observed[0][0][0], example["corrected_counts_e"])
    np.testing.assert_array_equal(record["prediction_s"], control["prediction_s"])
    assert features(*observed[0]).shape == (4, 2)


def test_zero_signal_and_boundaries():
    with pytest.raises(ValueError):
        features(np.zeros((1, 2, 100)), np.array([0.05]))
    assert not features(np.ones((1, 2, 1100)), np.array([0.0])).any()
    e = compare_energy(
        dict(mean_square_drive_v2=4.0, carrier_j=1e-14, read_j_per_two_site_block=1e-7)
    )
    assert e["hypothetical_capacitive_j"]["1e-12"] == 4e-12
    assert e["digital_measured_j"] is None
