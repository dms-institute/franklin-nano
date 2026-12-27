"""Voltage-dependent optical response for the carbon-dot fixture."""

import numpy as np
from scipy.signal import lfilter

from .photophysics import calibrated_transduction

# Approximate digitization of Wang et al. Figure 6B, OSTI 1776511.
VOLTAGE_MV = [-145, -94, -44, 6, 56, 106, 156]
FRACTION = np.array([14.8, 8.7, 2.6, 0, -1.8, 0.6, 2.2]) / 100


def expected_electrons(voltage_mv, *, step_us, response_us, contrast_multiplier,
                       resting_electrons):
    """Apply voltage calibration and reporter lag to assumed receiver brightness."""
    calibrated = calibrated_transduction(
        voltage_mv, calibration_input=VOLTAGE_MV,
        calibration_fraction=FRACTION, baseline_photons=1,
    )
    relative_light = calibrated["photons"]
    resting_light = 1 + np.interp(-65, VOLTAGE_MV, FRACTION)
    delta = (relative_light - resting_light) / resting_light
    if response_us:
        alpha = -np.expm1(-step_us / response_us)
        delta = lfilter([alpha], [1, alpha - 1], delta, axis=-1)
    return resting_electrons * (1 + contrast_multiplier * delta)
