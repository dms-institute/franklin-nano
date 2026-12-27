"""Two-state light-gated membrane channel actuator for a ~5 nm lipid bilayer.

Provides a compact biophysical reference (single-channel conductance, reversal
potential, closing time constant, and optical activation cross section) for
comparing truly membrane-embedded molecular actuation against the 200 nm
extracellular optocapacitive tile. All parameters are declared engineering
references (not measured claims for a specific synthetic molecule).
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, h


@dataclass(frozen=True)
class LightGatedChannel:
    """Minimal two-state Ohmic channel model (units: SI)."""

    single_conductance_s: float = 100e-15  # 100 fS per open channel
    reversal_v: float = 0.0  # 0 mV nonselective cation reversal
    closing_tau_s: float = 1.0e-3  # 1.0 ms fast closing constant
    activation_cross_section_m2: float = 1.0e-20  # retinal-order cross section
    open_quantum_yield: float = 0.5  # probability of opening per absorbed photon
    wavelength_m: float = 660e-9  # red-shifted command band
    footprint_m2: float = 20e-18  # ~4 nm x 5 nm transmembrane footprint

    def __post_init__(self):
        positives = (
            self.single_conductance_s,
            self.closing_tau_s,
            self.activation_cross_section_m2,
            self.wavelength_m,
            self.footprint_m2,
        )
        if (
            not np.isfinite((*positives, self.reversal_v, self.open_quantum_yield)).all()
            or min(positives) <= 0
            or not 0 < self.open_quantum_yield <= 1
        ):
            raise ValueError("Invalid light-gated channel parameters")

    def opening_rate_s_inv(self, irradiance_w_m2):
        """Convert incident optical irradiance (W/m^2) to opening rate (s^-1)."""
        irr = np.asarray(irradiance_w_m2, float)
        if not np.isfinite(irr).all() or (irr < 0).any():
            raise ValueError("Irradiance must be finite and nonnegative")
        photon_energy_j = h * c / self.wavelength_m
        return irr / photon_energy_j * self.activation_cross_section_m2 * self.open_quantum_yield

    def open_fraction(self, irradiance_w_m2, dt_s):
        """Exact piecewise-constant exponential integration of dO/dt = k_on(1-O) - O/tau."""
        if not np.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be finite and positive")
        k_on = self.opening_rate_s_inv(irradiance_w_m2)
        if k_on.ndim != 2 or k_on.size == 0:
            raise ValueError("Expected nonempty (sites, time) irradiance array")
        k_off = 1.0 / self.closing_tau_s
        rate = k_on + k_off
        eq = k_on / rate
        step = -np.expm1(-rate * dt_s)
        out = np.empty_like(k_on)
        o = np.zeros(k_on.shape[0])
        for i in range(k_on.shape[1]):
            o = o + (eq[:, i] - o) * step[:, i]
            out[:, i] = o
        return out

    def max_conductance_density_s_m2(self, count, membrane_area_m2):
        """Total maximal channel conductance divided by cell membrane area (S/m^2)."""
        if (
            not np.isfinite([count, membrane_area_m2]).all()
            or count < 0
            or membrane_area_m2 <= 0
        ):
            raise ValueError("Invalid channel count or membrane area")
        return count * self.single_conductance_s / membrane_area_m2

    def current_uA_cm2(self, open_prob, voltage_v, count, membrane_area_m2):
        """Inward membrane current density in uA/cm^2 (Bio HH sign convention)."""
        g_max = self.max_conductance_density_s_m2(count, membrane_area_m2)
        # 1 A/m^2 == 100 uA/cm^2; positive depolarizes in franklin_bio.neuron.
        return g_max * open_prob * (self.reversal_v - voltage_v) * 100.0
