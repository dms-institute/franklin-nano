"""Reduced, input-driven optical and electrical model of a two-site bench."""

from dataclasses import dataclass
from math import exp, pi

import numpy as np
from scipy.constants import c, h

from .photophysics import fluorescence_pulses


def require_integer(label, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


@dataclass(frozen=True)
class OpticalDevice:
    """Light-driven actuator and voltage reporter. SI inputs, no defaults."""

    pulse_irradiance_w_m2: float
    photocurrent_responsivity_a_w: float
    actuator_resistance_ohm: float
    actuator_capacitance_f: float
    membrane_coupling_fraction: float
    membrane_area_m2: float
    read_irradiance_w_m2: float
    read_wavelength_m: float
    reporter_cross_section_m2: float
    reporter_lifetime_s: float
    reporters_per_site: int
    calibration_voltage_v: list
    calibration_quantum_yield: list

    def __post_init__(self):
        positive = (self.actuator_resistance_ohm, self.actuator_capacitance_f,
                    self.membrane_area_m2, self.read_wavelength_m,
                    self.reporter_cross_section_m2, self.reporter_lifetime_s)
        nonnegative = (self.pulse_irradiance_w_m2, self.read_irradiance_w_m2)
        if not np.all(np.isfinite((*positive, *nonnegative, self.photocurrent_responsivity_a_w))):
            raise ValueError("Device quantities must be finite")
        if min(positive) <= 0 or min(nonnegative) < 0:
            raise ValueError("Require positive component properties and nonnegative irradiance")
        if not 0 <= self.membrane_coupling_fraction <= 1:
            raise ValueError("Membrane coupling must be a fraction in [0, 1]")
        require_integer("reporters_per_site", self.reporters_per_site, 1)
        voltage = np.asarray(self.calibration_voltage_v, dtype=float)
        yields = np.asarray(self.calibration_quantum_yield, dtype=float)
        if (voltage.ndim != 1 or len(voltage) < 2 or voltage.shape != yields.shape or
                not np.isfinite(voltage).all() or not np.all(np.diff(voltage) > 0) or
                not np.all((0 <= yields) & (yields <= 1))):
            raise ValueError("Supply ordered voltage samples and quantum yields in [0, 1]")
    def current_density(self, time_ms, *, diameter_m, on_ms, off_ms):
        """Photogenerated current followed by ideal AC coupling, in µA/cm²."""
        if time_ms < on_ms:
            return 0.0
        decay_ms = self.actuator_resistance_ohm * self.actuator_capacitance_f * 1e3
        illuminated_area = pi * (diameter_m / 2) ** 2
        photocurrent = (self.pulse_irradiance_w_m2 * illuminated_area *
                        self.photocurrent_responsivity_a_w)
        on = exp(-(time_ms - on_ms) / decay_ms)
        off = exp(-(time_ms - off_ms) / decay_ms) if time_ms >= off_ms else 0.0
        return 100 * photocurrent * self.membrane_coupling_fraction / self.membrane_area_m2 * (on - off)

    def emit(self, voltage_v, *, dt_s, pump_s, bleach_yield=0):
        """Return expected photons and decay opportunities per time step."""
        decay = 1 / self.reporter_lifetime_s
        # Unit radiative branching here counts all excited-state decays.
        # The supplied voltage-dependent quantum yield selects the emitting fraction.
        populations = fluorescence_pulses(
            np.broadcast_to(pump_s, voltage_v.shape[1:]), dt_s,
            radiative_s=(1 - bleach_yield) * decay, nonradiative_s=0,
            bleach_s=bleach_yield * decay,
        )
        calibration = np.asarray(self.calibration_voltage_v, dtype=float)
        if np.any((voltage_v < calibration[0]) | (voltage_v > calibration[-1])):
            raise ValueError("The computed voltage leaves the supplied reporter calibration range")
        opportunities = self.reporters_per_site * populations["emitted_per_site"]
        emitted = np.interp(voltage_v, calibration, self.calibration_quantum_yield) * opportunities
        return emitted, opportunities, float(populations["bleached_fraction"][-1])

    @staticmethod
    def excitation_rate(irradiance_w_m2, cross_section_m2, wavelength_m):
        return irradiance_w_m2 * cross_section_m2 * wavelength_m / (h * c)


@dataclass(frozen=True)
class DeviceBench(OpticalDevice):
    """The device read out by bare circular apertures."""

    detector_centers_m: list
    detector_radii_m: list
    optical_absorption_m_inv: float
    detector_quantum_efficiency: float
    background_electrons_s: list
    command_leak_electrons_s: list
    seed: int

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.detector_quantum_efficiency <= 1:
            raise ValueError("Quantum efficiency must be a fraction in [0, 1]")
        require_integer("seed", self.seed, 0)
        centers = np.asarray(self.detector_centers_m, dtype=float)
        radii = np.asarray(self.detector_radii_m, dtype=float)
        if (centers.ndim != 2 or centers.shape[1] != 3 or not len(centers) or
                not np.isfinite(centers).all() or not np.all(centers[:, 2] > 0) or
                radii.shape != (len(centers),) or not np.all(np.isfinite(radii) & (radii > 0))):
            raise ValueError("Supply finite detector centers above the source plane and positive radii")
        if not np.isfinite(self.optical_absorption_m_inv) or self.optical_absorption_m_inv < 0:
            raise ValueError("Optical absorption must be finite and nonnegative")
        delta = centers[:, None, :] - centers[None, :, :]
        same_plane = delta[:, :, 2] == 0
        overlap = np.linalg.norm(delta[:, :, :2], axis=-1) < radii[:, None] + radii[None, :]
        if np.any(np.triu(same_plane & overlap, k=1)):
            raise ValueError("Detector apertures must not overlap on the same plane")
        for rates in (self.background_electrons_s, self.command_leak_electrons_s):
            rates = np.asarray(rates, dtype=float)
            if rates.shape != (len(centers),) or not np.all(np.isfinite(rates) & (rates >= 0)):
                raise ValueError("Supply a finite, nonnegative background and leakage rate for each detector")

    def optical_collection(self, source_centers_m):
        """Integrate isotropic emission over small, coplanar circular apertures."""
        centers = np.asarray(self.detector_centers_m, dtype=float)
        radii = np.asarray(self.detector_radii_m, dtype=float)
        if not np.all(centers[:, 2] == centers[0, 2]):
            raise ValueError("The bench receiver requires one detector plane")
        if np.any(radii > centers[:, 2] / 2):
            raise ValueError("Detector radii must be at most half the plane separation for this quadrature")
        # Integrate the projected solid angle using equal-area samples of each disk.
        theta = np.arange(32) * 2 * pi / 32
        radial = np.sqrt((np.arange(12) + 0.5) / 12)
        directions = np.stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)), axis=-1)
        disk = (radial[:, None, None] * directions[None, :, :]).reshape(-1, 3)
        points = centers[:, None, :] + radii[:, None, None] * disk[None, :, :]
        rays = points[:, :, None, :] - np.asarray(source_centers_m)[None, None, :, :]
        distances = np.linalg.norm(rays, axis=-1)
        density = rays[..., 2] / (4 * pi * distances**3)
        transmitted = np.exp(-self.optical_absorption_m_inv * distances)
        return pi * radii[:, None] ** 2 * np.mean(density * transmitted, axis=1)

    def receive(self, voltage_v, *, dt_s, command_on, source_centers_m):
        """Generate photons, collect and count them, and try a linear inverse."""
        pump = self.excitation_rate(self.read_irradiance_w_m2, self.reporter_cross_section_m2,
                                    self.read_wavelength_m)
        emitted, opportunities, _ = self.emit(voltage_v, dt_s=dt_s, pump_s=pump)
        calibration = np.asarray(self.calibration_voltage_v, dtype=float)
        yields = np.asarray(self.calibration_quantum_yield, dtype=float)
        transfer = self.detector_quantum_efficiency * self.optical_collection(source_centers_m)
        background = dt_s * (np.asarray(self.background_electrons_s)[:, None] +
                             np.asarray(self.command_leak_electrons_s)[:, None] * command_on)
        expected = np.maximum(transfer @ emitted + background, 0)
        detected = np.random.default_rng(self.seed).poisson(expected)
        decoded = np.full_like(voltage_v, np.nan)
        monotone = np.all(np.diff(yields) > 0) or np.all(np.diff(yields) < 0)
        if monotone and np.linalg.matrix_rank(transfer) == 2:
            estimates = np.linalg.pinv(transfer) @ (detected - background)
            by_yield = np.argsort(yields)
            available = opportunities > 0
            decoded[:, available] = np.interp(
                estimates[:, available] / opportunities[available],
                yields[by_yield], calibration[by_yield], left=np.nan, right=np.nan,
            )
        return emitted, expected, detected, decoded
