"""Two-site optical bench with finite collection, split photons and a shared actuator.

The group is an engineering hypothesis. The simulator makes no claim about
molecular loading, implantation, heat, tissue compatibility or clinical use.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.constants import c, h
from scipy.ndimage import map_coordinates
from scipy.signal import lfilter

from .carbon_dot import FRACTION, VOLTAGE_MV
from .device import OpticalDevice
from .microscope import Microscope


@dataclass(frozen=True)
class Tile:
    """All units use the same aperture, sensor population, and optical tap."""

    side: int = 8
    pitch_m: float = 240e-9
    spacing_m: float = 5e-6
    bin_width_m: float = 3.6e-6
    command_sigma_m: float = 2.5e-6
    actuator_fraction: float = 0.25
    reporters_per_unit: int = 1000
    memory_fraction: float = 0.2
    response_s: float = 20e-6
    exposure_s: float = 10e-6
    reporter: str = "target"
    # A receiver specification, independent of the older microscope camera.
    quantum_efficiency: float = 0.90
    well_e: int = 5000
    read_noise_e: float = 1.2
    background_e: float = 20.0
    leakage_e: float = 80.0
    reference_gain: float = 4.0

    def __post_init__(self):
        for count in (self.side, self.reporters_per_unit, self.well_e):
            if type(count) is not int or count <= 0:
                raise ValueError("Positive integer dimensions and counts required")
        positive = (
            self.pitch_m,
            self.spacing_m,
            self.bin_width_m,
            self.command_sigma_m,
            self.exposure_s,
            self.reference_gain,
            self.quantum_efficiency,
        )
        nonnegative = (
            self.actuator_fraction,
            self.memory_fraction,
            self.response_s,
            self.read_noise_e,
            self.background_e,
            self.leakage_e,
        )
        if (
            not np.isfinite(positive + nonnegative).all()
            or min(positive) <= 0
            or min(nonnegative) < 0
            or self.quantum_efficiency > 1
            or self.memory_fraction >= 1
            or self.actuator_fraction > 1
            or self.bin_width_m > self.spacing_m
        ):
            raise ValueError("Invalid optics or overlapping receiver bins")
        if self.reporter not in ("target", "fixture", "dot_shape", "vf_proxy", "vf_ome_cl_proxy"):
            raise ValueError("Unknown voltage reporter")

    @property
    def units(self):
        return self.side**2

    def positions(self):
        line = (np.arange(self.side) - (self.side - 1) / 2) * self.pitch_m
        return np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)

    def beam(self):
        """Mean command intensity in each tile, relative to on-axis peak."""
        x, y = self.positions().T
        radii2 = (x[None, :] + np.array([[0.0], [self.spacing_m]])) ** 2 + y**2
        return np.exp(-radii2 / (2 * self.command_sigma_m**2)).mean(axis=1)


@lru_cache(maxsize=8)
def _integral_image(scope, diameter_m, step_m):
    # The microscope's vectorial PSF is a power density, not a peak-normalized image.
    profile = scope.particle_profile(scope.focus_offset_m, diameter_m)
    side = int(np.ceil(10e-6 / step_m))
    axis = (np.arange(-side, side) + 0.5) * step_m
    mass = np.interp(np.hypot(axis, axis[:, None]), scope.radius_m, profile, right=0) * step_m**2
    return np.pad(mass.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def collection_bins(scope: Microscope, diameter_m, tile: Tile, *, step_m=40e-9, drift_m=0.0):
    """Average fraction of the image of one unit entering each disjoint bin."""
    if (
        not np.isfinite([diameter_m, step_m, drift_m]).all()
        or diameter_m <= 0
        or not 10e-9 <= step_m <= 100e-9
        or tile.pitch_m < diameter_m
        or (tile.side - 1) * tile.pitch_m + diameter_m > tile.spacing_m
    ):
        raise ValueError("Invalid grid or overlapping units")
    grid = _integral_image(scope, diameter_m, step_m)
    x, y = tile.positions().T
    offsets = x + drift_m + np.array([[0.0], [tile.spacing_m]])
    half = tile.bin_width_m / 2

    def area(dx, dy):
        xx, yy = np.broadcast_arrays(offsets + dx, y + dy)
        coords = np.stack((yy, xx)) / step_m + (len(grid) - 1) / 2
        return map_coordinates(grid, coords, order=1, mode="nearest")

    capture = (area(half, half) - area(-half, half) - area(half, -half) + area(-half, -half)).mean(
        1
    )
    if np.any(capture < -1e-10) or capture.sum() > 1.001:
        raise ArithmeticError("Invalid integrated point-spread fractions")
    return np.maximum(capture, 0.0)


def brightness(
    device: OpticalDevice,
    scope: Microscope,
    diameter_m,
    tile: Tile,
    *,
    transmission=1.0,
    drift_m=0.0,
    read_scale=1.0,
):
    """Resting per-exposure budget. Path factor applies separately on both legs.

    Uses steady-state two-level occupation, valid for exposures much longer
    than the excited-state lifetime. The VF proxy follows the workspace's
    separate visible-light reference and is explicitly a different reporter.
    """
    if not 0 <= transmission <= 1:
        raise ValueError("One-way transmission must be a fraction")
    area = np.pi * (diameter_m / 2) ** 2
    wave = device.read_wavelength_m
    intensity = device.read_irradiance_w_m2
    cross = device.reporter_cross_section_m2
    lifetime = device.reporter_lifetime_s
    yield0 = float(
        np.interp(-0.065, device.calibration_voltage_v, device.calibration_quantum_yield)
    )
    if tile.reporter in ("vf_proxy", "vf_ome_cl_proxy"):
        from scipy.constants import Avogadro

        wave, intensity = 522e-9, 70_000.0
        cross = np.log(10) * 0.1 * 98_000 / Avogadro
        lifetime, yield0 = (1.77 - 65 * 0.0035) * 1e-9, 0.057
        if tile.reporter == "vf_ome_cl_proxy":
            # Woodford et al., Table 1, doi:10.1021/ja510602z. Solution yield
            # as a proxy only. Absorption and lifetime borrowed from VF2.1.Cl.
            yield0 = 0.13
    if yield0 <= 0 or tile.exposure_s < 100 * lifetime or cross * tile.reporters_per_unit > area:
        raise ValueError("Check reference yield, exposure and geometric photon budget")
    if not 0 < read_scale <= 1:
        raise ValueError("Read attenuation must be in (0, 1]")
    intensity *= read_scale
    pump = device.excitation_rate(intensity * transmission, cross, wave)
    turnover = pump / (1 + pump * lifetime)
    photons = turnover * tile.exposure_s * yield0 * tile.units * tile.reporters_per_unit
    capture = collection_bins(scope, diameter_m, tile, drift_m=drift_m)
    efficiency = (
        scope.collection * scope.optical_transmission * tile.quantum_efficiency * transmission
    )
    direct = photons * (1 - tile.memory_fraction) * efficiency * capture
    beam = tile.beam()
    current0 = device.current_density(0.0, diameter_m=diameter_m, on_ms=0.0, off_ms=4.0)
    peak = current0 * tile.actuator_fraction * tile.units * beam
    return {
        "size_m": (tile.side - 1) * tile.pitch_m + diameter_m,
        "units": tile.units,
        "unit_diameter_m": diameter_m,
        "unit_projected_area_m2": area,
        "surface_area_per_reporter_m2": 4
        * area
        * (1 - tile.actuator_fraction)
        / tile.reporters_per_unit,
        "optical_fill_fraction": tile.units * area / (tile.side * tile.pitch_m) ** 2,
        "read_power_intercepted_w": intensity * transmission * area * tile.units,
        "read_wavelength_m": wave,
        "incident_energy_per_photon_j": h * c / wave,
        "absorptions_per_reporter_s": turnover,
        "rest_yield": yield0,
        "emitted_per_bin": photons,
        "direct_per_bin": photons * (1 - tile.memory_fraction),
        "memory_input_per_bin": photons * tile.memory_fraction,
        "collection_fraction": scope.collection,
        "detection_fraction": efficiency,
        "image_fractions": capture.tolist(),
        "direct_e": direct.tolist(),
        "peak_current_a_m2": (peak * 0.01).tolist(),
        "coupled_charge_per_edge_c": (
            peak
            * 0.01
            * device.membrane_area_m2
            * device.actuator_resistance_ohm
            * device.actuator_capacitance_f
        ).tolist(),
        "command_intercepted_w": (
            device.pulse_irradiance_w_m2 * area * tile.actuator_fraction * tile.units * beam
        ).tolist(),
        "command_neighbor_ratio": beam[1] / beam[0],
        "tau_s": device.actuator_resistance_ohm * device.actuator_capacitance_f,
    }


def contrast(voltage_v, device, tile):
    """Relative brightness change, normalized at −65 mV. Never extrapolate a fit."""
    v = np.asarray(voltage_v, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite voltage")
    if tile.reporter == "dot_shape":
        knots, q = np.asarray(VOLTAGE_MV) * 0.001, 1 + FRACTION
    else:
        knots = np.asarray(device.calibration_voltage_v)
        q = np.asarray(device.calibration_quantum_yield)
    if v.min() < knots[0] or v.max() > knots[-1]:
        raise ValueError("Voltage outside reporter calibration")
    if tile.reporter == "target":
        # Declared +40% per 100 mV engineering target, no material attributed.
        change = 4 * (v + 0.065)
    elif tile.reporter == "vf_ome_cl_proxy":
        # Measured 49% per 100 mV, assumed linear around the model rest.
        change = 4.9 * (v + 0.065)
    elif tile.reporter == "vf_proxy":
        change = 3.5 * (v + 0.065) / (1.77 - 0.0035 * 65)
    else:
        change = np.interp(v, knots, q) / np.interp(-0.065, knots, q) - 1
    if tile.response_s:
        alpha = -np.expm1(-tile.exposure_s / tile.response_s)
        change = lfilter([alpha], [1.0, alpha - 1], change, axis=-1)
    return change
