"""Optical heating and photobleaching lifetime screens for nanobot fixtures.

These analytical estimates assume a homogeneous liquid medium without active
perfusion, convective flow, or heat-sinking substrates. They are screening
estimates, not thermal or lifetime certifications of a physical device.
"""

import math

from .optical import Finding

WATER_CONDUCTIVITY_W_M_K = 0.60
WATER_VOLUMETRIC_HEAT_CAPACITY_J_M3_K = 4.18e6


def steady_state_temp_rise_k(
    *,
    power_w: float,
    radius_m: float,
    conductivity_w_m_k: float = WATER_CONDUCTIVITY_W_M_K,
) -> float:
    """Spherical diffusion steady-state rise: dT = P / (4 * pi * k * r)."""
    if (
        not math.isfinite(power_w)
        or not math.isfinite(radius_m)
        or not math.isfinite(conductivity_w_m_k)
        or power_w < 0
        or radius_m <= 0
        or conductivity_w_m_k <= 0
    ):
        raise ValueError("Require nonnegative power and positive radius/conductivity")
    return power_w / (4.0 * math.pi * conductivity_w_m_k * radius_m)


def pulsed_temp_rise_k(
    *,
    energy_j: float,
    radius_m: float,
    volumetric_heat_capacity_j_m3_k: float = WATER_VOLUMETRIC_HEAT_CAPACITY_J_M3_K,
) -> float:
    """Adiabatic spherical pulse bound: dT = Q / ((4/3) * pi * r^3 * rho * c_p)."""
    if (
        not math.isfinite(energy_j)
        or not math.isfinite(radius_m)
        or not math.isfinite(volumetric_heat_capacity_j_m3_k)
        or energy_j < 0
        or radius_m <= 0
        or volumetric_heat_capacity_j_m3_k <= 0
    ):
        raise ValueError("Require nonnegative energy and positive radius/heat capacity")
    volume = (4.0 / 3.0) * math.pi * radius_m**3
    return energy_j / (volume * volumetric_heat_capacity_j_m3_k)


def thermal_diffusion_time_s(
    *,
    radius_m: float,
    conductivity_w_m_k: float = WATER_CONDUCTIVITY_W_M_K,
    volumetric_heat_capacity_j_m3_k: float = WATER_VOLUMETRIC_HEAT_CAPACITY_J_M3_K,
) -> float:
    """Characteristic 3D spherical thermal relaxation time: r^2 / (6 * alpha)."""
    if (
        not math.isfinite(radius_m)
        or not math.isfinite(conductivity_w_m_k)
        or not math.isfinite(volumetric_heat_capacity_j_m3_k)
        or radius_m <= 0
        or conductivity_w_m_k <= 0
        or volumetric_heat_capacity_j_m3_k <= 0
    ):
        raise ValueError("Require positive radius, conductivity, and heat capacity")
    alpha = conductivity_w_m_k / volumetric_heat_capacity_j_m3_k
    return radius_m**2 / (6.0 * alpha)


def check_thermal_budget(
    *,
    power_w: float,
    radius_m: float,
    pulse_energy_j: float = 0.0,
    pulse_duration_s: float = 0.0,
    max_steady_k: float = 1.0,
    max_pulse_k: float = 0.1,
    conductivity_w_m_k: float = WATER_CONDUCTIVITY_W_M_K,
    volumetric_heat_capacity_j_m3_k: float = WATER_VOLUMETRIC_HEAT_CAPACITY_J_M3_K,
    label: str = "thermal_budget",
) -> Finding:
    """Screen steady-state and pulsed temperature rise, accounting for diffusion time.

    When pulse_duration_s is provided and exceeds the thermal diffusion time
    r^2 / (6 * alpha), the pulse rise is bounded by steady-state spherical
    diffusion at the pulse power P = pulse_energy_j / pulse_duration_s rather
    than assuming zero heat leaves the volume over the entire pulse.
    """
    if not all(math.isfinite(v) and v > 0 for v in (max_steady_k, max_pulse_k)):
        raise ValueError("Temperature limits must be positive")
    if not math.isfinite(pulse_duration_s) or pulse_duration_s < 0:
        raise ValueError("pulse_duration_s must be finite and nonnegative")
    dt_steady = steady_state_temp_rise_k(
        power_w=power_w,
        radius_m=radius_m,
        conductivity_w_m_k=conductivity_w_m_k,
    )
    tau_diff = thermal_diffusion_time_s(
        radius_m=radius_m,
        conductivity_w_m_k=conductivity_w_m_k,
        volumetric_heat_capacity_j_m3_k=volumetric_heat_capacity_j_m3_k,
    )
    dt_adiabatic = pulsed_temp_rise_k(
        energy_j=pulse_energy_j,
        radius_m=radius_m,
        volumetric_heat_capacity_j_m3_k=volumetric_heat_capacity_j_m3_k,
    )
    if pulse_duration_s > tau_diff and pulse_energy_j > 0:
        pulse_power = pulse_energy_j / pulse_duration_s
        dt_pulse = min(
            dt_adiabatic,
            steady_state_temp_rise_k(
                power_w=pulse_power,
                radius_m=radius_m,
                conductivity_w_m_k=conductivity_w_m_k,
            ),
        )
        regime = "quasi-steady"
    else:
        dt_pulse = dt_adiabatic
        regime = "adiabatic"
    passed = bool(dt_steady <= max_steady_k and dt_pulse <= max_pulse_k)
    worst_ratio = float(max(dt_steady / max_steady_k, dt_pulse / max_pulse_k))
    return Finding(
        check=label,
        passed=passed,
        detail=(
            f"Estimated steady dT={dt_steady:.3e} K (limit {max_steady_k:g} K), "
            f"pulsed ({regime}, tau_diff={tau_diff:.2e} s) dT={dt_pulse:.3e} K "
            f"(limit {max_pulse_k:g} K) over r={radius_m * 1e6:.2f} um in homogeneous medium."
        ),
        measured=worst_ratio,
        required=1.0,
    )


def bleaching_survival_time_s(
    *,
    bleach_yield: float,
    absorption_rate_s: float,
    min_survival: float = 0.75,
) -> float:
    """Continuous illumination time until survival falls to min_survival."""
    if (
        not math.isfinite(bleach_yield)
        or not math.isfinite(absorption_rate_s)
        or not math.isfinite(min_survival)
        or not 0 <= bleach_yield <= 1
        or absorption_rate_s < 0
        or not 0 < min_survival < 1
    ):
        raise ValueError("Require nonnegative rate, yield in [0, 1] and min_survival in (0, 1)")
    decay = bleach_yield * absorption_rate_s
    if decay == 0:
        return math.inf
    return -math.log(min_survival) / decay


def check_operating_lifetime(
    *,
    bleach_yield: float,
    absorption_rate_s: float,
    required_duration_s: float,
    min_survival: float = 0.75,
) -> Finding:
    """Verify continuous reporter survival covers the planned test duration."""
    if not math.isfinite(required_duration_s) or required_duration_s <= 0:
        raise ValueError("required_duration_s must be finite and positive")
    life_s = bleaching_survival_time_s(
        bleach_yield=bleach_yield,
        absorption_rate_s=absorption_rate_s,
        min_survival=min_survival,
    )
    return Finding(
        check="photobleaching_lifetime",
        passed=bool(life_s >= required_duration_s),
        detail=(
            f"Estimated time to {min_survival:.0%} reporter survival is {life_s:.2f} s "
            f"(required >= {required_duration_s:.2f} s). Excludes oxygen/repair chemistry."
        ),
        measured=float(life_s),
        required=float(required_duration_s),
    )
