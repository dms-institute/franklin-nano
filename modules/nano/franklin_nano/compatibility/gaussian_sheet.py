"""Linear thermal response of an inert Gaussian sheet in an infinite liquid."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import fftconvolve

from . import thermal


def response(
    time_s,
    offset_m,
    sigma_m,
    *,
    segments=4096,
    k=thermal.WATER_CONDUCTIVITY_W_M_K,
    capacity=thermal.WATER_VOLUMETRIC_HEAT_CAPACITY_J_M3_K,
):
    """K/W at an in-plane probe for a unit step in total deposited power.

    Integrate the diffusing 2D Gaussian times the axial 1D heat kernel.
    u = atan(sqrt(2 alpha t)/sigma) removes the integrable singularity at zero.
    """
    time = np.asarray(time_s, float)
    if (
        not np.isfinite([offset_m, sigma_m, k, capacity]).all()
        or offset_m < 0
        or min(sigma_m, k, capacity) <= 0
        or np.isnan(time).any()
        or (time < 0).any()
        or type(segments) is not int
        or not 64 <= segments <= 65536
    ):
        raise ValueError("Invalid sheet or elapsed time")
    u = np.linspace(0, np.pi / 2, segments + 1)
    f = np.exp(-0.5 * (offset_m * np.cos(u) / sigma_m) ** 2)
    integral = cumulative_trapezoid(f, u, initial=0.0)
    angle = np.arctan(np.sqrt(2 * (k / capacity) * time) / sigma_m)
    return np.interp(angle, u, integral) / (2 * np.pi * np.sqrt(2 * np.pi) * k * sigma_m)


def trace(power_w, dt_s, distances_m, sigma_m, *, segments=4096):
    """Source by time to probe by time, sampled at each bin end. Zero initial rise."""
    power = np.asarray(power_w, float)
    dist = np.asarray(distances_m, float)
    if (
        power.ndim != 2
        or not power.size
        or dist.ndim != 2
        or not dist.size
        or dist.shape[1] != len(power)
        or not np.isfinite(power).all()
        or (power < 0).any()
        or not np.isfinite(dt_s)
        or dt_s <= 0
    ):
        raise ValueError("Invalid powers, distances or bin duration")
    n = power.shape[1]
    times = np.arange(n + 1) * dt_s
    result = np.zeros((len(dist), n))
    for j, row in enumerate(dist):
        for p, d in zip(power, row, strict=True):
            kernel = np.diff(response(times, d, sigma_m, segments=segments))
            if np.min(kernel) < -1e-10:
                raise ArithmeticError("Nonmonotone step response")
            result[j] += fftconvolve(p, kernel)[:n]
    return result
