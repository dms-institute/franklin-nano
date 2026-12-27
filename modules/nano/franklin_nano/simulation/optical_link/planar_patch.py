"""Optical quadrature for a uniform planar disk. No spherical particle surrogate."""

import numpy as np
from scipy.ndimage import map_coordinates


def disk(radius_m, order):
    """Gauss nodes uniform in squared radius, midpoint angular quadrature."""
    if (
        not np.isfinite(radius_m)
        or radius_m <= 0
        or type(order) is not int
        or not 4 <= order <= 128
    ):
        raise ValueError("Invalid disk quadrature")
    u, w = np.polynomial.legendre.leggauss(order)
    theta = (np.arange(4 * order) + 0.5) * np.pi / (2 * order)
    r = radius_m * np.sqrt((u[:, None] + 1) / 2)
    return (
        (r * np.cos(theta)).ravel(),
        (r * np.sin(theta)).ravel(),
        np.repeat(w / (8 * order), 4 * order),
    )


def patch_optics(
    scope, tile, radius_m, *, drift_m=0.0, order=32, step_m=20e-9, gaussian_read=False
):
    """Return incident Gaussian beam averages and point-emitter collection probabilities."""
    if (
        not np.isfinite([drift_m, step_m]).all()
        or not 20e-9 <= step_m <= 100e-9
        or 2 * radius_m > tile.spacing_m
        or tile.bin_width_m > tile.spacing_m
    ):
        raise ValueError("Invalid support or sampling")
    x, y, w = disk(radius_m, order)
    offsets = x + np.array([[0.0], [tile.spacing_m]])
    gaussian = np.exp(-(offsets**2 + y**2) / (2 * tile.command_sigma_m**2))
    beam = gaussian @ w
    half = tile.bin_width_m / 2
    extent = tile.spacing_m + half + radius_m + abs(drift_m)
    n = int(np.ceil(extent / step_m)) + 1
    if n > 600:
        raise ValueError("Field exceeds integral image limit")
    axis = (np.arange(-n, n) + 0.5) * step_m
    profile = scope.psf(scope.focus_offset_m)[0]
    distance = np.hypot(axis[:, None], axis)
    if distance[-1, -1] > scope.radius_m[-1]:
        raise ValueError("PSF has insufficient support")
    mass = np.interp(distance, scope.radius_m, profile) * step_m**2
    grid = np.pad(mass.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def area(a, b):
        xx, yy = np.broadcast_arrays(offsets + drift_m + a, y + b)
        return map_coordinates(grid, np.stack((yy, xx)) / step_m + n, order=1)

    pixels = area(half, half) - area(-half, half) - area(half, -half) + area(-half, -half)
    capture = pixels @ (w * gaussian[0] / beam[0] if gaussian_read else w)
    if np.min(capture) < -1e-9 or capture.sum() > 1.001:
        raise ArithmeticError("Inconsistent collection fractions")
    return beam, np.maximum(0.0, capture)
