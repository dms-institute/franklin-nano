"""Integrate a radial microscope response over discrete emitting disks."""

import numpy as np
from scipy.ndimage import map_coordinates

from .planar_patch import disk


def capture(scope, tile, xy, radius, drift, order=6, step=25e-9):
    x, y, w = disk(radius, order)
    x = (xy[:, 0, None] + x).ravel()
    y = (xy[:, 1, None] + y).ravel()
    weights = np.tile(w, len(xy)) * np.exp(-(x * x + y * y) / (2 * tile.command_sigma_m**2))
    weights /= weights.sum()
    half = tile.bin_width_m / 2
    if not 20e-9 <= step <= 100e-9 or not np.isfinite(drift) or 2 * half > tile.spacing_m:
        raise ValueError("Invalid collection grid")
    centers = x + drift + np.array([[0.0], [tile.spacing_m]])
    n = int(np.ceil((max(abs(centers).max(), abs(y).max()) + half) / step)) + 1
    if n > 600:
        raise ValueError("Detector grid too large")
    axis = (np.arange(-n, n) + 0.5) * step
    distance = np.hypot(axis[:, None], axis)
    if distance.max() > scope.radius_m[-1]:
        raise ValueError("Insufficient microscope support")
    mass = np.interp(distance, scope.radius_m, scope.psf(scope.focus_offset_m)[0]) * step**2
    grid = np.pad(mass.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def corner(dx, dy):
        yy, xx = np.broadcast_arrays(y + dy, centers + dx)
        return map_coordinates(grid, np.stack([yy, xx]) / step + n, order=1)

    pixels = corner(half, half) - corner(half, -half) - corner(-half, half) + corner(-half, -half)
    result = pixels @ weights
    if not np.isfinite(result).all() or result.min() < -1e-9 or result.sum() > 1.001:
        raise ArithmeticError("Nonphysical optical collection")
    return np.maximum(result, 0)
