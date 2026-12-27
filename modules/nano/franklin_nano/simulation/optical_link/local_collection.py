"""Per-copy microscope collection and reporter bleaching."""

import numpy as np
from scipy.ndimage import map_coordinates

from .planar_patch import disk


def collection(scope, tile, xy, radius, shift, step=25e-9, order=6):
    """Detector, site, copy. Positive shift moves the detector toward B."""
    x, y, w = disk(radius, order)
    x = xy[:, 0, None] + x
    y = xy[:, 1, None] + y
    half = tile.bin_width_m / 2
    if not 20e-9 <= step <= 100e-9 or not np.isfinite(shift) or 2 * half > tile.spacing_m:
        raise ValueError("Invalid detector grid")
    n = 1 + int(np.ceil((tile.spacing_m + abs(shift) + np.max(np.abs(xy)) + radius + half) / step))
    if n > 600:
        raise ValueError("Grid too large")
    axis = (np.arange(-n, n) + 0.5) * step
    radial = np.hypot(axis[:, None], axis)
    if radial.max() > scope.radius_m[-1]:
        raise ValueError("Insufficient microscope support")
    mass = np.interp(radial, scope.radius_m, scope.psf(scope.focus_offset_m)[0]) * step**2
    integral = np.pad(mass.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    out = np.empty((2, 2, len(xy)))
    for detector, site in np.ndindex(2, 2):
        offset = (site - detector) * tile.spacing_m - shift

        def corner(a, b, offset=offset):
            return map_coordinates(integral, np.stack([y + b, x + a + offset]) / step + n, order=1)

        out[detector, site] = (
            corner(half, half) - corner(half, -half) - corner(-half, half) + corner(-half, -half)
        ) @ w
    if not np.isfinite(out).all() or out.min() < -1e-9 or out.sum(0).max() > 1.001:
        raise ArithmeticError("Invalid photon fractions")
    return np.maximum(out, 0.0)


def emission(total, bleach_per_frame):
    """Expected fluorescence relative to an unbleached unit at rest."""
    if (
        total.ndim != 2
        or not np.isfinite(total).all()
        or total.min() < 0
        or not np.isfinite(bleach_per_frame)
        or bleach_per_frame < 0
    ):
        raise ValueError("Invalid illumination history")
    return total * np.exp(-np.cumsum(total, axis=1) * bleach_per_frame)
