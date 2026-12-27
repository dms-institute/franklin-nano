"""Projected identical circular sources in one planar optical site."""

import math

import numpy as np

from .planar_patch import disk


def partition(reporters, channels, target):
    if any(type(n) is not int or n <= 0 for n in (reporters, channels, target)):
        raise ValueError("Positive integer populations required")
    common = math.gcd(reporters, channels)
    divisors = {
        v for i in range(1, math.isqrt(common) + 1) if common % i == 0 for v in (i, common // i)
    }
    n = min(divisors, key=lambda k: (abs(k - target), k))
    return n, reporters // n, channels // n


def lattice(count):
    """Select antipodal pairs of nearest triangular lattice sites in pitch units."""
    if type(count) is not int or count < 2 or count % 2:
        raise ValueError("Expected an even count of at least two")
    width = math.ceil(math.sqrt(count)) + 1
    candidates = []
    for j in range(width + 1):
        for i in range(-width, width + 1):
            u = 2 * i + 1 + (j % 2)
            if j or u > 0:
                candidates.append((u * u + 3 * j * j, u, j))
    half = np.array([(u / 2, j * math.sqrt(3) / 2) for _, u, j in sorted(candidates)[: count // 2]])
    return np.vstack([half, -half])


def clearance(xy, radius, site_radius):
    """Worst independent radial displacement allowed before boundary contact."""
    xy = np.asarray(xy, dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or len(xy) < 2
        or not np.isfinite(xy).all()
        or not np.isfinite([radius, site_radius]).all()
        or min(radius, site_radius) <= 0
    ):
        raise ValueError("Invalid disk geometry")
    edge = site_radius - radius - np.linalg.norm(xy, axis=1).max()
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    gap = distances.min() - 2 * radius
    return dict(edge_m=float(edge), gap_m=float(gap), margin_m=float(min(edge, gap / 2)))


def illumination(xy, radius, tile, order):
    """Mean incident fraction on equal populations distributed over each copy."""
    x, y, w = disk(radius, order)
    x = x + xy[:, 0, None]
    y = y + xy[:, 1, None]
    return np.array(
        [
            (np.exp(-((x + d) ** 2 + y**2) / (2 * tile.command_sigma_m**2)) @ w).mean()
            for d in (0, tile.spacing_m)
        ]
    )
