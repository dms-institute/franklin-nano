"""Monte Carlo light transport through a layered spherical head. Lengths in mm."""

from dataclasses import dataclass

import numpy as np

ROULETTE_WEIGHT, ROULETTE_ODDS = 1e-3, 0.1


@dataclass(frozen=True)
class Head:
    """Concentric layers, outermost first. The last layer fills the core."""

    radius_mm: float
    thickness_mm: tuple
    absorption_per_mm: tuple
    reduced_scattering_per_mm: tuple
    refractive_index: float = 1.4

    def __post_init__(self):
        arrays = [np.asarray(a, float) for a in (
            self.thickness_mm, self.absorption_per_mm, self.reduced_scattering_per_mm)]
        if len({len(arrays[0]) + 1, len(arrays[1]), len(arrays[2])}) != 1:
            raise ValueError("Give every layer absorption and scattering, and a thickness to all but the core")
        if not all(np.isfinite(a).all() for a in arrays) or min(a.min(initial=0) for a in arrays) < 0:
            raise ValueError("Layer values must be finite and nonnegative")
        if self.refractive_index < 1 or arrays[0].sum() >= self.radius_mm:
            raise ValueError("Require a refractive index of at least 1 and layers thinner than the head")

    @property
    def outer_mm(self):
        """Outer radius of each layer."""
        return self.radius_mm - np.concatenate([[0], np.cumsum(self.thickness_mm)])


def reflectance(cosine, inside, outside=1.0):
    """Unpolarised Fresnel reflectance for light leaving a medium."""
    cosine = np.clip(cosine, 0, 1)
    sine = inside / outside * np.sqrt(1 - cosine**2)
    beyond = np.sqrt(np.clip(1 - sine**2, 0, None))
    s = (inside*cosine - outside*beyond) / np.maximum(inside*cosine + outside*beyond, 1e-12)
    p = (inside*beyond - outside*cosine) / np.maximum(inside*beyond + outside*cosine, 1e-12)
    return np.where(sine >= 1, 1.0, (s**2 + p**2) / 2)


def isotropic(rng, count):
    z, turn = rng.uniform(-1, 1, count), rng.uniform(0, 2*np.pi, count)
    ring = np.sqrt(1 - z**2)
    return np.column_stack([ring*np.cos(turn), ring*np.sin(turn), z])


def trace(head, position_mm, direction, rng, track=None):
    """Follow photons until they leave or are absorbed.

    Returns exit points and the share of each photon that survived to leave.
    Scattering uses the reduced coefficient with isotropic turns, which holds
    after a few scattering lengths. Absorption is applied along the exact path.
    A list given as `track` receives (photon numbers, positions) after every step.
    """
    position, direction = (np.array(a, float) for a in (position_mm, direction))
    outer = head.outer_mm
    inner = np.append(outer[1:], 0.0)
    absorb, scatter = (np.asarray(a, float) for a in (head.absorption_per_mm, head.reduced_scattering_per_mm))
    radius = np.linalg.norm(position, axis=1)
    if (radius > head.radius_mm*(1 + 1e-9)).any():
        raise ValueError("Photons must start inside the head")
    layer = np.maximum((radius[:, None] <= outer*(1 + 1e-12)).sum(1) - 1, 0)
    weight, number = np.ones(len(position)), np.arange(len(position))
    exits, shares = [], []
    while len(position):
        along = np.einsum("ij,ij->i", position, direction)
        square = np.einsum("ij,ij->i", position, position)
        reach = -along + np.sqrt(np.maximum(along**2 - square + outer[layer]**2, 0))
        inward = along**2 - square + inner[layer]**2
        dips = (along < 0) & (inward > 0) & (inner[layer] > 0)
        dive = np.where(dips, -along - np.sqrt(np.maximum(inward, 0)), np.inf)
        with np.errstate(divide="ignore"):
            free = rng.exponential(size=len(position)) / scatter[layer]
        step = np.maximum(np.minimum(np.minimum(reach, dive), free), 0)
        position += direction*step[:, None]
        weight *= np.exp(-absorb[layer]*step)
        if track is not None:
            track.append((number, position.copy()))

        turned = free <= np.minimum(reach, dive)
        down = ~turned & (dive < reach)
        up = ~turned & ~down
        direction[turned] = isotropic(rng, turned.sum())
        layer[down] += 1
        surface = up & (layer == 0)
        layer[up & ~surface] -= 1

        alive = np.ones(len(position), bool)
        at = np.flatnonzero(surface)
        if len(at):
            normal = position[at] / np.linalg.norm(position[at], axis=1)[:, None]
            cosine = np.einsum("ij,ij->i", normal, direction[at])
            back = rng.random(len(at)) < reflectance(cosine, head.refractive_index)
            direction[at[back]] -= 2*cosine[back, None]*normal[back]
            out = at[~back]
            exits.append(position[out])
            shares.append(weight[out])
            alive[out] = False
        faint = alive & (weight < ROULETTE_WEIGHT)
        lucky = rng.random(len(position)) < ROULETTE_ODDS
        weight[faint & lucky] /= ROULETTE_ODDS
        alive &= ~(faint & ~lucky)
        if not alive.all():
            position, direction, weight, layer, number = (
                a[alive] for a in (position, direction, weight, layer, number))
    return (np.concatenate(exits) if exits else np.empty((0, 3)),
            np.concatenate(shares) if shares else np.empty(0))


def escape_profile(head, position_mm, rng, edges_rad):
    """Photons leaving per mm² of scalp, per photon emitted, against angle from the +z axis.

    Sources are centred on that axis. Also returns the statistical error of each value.
    """
    count = len(position_mm)
    exits, share = trace(head, position_mm, isotropic(rng, count), rng)
    angle = np.arccos(np.clip(exits[:, 2]/head.radius_mm, -1, 1))
    area = 2*np.pi*head.radius_mm**2*-np.diff(np.cos(edges_rad))
    total = np.histogram(angle, edges_rad, weights=share)[0]
    spread = np.sqrt(np.histogram(angle, edges_rad, weights=share**2)[0])
    return total/area/count, spread/area/count


def diffuse_reflectance(head, count, rng):
    """Share of diffuse light shone on the scalp that comes back out, after entering."""
    start = np.tile([0.0, 0.0, head.radius_mm], (count, 1))
    # Lambertian light in air, bent inward by the surface. Fresnel loss is weighted in.
    air = np.sqrt(rng.random(count))
    entered = 1 - reflectance(air, 1.0, head.refractive_index)
    turn = rng.uniform(0, 2*np.pi, count)
    sine = np.sqrt(1 - air**2)/head.refractive_index
    inward = np.column_stack([sine*np.cos(turn), sine*np.sin(turn), -np.sqrt(1 - sine**2)])
    keep = rng.random(count) < entered
    _, share = trace(head, start[keep], inward[keep], rng)
    return float(share.sum()/count)


def light_at_depth(irradiance, escape_through_lit_area, refractive_index=1.4):
    """Fluence rate at a point from even diffuse light on the scalp.

    Light paths run both ways, so the photons that would leave the point through
    the lit area also tell how much lamp light arrives.
    """
    return 4*refractive_index**2*irradiance*escape_through_lit_area


def detection_sigma(signal, resting, *, collection, background, gain=1.0, resting_gain=None):
    """Signal over noise for extra photons seen by many detectors at once.

    `signal` and `resting` are photons made before any gain, `collection` the
    chance that one photon is counted at each detector, and `background` the
    other counts there. Each first photon becomes `gain` photons, without noise
    of its own, the best case. Those copies share the luck of their first photon
    across all detectors, which no amount of gain removes. Detectors are combined
    with the best linear weights.
    """
    resting_gain = gain if resting_gain is None else resting_gain
    collection = np.asarray(collection, float)
    single = background + collection*(gain*signal + resting_gain*resting)
    shared = gain*(gain - 1)*signal + resting_gain*(resting_gain - 1)*resting
    strength = np.sum(np.divide(collection**2, single, out=np.zeros_like(collection), where=single > 0))
    return float(gain*signal*np.sqrt(strength/(1 + shared*strength)))
