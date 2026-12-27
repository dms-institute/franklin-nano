"""Reduced optical bench model. Rates and spatial illumination are hypothetical."""
import numpy as np


def emission(light, *, exchange, dt_us=10., lifetime_us=50.):
    """Independent four-node groups driven by normalized local reporter light.

    Each node's excited fraction follows dx/dt = (pump*(1-x)-x)/tau.
    Alternate exact local evolution with a conservative nearest-neighbor
    mixing step inside each group. Return summed emission relative to rest.
    No coupling between groups, gain, or individually visible hidden states.
    """
    light = np.asarray(light, dtype=float)
    if (light.ndim < 1 or not light.size or not np.isfinite(light).all()
            or light.min() < 0 or not 0 <= exchange <= 1
            or not np.isfinite([dt_us, lifetime_us]).all() or min(dt_us, lifetime_us) <= 0):
        raise ValueError("Invalid excitation, exchange or time scale")
    mask = np.array([.25, 1., .5, 2.])
    transition = np.eye(4) * (1 - exchange)
    transition += exchange * (np.roll(np.eye(4), 1, 0) + np.roll(np.eye(4), -1, 0)) / 2
    decay = np.exp(-(1 + mask) * dt_us / lifetime_us)
    rest = np.linalg.solve(np.eye(4) - transition * decay,
                           transition @ ((1 - decay) * mask / (1 + mask)))
    x = np.broadcast_to(rest, (*light.shape[:-1], 4)).reshape(-1, 4).copy()
    flat = light.reshape(-1, light.shape[-1])
    out = np.empty_like(flat)
    for i in range(flat.shape[1]):
        pump = flat[:, i, None] * mask
        x += (pump / (1 + pump) - x) * -np.expm1(-(1 + pump) * dt_us / lifetime_us)
        x = x @ transition
        out[:, i] = x.sum(1) / rest.sum()
    return out.reshape(light.shape)
