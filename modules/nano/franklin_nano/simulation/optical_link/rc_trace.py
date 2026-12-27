"""Piecewise constant photocurrent into a first-order AC-coupled load."""

import numpy as np
from scipy.signal import lfilter


def trace(current_a, dt_s, tau_s):
    """Bin-start current and integrated charge. Start from dark equilibrium."""
    x = np.asarray(current_a, float)
    if (
        not x.ndim
        or not x.size
        or not np.isfinite(x).all()
        or not np.isfinite([dt_s, tau_s]).all()
        or min(dt_s, tau_s) <= 0
    ):
        raise ValueError("Need finite currents and positive time constants")
    step = -np.expm1(-dt_s / tau_s)
    start = lfilter([1.0, -1.0], [1.0, step - 1.0], x, axis=-1)
    return start, start * (tau_s * step)
