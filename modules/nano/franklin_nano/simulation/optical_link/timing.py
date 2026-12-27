"""Synthetic two-bin receiver. No command clock or event labels enter the decoder."""

from dataclasses import dataclass

import numpy as np
from scipy.special import betaincinv


def interval(successes, n, alpha=0.05):
    """Exact one-sided binomial limits, each at confidence 1-alpha."""
    if not 0 <= successes <= n or not 0 < alpha < 1:
        raise ValueError("Invalid counts or tail probability")
    lo = betaincinv(successes, n - successes + 1, alpha) if successes else 0.0
    hi = betaincinv(successes + 1, n - successes, 1 - alpha) if successes < n else 1.0
    return dict(
        count=int(successes),
        n=int(n),
        rate=float(successes / n) if n else None,
        lower=float(lo),
        upper=float(hi),
    )


def calibrate_reference(tile, rng, *, reference_scale=1.0, samples=512):
    """Estimate monitor gain on a separate command-only block with reporter light off."""
    if (
        type(samples) is not int
        or samples < 1
        or tile.leakage_e <= 0
        or reference_scale <= 0
        or not np.isfinite(reference_scale)
    ):
        raise ValueError("Need a positive monitor and calibration signal")
    data = rng.poisson(tile.leakage_e + tile.background_e, samples)
    ref = rng.poisson(tile.reference_gain * reference_scale * tile.leakage_e, samples)
    if max(data.max(), ref.max()) >= tile.well_e:
        raise ValueError("Calibration clipped")

    def mean(a):
        return float((a + rng.normal(0.0, tile.read_noise_e, samples)).mean())

    signal = mean(data) - tile.background_e
    monitor = mean(ref)
    if min(signal, monitor) <= 0:
        raise ValueError("Missing calibration signal")
    return monitor / (tile.reference_gain * signal)


def capture(q, leakage, tile, rng, *, reference_scale=1.0, correction=1.0):
    """Sample data and an independent, brighter command-only reference.

    Source q already includes illumination, PSF mixing and bleaching. Each
    detector has its own optical monitor. Even zero leakage incurs read noise.
    """
    if (
        correction <= 0
        or not np.isfinite(correction)
        or q.shape != leakage.shape
        or q.ndim != 3
        or q.shape[1] != 2
        or np.min(q) < 0
        or np.min(leakage) < 0
    ):
        raise ValueError("Nonnegative (block, two sites, time) arrays required")
    data = rng.poisson(q + leakage + tile.background_e)
    ref = rng.poisson(tile.reference_gain * reference_scale * leakage)
    clipped = np.logical_or(data >= tile.well_e, ref >= tile.well_e).any(axis=(1, 2))

    def read(a):
        return np.minimum(a, tile.well_e) + rng.normal(0.0, tile.read_noise_e, a.shape)

    return read(data) - tile.background_e - read(ref) / (tile.reference_gain * correction), clipped


@dataclass
class Reader:
    """Search the entire record, then refine the best peak in each channel.

    This version assumes at most one spike per channel per record. Its output
    is offline. The amplitude gate and template are fixed before held-out runs.
    """

    reference: np.ndarray
    zero: int
    response_e: tuple
    dt_s: float
    background_e: float
    read_noise_e: float

    def __post_init__(self):
        same, other = self.response_e
        if (
            not 0 <= other < same
            or not np.isfinite([same, other, self.dt_s]).all()
            or self.dt_s <= 0
            or self.reference.ndim != 1
            or not 0 < self.zero < len(self.reference)
            or not np.isfinite(self.reference).all()
        ):
            raise ValueError("Require a valid response, clock and identifiable optical map")
        self.unmix = np.linalg.inv([[same, other], [other, same]])
        self.box = round(0.0008 / self.dt_s)
        self.radius = round(0.0005 / self.dt_s)
        if not 1 <= self.box < len(self.reference) or self.radius < 1:
            raise ValueError("Insufficient samples for registration")
        self.sign = np.sign(self.reference[np.argmax(abs(self.reference))])
        sums = np.convolve(self.sign * self.reference, np.ones(self.box), "valid")
        self.box_start = np.argmax(sums)
        # Local fit removes the unknown constant term from the peak window.
        a = self.reference - self.reference.mean()
        self.energy = float(a @ a)
        if self.energy <= 0:
            raise ValueError("Flat timing reference")
        self.template = a / self.energy
        noise = np.sqrt(
            (same + other + self.background_e + self.read_noise_e**2)
            * (self.unmix[0] @ self.unmix[0])
            / self.energy
        )
        self.gate = max(0.45, 7 * noise)

    def decode(self, data, *, refine=True):
        if data.ndim != 3 or data.shape[1] != 2 or not np.isfinite(data).all():
            raise ValueError("Expected finite records with two channels")
        nt = data.shape[-1]
        width = len(self.reference)
        if nt < width + 2 * self.radius:
            raise ValueError("Record too short for search")
        x = (self.unmix @ data).reshape(-1, nt)
        cs = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
        peak = np.argmax((cs[:, self.box :] - cs[:, : -self.box]) * self.sign, axis=1)
        mid = np.clip(peak - self.box_start, self.radius, nt - width - self.radius)
        start = mid - self.radius
        k = np.arange(len(x))
        neighborhood = x[k[:, None], start[:, None] + np.arange(width + 2 * self.radius)]
        frames = np.lib.stride_tricks.sliding_window_view(neighborhood, width, axis=1)
        fit = frames @ self.template

        # A truncated HH reference has asymmetric ends. Normalize each
        # comparison window, or its energy slope biases all timestamps.
        def rolling(z):
            integ = np.pad(np.cumsum(z, axis=1), ((0, 0), (1, 0)))
            return integ[:, width:] - integ[:, :-width]

        variance = rolling(neighborhood**2) - rolling(neighborhood) ** 2 / width
        coef = fit * np.sqrt(self.energy / np.maximum(variance, 1e-20))
        idx = coef.argmax(axis=1)
        j = np.clip(idx, 1, len(fit[0]) - 2)
        a, b, c = coef[k, j - 1], coef[k, j], coef[k, j + 1]
        curvature = 2 * b - a - c
        delta = np.divide(0.5 * (c - a), curvature, out=np.zeros_like(b), where=curvature > 0)
        phase = np.clip(delta, -0.5, 0.5)
        if refine:
            # A local maximum-likelihood step at the steep rising edge. A
            # robust estimate of resting light uses the whole record and no
            # knowledge of event position. Do not let plateau duration or
            # rebound dominate the phase estimate.
            width0 = round(0.001 / self.dt_s)
            full = nt // width0
            quiet = np.median(x[:, : full * width0].reshape(len(x), full, width0).mean(-1), axis=1)
            axis = (np.arange(width) - self.zero) * self.dt_s
            slope = np.gradient(self.reference)
            weights = np.exp(-0.5 * (axis / 0.00016) ** 2) / np.maximum(0.1, 1 + self.reference)
            score = weights * slope
            relative = frames[k, j] / np.maximum(0.1, quiet[:, None]) - 1.0
            step = (self.reference - relative) @ score / (slope @ score)
            phase = np.clip(step, -5.0, 5.0)
        time_s = (start + j + self.zero + phase) * self.dt_s
        calls = (fit[k, j] >= self.gate) & (j == idx)
        return np.where(calls, time_s, np.nan).reshape(-1, 2)


def grade(truth, predictions, clipped, *, tolerance_s=25e-6):
    """No credit on a clipped record. Include all misses in the denominator."""
    if (
        truth.ndim != 2
        or truth.shape[1] != 2
        or truth.shape != predictions.shape
        or clipped.shape != (len(truth),)
        or not len(truth)
        or np.isinf(truth).any()
        or np.isinf(predictions).any()
        or tolerance_s <= 0
    ):
        raise ValueError("Mismatched or invalid event records")
    live = np.isfinite(truth)
    calls = np.isfinite(predictions)
    diff = predictions - truth
    hits = live & calls & (abs(diff) <= tolerance_s) & ~clipped[:, None]
    pair = live.all(axis=1)
    gap = truth[:, 1] - truth[:, 0]
    observed = predictions[:, 1] - predictions[:, 0]
    pairs = hits.all(axis=1) & (gap * observed > 0) & (abs(gap - observed) <= tolerance_s)
    silent = ~live
    false = calls & silent

    def rates(mask, opportunities):
        return [interval(m.sum(), p.sum()) for m, p in zip(mask.T, opportunities.T, strict=True)]

    def errors(error):
        a = abs(error[np.isfinite(error)])
        return np.quantile(a, [0.5, 0.95]).tolist() if len(a) else []

    return {
        "pair_recovery": interval(pairs.sum(), pair.sum()),
        "sensitivity": rates(hits, live),
        "false_probability": rates(false, silent),
        "clipping": interval(clipped.sum(), len(clipped)),
        "silent_false_calls": int(false.sum()),
        "silent_site_blocks": int(silent.sum()),
        "no_call": int((~calls & live).sum()),
        "wrong_order": int((pair & (gap * observed <= 0)).sum()),
        "abs_time_error_s_p50_p95_called": errors(diff),
        "abs_gap_error_s_p50_p95_called": errors(observed - gap),
    }
