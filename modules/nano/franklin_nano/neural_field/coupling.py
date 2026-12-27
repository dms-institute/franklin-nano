"""One-step predictive coupling diagnostics for uniformly sampled, aligned traces.

These are descriptive measures. Feedback, common inputs, and unmodeled delays
can all affect them. None independently demonstrates a physical causal link.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert
from scipy.stats import f


def _pair(a, b):
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        raise ValueError("Expected real signals")
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 5:
        raise ValueError("Require two aligned 1-D traces with at least five samples")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Require finite signals")

    # Scaling before centering avoids overflow and keeps the intercept and
    # lagged predictors on comparable scales across different signal units.
    def centered(z):
        z = z / (np.max(np.abs(z)) or 1.0)
        return z - z.mean()

    return centered(x), centered(y)


def granger_causality(source, target) -> float:
    """Log residual variance ratio in nats for nested linear AR(1) fits.

    The baseline predicts the next target from its own previous value plus
    an intercept. The full model adds the previous source. The roundoff
    floor makes a noiseless, exactly predictive source yield a finite score.
    """
    x, y = _pair(source, target)
    own = np.column_stack((np.ones(len(y) - 1), y[:-1]))
    full = np.column_stack((own, x[:-1]))

    def rss(design):
        coef = np.linalg.lstsq(design, y[1:], rcond=None)[0]
        error = y[1:] - design @ coef
        return float(error @ error)

    reduced = rss(own)
    floor = np.finfo(float).eps * (y @ y)
    if reduced <= floor:
        return 0.0
    return max(0.0, float(np.log(reduced / max(rss(full), floor))))


def transfer_entropy(source, target, *, bins: int = 4) -> float:
    """Plug-in I(target[t+1]; source[t] | target[t]) in bits.

    Equal-width bins are fit separately to each signal. This descriptive
    estimator has positive finite-sample bias, especially for sparse bins.
    """
    x, y = _pair(source, target)
    if type(bins) is not int or not 2 <= bins <= 32:
        raise ValueError("Choose 2 to 32 bins per signal")
    edges = np.histogram_bin_edges(y, bins=bins)
    counts, _ = np.histogramdd(
        (x[:-1], y[:-1], y[1:]), bins=(np.histogram_bin_edges(x, bins=bins), edges, edges)
    )
    i, j, k = counts.nonzero()
    n = counts[i, j, k]
    ratio = n * counts.sum(axis=(0, 2))[j] / (counts.sum(2)[i, j] * counts.sum(0)[j, k])
    return max(0.0, float(n @ np.log2(ratio) / n.sum()))


def phase_locking_value(a, b) -> float:
    """Mean resultant length of the analytic phase difference, in [0, 1].

    Most meaningful on narrowband signals. Zero denotes no usable phase
    signal when one or both traces are flat.
    """
    x, y = _pair(a, b)
    product = hilbert(x) * np.conj(hilbert(y))
    amplitude = np.abs(product)
    keep = amplitude > np.finfo(float).eps * amplitude.max()
    if not keep.any():
        return 0.0
    return min(1.0, float(abs((product[keep] / amplitude[keep]).mean())))


@dataclass(frozen=True)
class CouplingReport:
    granger_forward: float
    granger_reverse: float
    transfer_entropy_forward: float
    transfer_entropy_reverse: float
    phase_locking: float
    samples: int

    def direction(self, *, alpha: float = 0.01) -> str:
        """Screen both directions using Bonferroni-adjusted nested F tests.

        Assumes a stationary linear model with independent Gaussian residuals
        and full rank. Significance is approximate for lagged time series.
        """
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        df = self.samples - 4  # N-1 observations and three full-model coefficients
        threshold = np.log1p(f.isf(alpha / 2, 1, df) / df)
        forward = self.granger_forward > threshold
        reverse = self.granger_reverse > threshold
        if forward and reverse:
            return "bidirectional"
        if forward:
            return "forward"
        if reverse:
            return "reverse"
        return "no detectable coupling"


def coupling_report(a, b) -> CouplingReport:
    """Summarize predictive association. Forward always means a predicts b."""
    return CouplingReport(
        granger_forward=granger_causality(a, b),
        granger_reverse=granger_causality(b, a),
        transfer_entropy_forward=transfer_entropy(a, b),
        transfer_entropy_reverse=transfer_entropy(b, a),
        phase_locking=phase_locking_value(a, b),
        samples=len(a),
    )
