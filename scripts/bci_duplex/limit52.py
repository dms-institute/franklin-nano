"""Causal timing ambiguity on synthetic optical counts, without hardware access."""

from math import erfc, pi, sqrt
from pathlib import Path

import numpy as np

from .optics49 import r, s


def ceiling(a, b):
    """Upper bound on equal-prior classification success for independent Poisson bins."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.shape != b.shape
        or not a.size
        or not np.isfinite([a, b]).all()
        or min(a.min(), b.min()) <= 0
    ):
        raise ValueError("Expected positive matched detector means")
    mid = np.sqrt(a) * np.sqrt(b)
    log_ratio = np.log(a) - np.log(b)
    distance = 0.5 * np.sum((np.sqrt(a) - np.sqrt(b)) ** 2)
    mean = np.sum(mid * log_ratio - (a - b))
    variance = np.sum(mid * log_ratio**2)
    # Overlap = affinity * E_mid exp(-|log likelihood ratio|/2).
    # Jensen and RMS give a deterministic lower bound on overlap.
    lower = np.exp(-distance - 0.5 * np.hypot(mean, np.sqrt(variance)))
    # Fourier representation of exp(-|x|/2), with a conservative phase
    # error and a tail bounded by the modulus of the characteristic function.
    if 1e-12 < variance < 1000:
        max_step = np.max(abs(log_ratio))
        cutoff = pi / max_step
        stop = min(cutoff, 6 / sqrt(variance))
        phase = abs(mean) * stop + np.sum(mid * abs(log_ratio) ** 3) * stop**3 / 6
        # Uniform phase bound is loose. Instead integrate its square against
        # the Gaussian envelope using full half-normal moments.
        cubic = np.sum(mid * abs(log_ratio) ** 3) / 6
        error = (mean**2 + 2 * abs(mean) * cubic / variance + 3 * cubic**2 / variance**2) / sqrt(
            2 * pi * variance
        )
        tail = (np.exp(-variance * stop**2 / 2) + np.exp(-2 * variance * stop**2 / pi**2)) / (
            pi * stop
        ) + 1 / (pi * cutoff)
        if phase <= sqrt(2):
            gaussian = np.exp(variance / 8) * erfc(sqrt(variance / 8))
            lower = max(lower, np.exp(-distance) * (gaussian - error - tail))
    if not np.isfinite(lower):
        raise ValueError("Invalid Poisson overlap")
    return float(1 - 0.5 * lower)


def prefix(a, b, ends, event, deadline, latency, shift):
    if (
        not np.isfinite([event, deadline, latency, shift]).all()
        or not 0 <= latency <= deadline < shift
    ):
        raise ValueError("Need disjoint timing windows")
    if (
        a.shape != b.shape
        or a.ndim != 2
        or ends.shape != (a.shape[1],)
        or not np.isfinite(ends).all()
        or not (np.diff(ends) > 0).all()
    ):
        raise ValueError("Invalid clock or counts")
    keep = ends + latency <= event + deadline
    return ceiling(a[:, keep], b[:, keep])


def chain(means, ends, event, deadline, latency, shift):
    """Sum adjacent error lower bounds. An early and a late first call are disjoint."""
    if len(means) < 2:
        raise ValueError("Expected at least two hypotheses")
    adjacent = [
        prefix(a, b, ends, event + i * shift, deadline, latency, shift)
        for i, (a, b) in enumerate(zip(means[:-1], means[1:], strict=True))
    ]
    return 1 - 2 * sum(1 - u for u in adjacent) / len(means), adjacent


def run():
    data = s.c.r.audit(s.tr.SOURCE)
    geo = s.c.r.audit(s.tr.MODEL)
    b, t, _ = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)
    drift = b.values["drift_rms_m"]
    left, right = [
        s.g.pp.patch_optics(b.scope, t, s.c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True)[1]
        for d in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["emitted_per_bin"]
    rows = []
    cases = list(s.tr.cases(t, geo["disk_beam"]))
    for i, (row, (gain, site, mode, cmd)) in enumerate(zip(data["rows"], cases, strict=True)):
        if (gain, site, mode) != (row["gain"], row["site"], row["mode"]):
            raise ValueError("Catalog mismatch")
        if mode != "single" or gain not in (0.9, 1.1):
            continue
        v = np.array(row["voltage_v"])
        shift = 25.1e-6
        grid = np.arange(v.shape[1])
        event = row["truth_s"][site][0]
        signals = []
        for j in range(10):
            shifted = np.array([np.interp(grid - j * shift / t.exposure_s, grid, x) for x in v])
            signals.append(matrix @ s.emission(b, t, z, geo["matched_read"], cmd, shifted))
        for k in range(4):
            ends = (grid + k / 4) * t.exposure_s
            pickup = s.c.rx.exposures(cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), k / 4)
            means = [
                s.c.rx.exposures(x, k / 4) + t.background_e + t.leakage_e * pickup for x in signals
            ]
            upper, adjacent = chain(means, ends, event, r.LIMIT, r.timing.LATENCY, shift)
            zero, _ = chain(means, ends, event, r.LIMIT, 0, shift)
            rows.append(
                dict(
                    index=i,
                    gain=gain,
                    site=site,
                    phase=k / 4,
                    upper=upper,
                    adjacent=adjacent,
                    zero_processing_upper=zero,
                )
            )
    if len(rows) != 16:
        raise ValueError("Unexpected challenge count")
    report = dict(
        source="Synthetic voltage shifts with fixed commands",
        physical_test_ready=False,
        delay_s=shift,
        deadline_s=r.LIMIT,
        processing_s=r.timing.LATENCY,
        rows=rows,
        choices=10,
        mean_zero_processing_upper=float(np.mean([x["zero_processing_upper"] for x in rows])),
        mean_upper=float(np.mean([x["upper"] for x in rows])),
    )
    s.r.m.temporal.save(
        "limit52",
        report,
        [Path(__file__), Path(r.__file__), Path(s.__file__), s.tr.SOURCE, s.tr.MODEL],
    )
    print(report["mean_upper"], min(x["upper"] for x in rows), max(x["upper"] for x in rows))


if __name__ == "__main__":
    run()
