"""Offline paired read-only versus dark charge calibration on an inert fixture."""

import argparse
import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import rc_trace
from scipy.stats import t as student

from .recovery23 import audit, m


def assess(raw, tau_s, limit, *, gate_s=50e-6, bins=5, headroom_c=None):
    """Fit each independent block separately. A blank removes common optical pickup."""

    def field(name, shape=None):
        x = np.asarray(raw[name])
        if (
            x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()
            or (shape is not None and x.shape != shape)
        ):
            raise ValueError(f"Invalid {name}")
        return x.astype(float)

    dt = float(field("period_s", ()))
    power = field("read_power_w")
    if power.ndim != 2 or min(power.shape) < 4 or (power < 0).any() or dt <= 0:
        raise ValueError("Need independent blocks with measured, nonnegative optical power")
    n, k = power.shape
    if (np.ptp(power, axis=1) <= 0).any():
        raise ValueError("No measured optical modulation in a block")
    if not np.isfinite(gate_s) or gate_s <= 0 or type(bins) is not int or bins < 1 or k < bins:
        raise ValueError("Insufficient gate samples")
    if headroom_c is not None and (not np.isfinite(headroom_c) or headroom_c <= 0):
        raise ValueError("Invalid residual headroom")
    timing_ok = bool(np.isclose(dt * bins, gate_s, rtol=1e-10, atol=0))
    if not np.isfinite([tau_s, limit]).all() or min(tau_s, limit) <= 0:
        raise ValueError("Missing time constant or limit")
    if not np.array_equal(field("block_id", (n,)), np.arange(n)):
        raise ValueError("Missing or reordered block")
    if (
        np.asarray(raw["invalid"]).dtype.kind != "b"
        or raw["invalid"].shape != (n, 4, k)
        or raw["invalid"].any()
    ):
        raise ValueError("Invalid, dropped or clipped samples")
    if abs(field("timing_error_s", (n, 4, k))).max() >= dt / 2:
        raise ValueError("Clock mismatch")
    q = field("charge_c", (n, 4, k))
    signal = (q[:, 0] - q[:, 1]) - (q[:, 2] - q[:, 3])
    _, basis = rc_trace.trace(power, dt, tau_s)
    # Fit with an intercept, but preserve all offsets in the charge screen.
    measured = signal.copy()
    response = basis.copy()
    basis -= basis.mean(1, keepdims=True)
    signal -= signal.mean(1, keepdims=True)
    norm = (basis * basis).sum(1)
    if (norm <= 0).any():
        raise ValueError("No identifiable read modulation")
    gain = (basis * signal).sum(1) / norm
    if not np.isfinite(gain).all() or gain.std(ddof=1) == 0:
        raise ValueError("Unresolved block uncertainty")
    half = float(student.ppf(0.975, n - 1) * gain.std(ddof=1) / np.sqrt(n))
    avg = float(gain.mean())
    excursions = int((abs(gain) >= limit).sum())
    residual = measured - response * gain[:, None]

    # Estimate a steady offset separately from the worst noisy sliding gate.
    # Each independent block contributes one gate-equivalent offset.
    offsets = residual.mean(1) * bins
    offset_half = float(student.ppf(0.975, n - 1) * offsets.std(ddof=1) / np.sqrt(n))

    def peak_per_block(x):
        windows = np.lib.stride_tricks.sliding_window_view(x, bins, axis=1)
        return abs(windows.sum(-1)).max(1)

    raw_peak = float(peak_per_block(measured).max())
    unexplained = peak_per_block(residual)
    peak = float(unexplained.max())
    # The limit corresponds to a fitted response consuming the entire headroom.
    combined = (
        None
        if headroom_c is None
        else float((abs(gain) * (headroom_c / limit) + unexplained).max())
    )
    shared_ok = bool(timing_ok and combined is not None and max(combined, raw_peak) < headroom_c)

    residual_ok = None if headroom_c is None or not timing_ok else bool(peak < headroom_c)
    mean_ok = abs(avg) + half < limit
    return dict(
        blocks=n,
        mean_a_w=avg,
        mean_gate_offset_c=float(offsets.mean()),
        offset_half_width_c=offset_half,
        half_width_a_w=half,
        residual_rms_c=float(np.sqrt(np.mean((signal - basis * gain[:, None]) ** 2))),
        conditional_limit_a_w=limit,
        mean_interval_inside_limit=mean_ok,
        interval_inside_limit=mean_ok and not excursions and timing_ok,
        blocks_outside_limit=excursions,
        peak_absolute_gain_a_w=float(abs(gain).max()),
        period_s=dt,
        timing_compatible=timing_ok,
        peak_window_residual_c=peak,
        residual_within_headroom=residual_ok,
        peak_observed_charge_c=raw_peak,
        peak_combined_charge_c=combined,
        shared_margin_ok=shared_ok,
        eligible_for_review=mean_ok and excursions == 0 and shared_ok,
        physical_test_ready=False,
        physical_validation=False,
    )


def demo(seed, sd, gain, spec, tau):
    rng = np.random.default_rng(seed)
    n, k = 64, 80
    power = rng.integers(0, 2, (n, k // 2))
    power = np.stack([power, 1 - power], axis=-1).reshape(n, k) * spec["read_peak_at_actuator_w"]
    _, basis = rc_trace.trace(power, 1e-5, tau)
    q = rng.normal(0, sd, (n, 4, k))
    q[:, 0] += gain * basis
    return dict(
        read_power_w=power,
        period_s=np.array(1e-5),
        block_id=np.arange(n),
        invalid=np.zeros(q.shape, bool),
        timing_error_s=np.zeros_like(q),
        charge_c=q,
    )


def run(path=None):
    spec = audit(m.ROOT / "preflight23.json")
    pickup = audit(m.ROOT / "pickup23.json")
    limit = pickup["sufficient_abs_responsivity_below_a_w"]
    tau = pickup["tau_s"]
    options = dict(
        gate_s=pickup["gate_s"], bins=pickup["bins"], headroom_c=pickup["deterministic_headroom_c"]
    )
    if path is not None:
        with np.load(path, allow_pickle=False) as raw:
            result = assess(raw, tau, limit, **options)
        print(
            json.dumps(
                dict(result, source="external/unverified", capture_sha256=m.pc.digest(path)),
                indent=2,
            )
        )
        return
    rows = []
    for sd in (1e-16, 1e-15):
        for gain in (0.0, limit / 2, -2 * limit):
            raw = demo(241000, sd, gain, spec, tau)
            rows.append(dict(assumed_a_w=gain, sd_c=sd, **assess(raw, tau, limit, **options)))
    m.temporal.save(
        "read_calibration24",
        dict(
            source="simulation",
            physical_validation=False,
            physical_test_ready=False,
            seed=241000,
            noise_basis="Independent charge noise per channel per bin",
            rows=rows,
        ),
        [
            Path(__file__),
            Path(rc_trace.__file__),
            m.ROOT / "preflight23.json",
            m.ROOT / "pickup23.json",
        ],
    )
    print([(r["mean_a_w"], r["half_width_a_w"], r["interval_inside_limit"]) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    run(parser.parse_args().capture)
