"""Offline repeated read-only calibration and independent capture screening."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from . import read_calibration24 as cal
from .prompt21 import bench
from .recovery23 import audit, f, m

REPEATS = (1, 4, 16, 64, 256)
SEEDS = tuple(range(260000, 260016))


def design():
    pickup = audit(m.ROOT / "pickup23.json")
    light = audit(m.ROOT / "preflight23.json")
    prior = audit(f.SOURCE)
    if not np.isclose(bench.SD, prior["noise_c"], rtol=1e-12, atol=0):
        raise ValueError("Conflicting gate noise")
    return dict(
        dt=pickup["gate_s"] / pickup["bins"],
        bins=pickup["bins"],
        tau=pickup["tau_s"],
        limit=pickup["sufficient_abs_responsivity_below_a_w"],
        margin=pickup["deterministic_headroom_c"],
        peak=light["read_peak_at_actuator_w"],
        spill=prior["budget"]["command_neighbor_ratio"],
        gate_sd=bench.SD,
    )


def bin_noise(gate_sd, bins, repeats, shared_fraction=0.0):
    """White per-bin noise. Shared variance is persistent across repeats."""
    if (
        not np.isfinite(gate_sd)
        or gate_sd <= 0
        or type(bins) is not int
        or bins <= 0
        or type(repeats) is not int
        or repeats <= 0
        or not 0 <= shared_fraction <= 1
    ):
        raise ValueError("Invalid noise or averaging specification")
    return gate_sd * np.sqrt((shared_fraction + (1 - shared_fraction) / repeats) / bins)


def screen(raw, d):
    return cal.assess(
        raw,
        d["tau"],
        d["limit"],
        gate_s=d["dt"] * d["bins"],
        bins=d["bins"],
        headroom_c=d["margin"],
    )


def repeated(raw, d):
    """Audit every raw repeat, two interleaved groups and the average separately."""
    q = np.asarray(raw["charge_c"])
    if q.ndim != 4 or q.shape[0] < 2 or q.shape[0] % 2 or q.shape[2] != 4:
        raise ValueError("Need an even number of full paired captures")
    nr, n, _, k = q.shape
    if raw["invalid"].shape != q.shape or raw["timing_error_s"].shape != q.shape:
        raise ValueError("Missing per-repeat flags")
    if raw["read_power_w"].shape != (nr, n, k) or not np.array_equal(
        raw["repeat_id"], np.arange(nr)
    ):
        raise ValueError("Missing per-repeat power or unordered capture")

    # The code sends one bright and one dim bin per pair. Keep the order
    # fixed across repeats. A flat or reversed input cannot test this code.
    power = np.asarray(raw["read_power_w"])
    if power.dtype.kind not in "fiu" or k % 2:
        raise ValueError("Need numeric complementary power pairs")
    bright = power > d["peak"] * (1 + d["spill"]) / 2
    if (bright[..., ::2] == bright[..., 1::2]).any() or (bright != bright[0]).any():
        raise ValueError("Inconsistent complementary illumination pattern")

    def extract(index):
        item = {key: raw[key] for key in ("period_s", "block_id")}
        for key in ("invalid", "timing_error_s", "read_power_w", "charge_c"):
            a = raw[key][index]
            if isinstance(index, slice):
                a = a.any(0) if key == "invalid" else a.mean(0)
            item[key] = a
        return item

    # No averaging of lost samples, invalid power readings or clock excursions.
    individual = [screen(extract(i), d) for i in range(nr)]
    halves = [screen(extract(slice(i, None, 2)), d) for i in (0, 1)]
    chronological = [
        screen(extract(slice(0, nr // 2)), d),
        screen(extract(slice(nr // 2, None)), d),
    ]
    combined = screen(extract(slice(None)), d)
    failures = sum(not a["eligible_for_review"] for a in individual)
    # Bonferroni bounds on two block means per repeat. Correlations between
    # repeats are allowed. Independent blocks within each repeat are assumed.
    factor = student.isf(0.05 / (4 * nr), n - 1) / student.isf(0.025, n - 1)

    def budget(a):
        gain = abs(a["mean_a_w"]) + factor * a["half_width_a_w"]
        offset = abs(a["mean_gate_offset_c"]) + factor * a["offset_half_width_c"]
        return float(gain / d["limit"] + offset / d["margin"])

    fractions = [budget(a) for a in individual]
    blocked = [i for i, value in enumerate(fractions) if not value < 1]
    groups_ok = all(a["eligible_for_review"] for a in [combined, *halves, *chronological])
    return dict(
        repeats=nr,
        group_averages_passed=groups_ok,
        repeat_budget_upper_fractions=fractions,
        blocked_repeat_ids=blocked,
        individual_failures=failures,
        combined=combined,
        halves=halves,
        chronological_halves=chronological,
        repeat_mean_range_a_w=[
            min(x["mean_a_w"] for x in individual),
            max(x["mean_a_w"] for x in individual),
        ],
        averaged_screen=groups_ok and not blocked,
        all_repeats_passed=failures == 0,
        physical_validation=False,
        physical_test_ready=False,
    )


def synthetic(d, seed, gain, sd, offset=0.0):
    raw = cal.demo(seed, sd, 0.0, dict(read_peak_at_actuator_w=d["peak"]), d["tau"])
    power = raw["read_power_w"]
    power[power == 0] = d["peak"] * d["spill"]
    _, shape = cal.rc_trace.trace(power, d["dt"], d["tau"])
    raw["charge_c"][:, 0] += shape * np.asarray(gain).reshape(-1, 1) + offset
    return raw


def raw_rehearsal(d, seed, nr, mode):
    """Independent repeat noise on a fixed power pattern. Ramp fault changes halfway."""
    raw = synthetic(d, seed, 0.0, 0.0)
    power = raw["read_power_w"]
    _, basis = cal.rc_trace.trace(power, d["dt"], d["tau"])
    sd = bin_noise(d["gate_sd"], d["bins"], 1)
    rng = np.random.default_rng(seed + 1)
    q = rng.normal(0, sd, (nr, *raw["charge_c"].shape))
    gain = np.full(nr, 0.5)
    if mode == "reversal":
        gain[: nr // 2] = 2
        gain[nr // 2 :] = -2
    elif mode == "balanced_reversal":
        gain = np.resize([2.0, -2.0, -2.0, 2.0], nr)
    elif mode == "persistent":
        q *= np.sqrt(0.9)
        q += rng.normal(0, sd * np.sqrt(0.1), q.shape[1:])
    elif mode != "nominal":
        raise ValueError("Unknown rehearsal mode")
    q[:, :, 0] += basis * gain[:, None, None] * d["limit"]
    return dict(
        repeat_id=np.arange(nr),
        period_s=raw["period_s"],
        block_id=raw["block_id"],
        read_power_w=np.broadcast_to(power, (nr, *power.shape)),
        charge_c=q,
        invalid=np.zeros(q.shape, bool),
        timing_error_s=np.zeros(q.shape),
    )


def run(path=None):
    d = design()
    if path is not None:
        with np.load(path, allow_pickle=False) as data:
            result = repeated({key: data[key] for key in data.files}, d)
        print(
            json.dumps(
                dict(result, source="external/unverified", sha256=m.pc.digest(path)), indent=2
            )
        )
        return
    rows = []
    # Exact distribution of a Gaussian average for the specified variance model.
    # Each seed uses fresh data. The same draws across cases isolate parameter effects.
    for name, gain, offset, shared in (
        ("zero", 0.0, 0.0, 0.0),
        ("half", 0.5, 0.0, 0.0),
        ("persistent_noise", 0.5, 0.0, 0.1),
        ("overload", -2.0, 0.0, 0.0),
        ("alternating", np.tile([2.0, -2.0], 32), 0.0, 0.0),
        ("offset", 0.0, 1.2 * d["margin"] / d["bins"], 0.0),
    ):
        for rep in REPEATS:
            sd = bin_noise(d["gate_sd"], d["bins"], rep, shared)
            results = [
                screen(synthetic(d, seed, gain * d["limit"], sd, offset), d) for seed in SEEDS
            ]
            entry = dict(
                case=name,
                repeats=rep,
                shared_variance_fraction=shared,
                bin_sd_c=float(sd),
                paired_gate_sd_c=float(2 * np.sqrt(d["bins"]) * sd),
                passed=sum(a["eligible_for_review"] for a in results),
                mean_passed=sum(a["mean_interval_inside_limit"] for a in results),
                max_charge_c=max(a["peak_combined_charge_c"] for a in results),
            )
            print(name, rep, entry["passed"], flush=True)
            rows.append(entry)
    raw_results = []
    for mode in ("nominal", "persistent", "reversal", "balanced_reversal"):
        capture = raw_rehearsal(d, 261000, 64, mode)
        outcome = repeated(capture, d)
        raw_results.append(dict(mode=mode, **outcome))
        print(mode, outcome["averaged_screen"], outcome["individual_failures"])
        if mode == "nominal":
            demo_path = m.ROOT / "precision26_synthetic.npz"
            np.savez_compressed(demo_path, **capture)
    m.temporal.save(
        "precision26",
        dict(
            candidate="26",
            source="simulation",
            physical_test_ready=False,
            scope="Read-only calibration precision. No online averaging.",
            design=d,
            seeds=SEEDS,
            rows=rows,
            raw_results=raw_results,
            raw_seed=261000,
        ),
        [
            Path(__file__),
            demo_path,
            Path(cal.__file__),
            Path(cal.rc_trace.__file__),
            Path(bench.__file__),
            Path(m.temporal.__file__),
            f.SOURCE,
            m.ROOT / "pickup23.json",
            m.ROOT / "preflight23.json",
            m.ROOT / "read_calibration24.json",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    run(parser.parse_args().capture)
