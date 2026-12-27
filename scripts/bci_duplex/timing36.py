"""Offline receiver timing with a frozen trailing filter. No device access."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from . import receiver35 as r

WIDTH = 16
QUIET = 180
SEED = 360100
LATENCY = 5e-6


def filtered(counts, monitor, blanks, ref):
    """Two ports, one record. Exclude the partial prefix, use completed frames only."""
    bg, on = blanks.mean(axis=-1)
    y = counts[:, 1:] - bg[:, None] - monitor[:, 1:] * (on - bg)[:, None]
    demixed = np.linalg.solve(ref["mixing"], y) / ref["read"]
    correction = np.exp(np.arange(1, y.shape[1] + 1) * ref["bleach"] * ref["read"])
    v = -0.065 + (demixed * correction - 1) / ref["slope"]
    return lfilter(np.ones(WIDTH) / WIDTH, [1.0], v, axis=1)[:, WIDTH - 1 :]


def calibrated(counts, monitor, blanks, ref, ends, threshold, latency):
    """First 180 full bins are a known quiet preamble, never score them as events."""
    if counts.shape[1] <= QUIET + WIDTH or monitor[:, 1 : QUIET + 1].max() > 0.05:
        raise ValueError("Missing quiet preamble")
    v = filtered(counts, monitor, blanks, ref)
    # Use raw full bins exactly once for the resting level estimate.
    bg, on = blanks.mean(axis=-1)
    y = counts[:, 1 : QUIET + 1] - bg[:, None] - monitor[:, 1 : QUIET + 1] * (on - bg)[:, None]
    scale = np.linalg.solve(ref["mixing"], y.mean(axis=1)) / ref["read"]
    if not np.isfinite(scale).all() or np.any(abs(scale - 1) > 0.1):
        raise ValueError("Preamble outside receiver range")
    relative = (v[:, QUIET:] + 0.065) * ref["slope"] + 1
    adjusted = (relative / scale[:, None] - 1) / ref["slope"] - 0.065
    return detect(adjusted, ends[QUIET:], threshold, latency)


def detect(v, ends, threshold, latency):
    if not np.isfinite([threshold, latency]).all() or latency < 0 or threshold <= -0.04:
        raise ValueError("Invalid timing model")
    return r.c.frx.sustained_masked(v, ends[WIDTH:] + latency, 1, threshold_v=threshold)


def fit(kit, ref):
    """Set the crossing threshold once using only the interior gain records."""
    readings = []
    for i, row in enumerate(ref["rows"]):
        if row["flat"] or row["gain"] not in (0.95, 1.0, 1.05):
            continue
        y = kit["signal_e"][i]
        v = filtered(y, np.zeros_like(y), np.zeros((2, 2, 1)), ref)
        for port, events in enumerate(row["truth_s"]):
            for event in events:
                # Center a 10 us clock interval plus modeled latency in the 50 us deadline.
                readings.append(
                    np.interp(
                        event + 25e-6 - LATENCY - ref["sample_s"] / 2,
                        kit["end_s"][i, WIDTH:],
                        v[port],
                    )
                )
    return float(np.median(readings))


def check(row, calls):
    truth = row["truth_s"]
    delays, extra, missed = r.c.p.match(calls, truth)
    late = sum(d > 50e-6 for d in delays)
    site = row["site"]
    pair = row["mode"] == "close" and not row["flat"]
    gap_ok = not pair or r.sim.ordered(calls, [site, 1 - site])
    return dict(
        clean=not (late or extra or missed) and gap_ok,
        late=late,
        extra=extra,
        missed=missed,
        gap_only=int(not gap_ok and not (late or extra or missed)),
    )


def group(row):
    return "flat" if row["flat"] else row["mode"]


def total(records):
    return {
        name: dict(
            n=len(rows),
            **{
                k: sum(x[k] for x in rows) for k in ("clean", "late", "missed", "extra", "gap_only")
            },
        )
        for name in ("flat", "close", "neighbor", "same", "single")
        if (rows := [x for x in records if x["group"] == name])
    }


def run():
    kit, ref = r.plan()
    threshold = fit(kit, ref)
    hold = [i for i, row in enumerate(ref["rows"]) if row["gain"] in (0.9, 1.1)]
    samples = {
        name: []
        for name in (
            "previous",
            "trailing",
            "slow",
            "dim",
            "bright",
            "normalized",
            "normalized_dim",
            "normalized_bright",
            "step",
        )
    }
    runs = []
    for draw in range(8):
        rng = np.random.default_rng([SEED, draw])

        def noisy(x, rng=rng):
            vals = rng.poisson(x)
            if (vals >= ref["well_e"]).any():
                raise ValueError("Clipping")
            return vals + rng.normal(0, ref["noise_e"], vals.shape)

        blank = np.full((2, 2, 256), ref["background_e"])
        blank[1] += ref["leak_e"]
        blanks = noisy(blank)
        bg, on = blanks.mean(axis=2)
        for i in hold:
            row = ref["rows"][i]
            ends = kit["end_s"][i]
            monitor = kit["pickup"][i]
            for factor in (1.0, 0.97, 1.03, None):
                if factor is None:
                    scale = np.ones(monitor.shape[1])
                    scale[QUIET + 1 :] = 1.03
                    name = "step"
                else:
                    scale = factor
                    name = {1.0: "normalized", 0.97: "normalized_dim", 1.03: "normalized_bright"}[
                        factor
                    ]
                counts = noisy(
                    ref["background_e"] + ref["leak_e"] * monitor + kit["signal_e"][i] * scale
                )
                v = filtered(counts, monitor, blanks, ref)
                calls = {name: calibrated(counts, monitor, blanks, ref, ends, threshold, LATENCY)}
                if factor == 1:
                    y = counts - bg[:, None] - monitor * (on - bg)[:, None]
                    read = np.full_like(y, ref["read"])
                    read[:, 0] *= row["phase"]
                    old = r.c.frx.causal_ewma_decode(
                        y,
                        np.zeros_like(y, bool),
                        read,
                        np.asarray(ref["mixing"]),
                        0.0,
                        ref["slope"],
                        1.0,
                        bleach_per_unit_bin=ref["bleach"],
                    )
                    calls["previous"] = r.c.frx.sustained_masked(old, ends[1:] + LATENCY, 2)
                    calls["trailing"] = detect(v, ends, threshold, LATENCY)
                    calls["slow"] = detect(v, ends, threshold, 15e-6)
                elif factor is not None:
                    calls["dim" if factor < 1 else "bright"] = detect(v, ends, threshold, LATENCY)
                for name, value in calls.items():
                    samples[name].append(dict(group=group(row), **check(row, value)))
        runs.append(
            {
                name: sum(x["clean"] for x in items[-len(hold) :] if x["group"] != "flat")
                for name, items in samples.items()
            }
        )
    summary = {name: total(items) for name, items in samples.items()}
    report = dict(
        source="simulation",
        physical_test_ready=False,
        kit_sha256=ref["kit_sha256"],
        width=WIDTH,
        quiet_bins=QUIET,
        threshold_v=threshold,
        latency_s=LATENCY,
        seed=SEED,
        draws=runs,
        held_rows=hold,
        summary=summary,
    )
    r.m.temporal.save("timing36", report, r.SOURCES + [Path(__file__), r.ROOT / "manifest.json"])
    print(threshold, summary["normalized"])


def analyse(path, out, latency):
    """Import through the same C35 checks and retain both analyses."""
    kit, ref = r.plan()
    frozen = r.c.r.audit(r.m.ROOT / "timing36.json")
    if frozen["kit_sha256"] != ref["kit_sha256"]:
        raise ValueError("Mismatched timing calibration")
    digest = r.m.pc.digest(path)
    with np.load(path, allow_pickle=False) as raw:
        report = r.assess(raw, kit, ref)
        counts, monitor, blanks, ends = [
            raw[k] for k in ("counts_e", "monitor", "blank_e", "end_s")
        ]
    if r.m.pc.digest(path) != digest:
        raise ValueError("Capture changed")
    rows = []
    for i, row in enumerate(ref["rows"]):
        calls = calibrated(
            counts[i], monitor[i], blanks, ref, ends[i], frozen["threshold_v"], latency
        )
        rows.append(dict(index=i, group=group(row), calls_s=calls, **check(row, calls)))
    result = dict(
        source="external/unverified",
        physical_test_ready=False,
        physical_validation=False,
        raw_sha256=digest,
        assumed_latency_s=latency,
        baseline_zero_latency=report,
        records=rows,
        summary=total(rows),
        threshold_v=frozen["threshold_v"],
    )
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return int(not all(x["clean"] for x in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--latency-us", type=float)
    args = parser.parse_args()
    if args.raw or args.out or args.latency_us is not None:
        if not (args.raw and args.out and args.latency_us is not None):
            parser.error("Supply --raw, --out and --latency-us together")
        raise SystemExit(analyse(args.raw, args.out, args.latency_us * 1e-6))
    run()
