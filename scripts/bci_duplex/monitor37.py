"""Inert source-monitor replay. No hardware commands or physical validation."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import timing36 as t

r = t.r
BASE = r.m.ROOT / "timing36.json"
SEED = 370000
LEVEL = 20000.0
WELL = 40000.0
NOISE = 3.0
TAP = 0.01
DRAWS = 8


def correct(counts, pickup, blanks, source):
    """Correct only prompt counts. The source must be independent of the event."""
    if source.shape != counts.shape or source.dtype.kind != "f" or not np.isfinite(source).all():
        raise ValueError("Invalid source monitor")
    if np.any(source <= 0) or np.any(source >= WELL):
        raise ValueError("Missing or saturated monitor")
    scale = source / source[:, 1 : t.QUIET + 1].mean(axis=1, keepdims=True)
    bg, on = blanks.mean(axis=2)
    offset = bg[:, None] + pickup * (on - bg)[:, None]
    return (counts - offset) / scale + offset


def verify_monitor(raw):
    src = raw["source_e"]
    times = raw["source_end_s"]
    fault = raw["source_fault"]
    if src.shape != raw["counts_e"].shape or src.dtype.kind != "f" or not np.isfinite(src).all():
        raise ValueError("Monitor shape or values")
    if fault.shape != src.shape or fault.dtype.kind != "b" or fault.any():
        raise ValueError("Monitor fault")
    if (
        times.shape != src.shape
        or times.dtype.kind != "f"
        or not np.isfinite(times).all()
        or np.any(np.diff(times, axis=2) <= 0)
        or np.max(abs(times - raw["end_s"][:, None, :])) > 1e-6
    ):
        raise ValueError("Monitor timing")
    if np.any(src <= 0) or np.any(src >= WELL):
        raise ValueError("Monitor range")
    return src


def frozen():
    kit, ref = r.plan()
    model = r.c.r.audit(BASE)
    if model["kit_sha256"] != ref["kit_sha256"]:
        raise ValueError("Receiver targets changed")
    return kit, ref, model


def analyse(path, out, latency):
    """Validate the original C35 capture plus two independent monitor traces."""
    kit, ref, model = frozen()
    before = r.m.pc.digest(path)
    with np.load(path, allow_pickle=False) as raw:
        baseline = r.assess(raw, kit, ref)
        src = verify_monitor(raw)
        counts, pickup, blanks, ends = [raw[k] for k in ("counts_e", "monitor", "blank_e", "end_s")]
    if r.m.pc.digest(path) != before:
        raise ValueError("Capture changed during review")
    rows = []
    for i, row in enumerate(ref["rows"]):
        y = correct(counts[i], pickup[i], blanks, src[i])
        calls = t.calibrated(y, pickup[i], blanks, ref, ends[i], model["threshold_v"], latency)
        rows.append(dict(index=i, group=t.group(row), calls_s=calls, **t.check(row, calls)))
    result = dict(
        source="external/unverified",
        physical_validation=False,
        physical_test_ready=False,
        raw_sha256=before,
        baseline_zero_latency=baseline,
        assumed_latency_s=latency,
        model_sha256=r.m.pc.digest(BASE),
        records=rows,
        summary=t.total(rows),
    )
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return int(not all(row["clean"] for row in rows))


def noisy(rng, mean, noise, well):
    raw = rng.poisson(mean)
    if (raw >= well).any():
        raise ValueError("Saturated simulation")
    return raw + rng.normal(0, noise, raw.shape)


def scenarios(n):
    """Fixed clocks. No loaded event times, labels or reference targets."""
    one = np.ones((2, n))
    step = one.copy()
    step[:, t.QUIET + 1 :] = 1.03
    transient = one.copy()
    transient[0, 370:410] = 1.03
    transient[1, 370:410] = 0.97
    late = one.copy()
    late[:, 4:] = transient[:, :-4]
    local = one.copy()
    local[0, t.QUIET + 1 :] = 1.03
    return {
        "stable": (one, one),
        "step": (step, step),
        "transient": (transient, transient),
        "lag40us": (transient, late),
        "unseen": (local, one),
    }


def run():
    kit, ref, model = frozen()
    cases = scenarios(kit["signal_e"].shape[-1])
    samples = {k: [] for k in (*cases, "step_no_monitor", "stable_no_monitor", "step_noisy")}
    for draw in range(DRAWS):
        rng = np.random.default_rng([SEED, draw])
        bm = np.full((2, 2, 256), ref["background_e"])
        bm[1] += ref["leak_e"]
        blanks = noisy(rng, bm, ref["noise_e"], ref["well_e"])
        for i in model["held_rows"]:
            row = ref["rows"][i]
            ends = kit["end_s"][i]
            pickup = kit["pickup"][i]
            offset = ref["background_e"] + pickup * ref["leak_e"]
            cache = {}
            for name, (actual, seen) in cases.items():
                key = id(actual)
                if key not in cache:
                    cache[key] = noisy(
                        rng, offset + kit["signal_e"][i] * actual, ref["noise_e"], ref["well_e"]
                    )
                raw = cache[key]
                observed = noisy(rng, seen * LEVEL, NOISE, WELL)
                variants = {name: correct(raw, pickup, blanks, observed)}
                if name in ("stable", "step"):
                    variants[name + "_no_monitor"] = raw
                if name == "step":
                    variants["step_noisy"] = correct(
                        raw, pickup, blanks, noisy(rng, seen * LEVEL / 20, NOISE, WELL)
                    )
                for label, counts in variants.items():
                    calls = t.calibrated(
                        counts, pickup, blanks, ref, ends, model["threshold_v"], t.LATENCY
                    )
                    samples[label].append(dict(group=t.group(row), **t.check(row, calls)))
    summary = {k: t.total(v) for k, v in samples.items()}
    report = dict(
        source="simulation",
        physical_test_ready=False,
        seed=SEED,
        draws=DRAWS,
        assumed_latency_s=t.LATENCY,
        monitor_e=LEVEL,
        monitor_noise_e=NOISE,
        monitor_well_e=WELL,
        assumed_source_tap=TAP,
        source_power_factor=1 / (1 - TAP),
        summary=summary,
        held_rows=model["held_rows"],
        kit_sha256=ref["kit_sha256"],
    )
    r.m.temporal.save("monitor37", report, [*r.SOURCES, Path(t.__file__), Path(__file__), BASE])
    for label, groups in summary.items():
        print(
            label,
            sum(v["clean"] for k, v in groups.items() if k != "flat"),
            groups["close"]["clean"],
            groups["flat"]["clean"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--latency-us", type=float)
    args = p.parse_args()
    if args.raw or args.out or args.latency_us is not None:
        if not args.raw or not args.out or args.latency_us is None:
            p.error("Supply --raw, --out and --latency-us together")
        raise SystemExit(analyse(args.raw, args.out, args.latency_us * 1e-6))
    run()
