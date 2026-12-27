"""Replay and score a fixed, nonliving optical receiver experiment. No hardware I/O."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from franklin_nano.simulation.optical_link.timing import Reader, grade, interval
else:
    from timing import Reader, grade, interval

INPUTS = (
    "config.json",
    "profiles.csv",
    "schedule.csv",
    "markers_template.csv",
    "bench.py",
    "timing.py",
    "memory.json",
    "README.md",
)
FIELDS = ("id", "kind", "artifact_bin", "a_bin", "b_bin", "a_profile", "b_profile")
MARKERS = ("id", "a_s", "b_s", "period_s", "clipped", "dropped")
MODES = ("nominal", "skew", "leak", "low_light")
CAL = ("background", "only_a", "only_b", "artifact")
BATCH = 16


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify(root):
    if json.loads((root / "manifest.json").read_bytes()) != {p: digest(root / p) for p in INPUTS}:
        raise ValueError("Kit changed since preparation")
    return json.loads((root / "config.json").read_bytes())


def make_plan(root, cfg):
    rng = np.random.default_rng(cfg["schedule_seed"])
    n = cfg["per_code"]
    # Each code occurs equally often. Half of the paired trials have B first.
    codes = rng.permutation(np.repeat([0, 1, 2, 3, 4], [n, n, n, n // 2, n // 2]))
    plan = [(k, -1, -1, -1, -1, -1) for k in CAL]
    for code in codes:
        start = int(rng.integers(1200, 6800))
        a = start + (code == 4) * cfg["gap_bins"] if code in (1, 3, 4) else -1
        b = start + (code == 3) * cfg["gap_bins"] if code in (2, 3, 4) else -1
        ia, ib = rng.integers(1, cfg["profiles"], size=2)
        plan.append(("test", start - 500, a, b, ia if a >= 0 else -1, ib if b >= 0 else -1))
    with (
        (root / "schedule.csv").open("w", newline="") as f,
        (root / "markers_template.csv").open("w", newline="") as t,
    ):
        rows, markers = csv.writer(f), csv.writer(t)
        rows.writerow(FIELDS)
        markers.writerow(MARKERS)
        for i, row in enumerate(plan):
            rows.writerow((i, *row))
            markers.writerow([i] + [""] * (len(MARKERS) - 1))


def load_plan(root):
    return np.genfromtxt(
        root / "schedule.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )


def targets(root):
    """Yield (ID, fractional A, fractional B, shared artifact gate) for a source adapter."""
    cfg = verify(root)
    profiles = np.loadtxt(root / "profiles.csv", delimiter=",", skiprows=1)
    offset = int(profiles[0, 0])
    for row in load_plan(root):
        kind = row["kind"]
        signals = np.zeros((3, cfg["samples"]))
        if kind == "test":
            signals[:2] = 1
            start = row["artifact_bin"]
            signals[2, start : start + 400] = 1
            for j, site in enumerate("ab"):
                k = row[site + "_bin"]
                if k >= 0:
                    i = k + offset
                    signals[j, i : i + len(profiles)] += profiles[:, 1 + row[site + "_profile"]]
        elif kind != "background":
            signals[CAL.index(kind) - 1] = 1
        yield int(row["id"]), *signals


def simulate(root, folder, mode):
    cfg = verify(root)
    if mode not in MODES:
        raise ValueError("Unknown synthetic challenge")
    rng = np.random.default_rng(cfg["rehearsal_seed"])
    plan = load_plan(root)
    raw = np.lib.format.open_memmap(
        folder / "raw.npy", mode="w+", dtype="float32", shape=(len(plan), 4, cfg["samples"])
    )
    same, spill = cfg["response_e"]
    mix = np.array([[same, spill], [spill, same]])
    with (folder / "markers.csv").open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(MARKERS)
        for i, a, b, gate in targets(root):
            row = plan[i]
            test = row["kind"] == "test"
            if test and mode == "skew":
                b = np.roll(b, 6)
            scale = 0.55 if test and mode == "low_light" else 1.0
            leak = cfg["leakage_e"] * gate
            bright = scale * (mix @ np.stack([a, b])) + cfg["background_e"]
            bright += leak * (2.5 if test and mode == "leak" else 1)
            ref = np.broadcast_to(leak * cfg["monitor_ratio"], bright.shape)
            means = np.vstack((bright, ref))
            counts = rng.poisson(means)
            clip = bool(np.any(counts >= cfg["well_e"]))
            raw[i] = np.minimum(counts, cfg["well_e"]) + rng.normal(
                0, cfg["read_noise_e"], counts.shape
            )
            marks = [row[k] * cfg["dt_s"] if row[k] >= 0 else "" for k in ("a_bin", "b_bin")]
            rows.writerow([i, *marks, cfg["dt_s"], int(clip), 0])
    raw.flush()


def read_marks(path, plan, cfg):
    with path.open(newline="") as f:
        rows = csv.reader(f)
        if tuple(next(rows, ())) != MARKERS:
            raise ValueError("Unexpected marker columns")
        truth = np.full((len(plan), 2), np.nan)
        for i, (row, fields) in enumerate(zip(plan, rows, strict=True)):
            idx, a, b, period, clip, dropped = fields
            if idx != str(i) or clip != "0" or dropped != "0":
                raise ValueError(f"Missing, reordered, clipped or dropped data at {i}")
            if not abs(float(period) - cfg["dt_s"]) * cfg["samples"] <= 2e-6:
                raise ValueError("Timebase drift exceeds 2 microseconds per record")
            for j, (key, value) in enumerate(zip(("a_bin", "b_bin"), (a, b), strict=True)):
                if row[key] < 0:
                    if value != "":
                        raise ValueError("Unexpected source event")
                else:
                    truth[i, j] = float(value)
                    if not abs(truth[i, j] - row[key] * cfg["dt_s"]) <= 2e-6:
                        raise ValueError("Source timing outside tolerance")
    return truth[len(CAL) :]


def assess(root, folder, *, source="external/unverified"):
    cfg = verify(root)
    plan = load_plan(root)
    files = {p: digest(folder / p) for p in ("raw.npy", "markers.csv")}
    truth = read_marks(folder / "markers.csv", plan, cfg)
    raw = np.load(folder / "raw.npy", mmap_mode="r", allow_pickle=False)
    if (
        raw.shape != (len(plan), 4, cfg["samples"])
        or raw.dtype.kind != "f"
        or raw.dtype.itemsize < 4
    ):
        raise ValueError("Expected a floating-point array of four complete traces per record")
    if not np.isfinite(raw).all() or raw.max() >= cfg["well_e"] or raw.min() < -20:
        raise ValueError("Invalid or out-of-range detector data")
    bg = cfg["background_e"]
    same, spill = cfg["response_e"]
    cal = raw[: len(CAL)].astype(float)
    means = cal.mean(axis=2)
    mixing = means[1:3, :2] - means[0, :2]
    direct = mixing.diagonal()
    cross = mixing[[0, 1], [1, 0]]
    leak = means[3, :2] - means[0, :2]
    ratio = means[3, 2:] / np.maximum(leak, 1e-9)
    # Provisional equipment checks, fixed before looking at test labels.
    checks = dict(
        background=bool(np.all(abs(means[0, :2] - bg) <= 3)),
        monitor_zero=bool(np.all(abs(means[:3, 2:]) < 0.25)),
        direct=bool(np.all(abs(direct - same) <= 0.05 * same)),
        spill=bool(np.all(abs(cross - spill) <= 1.0)),
        artifact=bool(np.all(abs(leak - cfg["leakage_e"]) <= 0.05 * cfg["leakage_e"])),
        monitor_gain=bool(np.all(abs(ratio - cfg["monitor_ratio"]) <= 0.03 * cfg["monitor_ratio"])),
    )
    fano = cal.var(axis=2, ddof=1) / np.maximum(means + cfg["read_noise_e"] ** 2, 1e-8)
    checks["noise"] = bool(np.all((fano > 0.75) & (fano < 1.25)))
    if not all(checks.values()):
        raise ValueError(f"Failed calibration: {[k for k, v in checks.items() if not v]}")
    reader = Reader(
        np.array(cfg["reference"]),
        cfg["zero"],
        tuple(cfg["response_e"]),
        cfg["dt_s"],
        bg,
        cfg["read_noise_e"],
    )
    predictions = []
    residuals = []
    baseline = []
    monitors = []
    floor = []
    noise = []
    gains = [[] for _ in range(2)]
    profiles = np.loadtxt(root / "profiles.csv", delimiter=",", skiprows=1)
    # Regression over a 2 ms interval including the optical peak.
    selected = profiles[(profiles[:, 0] >= 0) & (profiles[:, 0] < 200), 1:]
    for i in range(len(CAL), len(raw), BATCH):
        chunk = raw[i : i + BATCH].astype(float)
        corrected = chunk[:, :2] - means[0, :2, None] - chunk[:, 2:] / ratio[:, None]
        # Neither the source schedule nor its independent markers enter the decoder.
        predictions.append(reader.decode(corrected))
        rest = corrected[:, :, :500].mean(axis=2)
        baseline.append(rest)
        starts = plan[i : i + len(chunk)]["artifact_bin"]
        artifact = np.take_along_axis(corrected, starts[:, None, None] + np.arange(400), axis=2)
        residuals.append(artifact.mean(axis=2) - rest)
        gates = np.take_along_axis(chunk[:, 2:], starts[:, None, None] + np.arange(400), axis=2)
        monitors.append(gates.mean(axis=2) / means[3, 2:])
        floor.append(chunk[:, 2:, :500].mean(axis=2))
        quiet = chunk[:, :2, :500]
        noise.append(
            quiet.var(axis=2, ddof=1)
            / np.maximum(quiet.mean(axis=2) + cfg["read_noise_e"] ** 2, 1e-8)
        )
        for j, site in enumerate("ab"):
            for m, row in enumerate(plan[i : i + len(chunk)]):
                k = row[site + "_bin"]
                if k >= 0:
                    profile = row[site + "_profile"]
                    expected = selected[:, profile] * same
                    actual = corrected[m, j, k : k + len(expected)] - rest[m, j]
                    gains[j].append((profile, float((actual @ expected) / (expected @ expected))))
    pred = np.concatenate(predictions)
    stats = grade(truth, pred, np.zeros(len(pred), dtype=bool))
    live, calls = np.isfinite(truth), np.isfinite(pred)
    xor = interval(int(np.sum(np.logical_xor(*live.T) == np.logical_xor(*calls.T))), len(pred))
    rest = np.concatenate(baseline)
    residual = np.concatenate(residuals)
    # 128-record windows prevent opposite drifts from cancelling across the run.
    peak_drift = float(np.max(abs(rest.reshape(-1, 128, 2).mean(1) - same - spill)))
    peak_leak = float(np.max(abs(residual.reshape(-1, 128, 2).mean(1))))
    gain_by_profile = [
        [float(np.mean([g for idx, g in group if idx == p])) for p in range(1, cfg["profiles"])]
        for group in gains
    ]
    noise_windows = np.concatenate(noise).reshape(-1, 128, 2).mean(1)
    monitor_error = float(np.max(abs(np.concatenate(monitors) - 1)))
    monitor_floor = float(np.max(abs(np.concatenate(floor))))
    checks.update(
        challenge=monitor_error <= 0.05 and monitor_floor <= 0.3,
        held_out_noise=bool(np.all(abs(noise_windows - 1) <= 0.25)),
        modulation=bool(np.all(abs(np.array(gain_by_profile) - 1) <= 0.1)),
        rest=peak_drift <= 0.05 * (same + spill),
        leakage=peak_leak <= 5,
        pair=stats["pair_recovery"]["lower"] >= 0.95,
        timing=all(s["lower"] >= 0.95 for s in stats["sensitivity"]),
        silent=all(s["upper"] <= 0.01 for s in stats["false_probability"]),
        xor=xor["lower"] >= 0.99,
    )
    if files != {p: digest(folder / p) for p in files}:
        raise ValueError("Capture changed during scoring")
    return dict(
        source=source,
        physical_validation=False,
        passed=all(checks.values()),
        checks=checks,
        calibration_mean_e=means.tolist(),
        noise_ratio=fano.tolist(),
        modulation_gain=gain_by_profile,
        max_monitor_error=monitor_error,
        max_monitor_floor_e=monitor_floor,
        held_out_noise_range=[float(noise_windows.min()), float(noise_windows.max())],
        peak_drift_e=peak_drift,
        peak_leak_e=peak_leak,
        metrics=stats,
        xor=xor,
        files_sha256=files,
        manifest_sha256=digest(root / "manifest.json"),
        seed=cfg["schedule_seed"],
        simulation_seed=cfg["rehearsal_seed"] if source.startswith("synthetic/") else None,
    )


def rehearse(root, mode):
    with tempfile.TemporaryDirectory() as tmp:
        simulate(root, Path(tmp), mode)
        return assess(root, Path(tmp), source="synthetic/" + mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("rehearse").add_argument("mode", choices=MODES)
    score = cmd.add_parser("score")
    score.add_argument("folder", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.action == "rehearse":
        report = rehearse(root, args.mode)
        save(root / (args.mode + ".json"), report)
    else:
        report = assess(root, args.folder)
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print(
        json.dumps(
            {key: report[key] for key in ("source", "passed", "physical_validation", "checks")}
        )
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
