"""Offline two-load isolation audit for an inert test fixture. No instrument I/O."""

import argparse
import csv
import io
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import checkout17 as bench
from . import matched as m

BLOCKS = 64
SEED = 172000
BINS = 5
OUT = m.ROOT / "isolation17"


def plan():
    b, t = m.design()
    z = m.optics(b, t)
    q = m.charge(b, z)
    spec = dict(
        source="plan",
        physical_validation=False,
        seed=SEED,
        blocks=BLOCKS,
        units_per_site=t.units,
        dt_s=bench.c.DT,
        period_s=bench.schedule(bench.IDLE)["period_s"],
        bins_per_edge=BINS,
        edge_target_c=[q["on_charge_c"], q["off_charge_c"]],
        gate_noise_c=bench.SD,
        spill=z["command_neighbor_ratio"],
        baseline_sha256=m.pc.digest(m.BASE),
    )
    rng = np.random.default_rng(SEED)
    rows = [
        (i * 3 + j, i, port)
        for i in range(BLOCKS)
        for j, port in enumerate(rng.permutation([-1, 0, 1]))
    ]
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(("row_id", "block", "reference_port"))
    writer.writerows(rows)
    schedule = data.getvalue()
    spec["schedule_sha256"] = sha256(schedule.encode()).hexdigest()
    return spec, schedule, np.array(rows)


def prepare(folder):
    spec, schedule, _ = plan()
    folder.mkdir(exist_ok=False)
    (folder / "references.csv").write_text(schedule)
    (folder / "fixture.json").write_text(json.dumps(spec, indent=2) + "\n")
    (folder / "manifest.json").write_text(
        json.dumps(
            {name: m.pc.digest(folder / name) for name in ("references.csv", "fixture.json")},
            indent=2,
        )
        + "\n"
    )


def verify(folder):
    with TemporaryDirectory() as tmp:
        original = Path(tmp) / "plan"
        prepare(original)
        if any(f.read_bytes() != (folder / f.name).read_bytes() for f in original.iterdir()):
            raise ValueError("Modified plan")
    return m.pc.digest(folder / "manifest.json")


def score(raw, spec, rows, manifest, *, synthetic=False):
    n = len(rows)

    def load(key, shape):
        a = raw[key]
        if a.dtype.kind not in "fiu" or a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}")
        return a

    for key in ("fixture_id", "manifest_sha256"):
        if raw[key].shape != () or raw[key].dtype.kind != "U" or not raw[key].item().strip():
            raise ValueError("Missing fixture or manifest ID")
    identity = raw["fixture_id"].item().strip()
    if raw["manifest_sha256"].item() != manifest or synthetic != identity.lower().startswith(
        "synthetic"
    ):
        raise ValueError("Wrong plan or evidence class")
    if not np.array_equal(load("row_id", (n,)), rows[:, 0]) or not np.array_equal(
        load("reference_port", (n,)), rows[:, 2]
    ):
        raise ValueError("Wrong reference sequence")
    if any(load(k, (n,)).any() for k in ("clipped", "dropped")):
        raise ValueError("Clipped or incomplete record")
    dt = spec["dt_s"]
    if not np.isclose(load("dt_s", ()), dt, rtol=1e-10, atol=0) or np.any(
        abs(load("sync_error_s", (n,))) > dt
    ):
        raise ValueError("Timing mismatch")
    q = np.asarray(spec["edge_target_c"])
    # Independent reference scale. No fitting of the load output to the targets.
    refs = load("reference_c", (n, 2))
    active = rows[:, 2] != -1
    if np.any(abs(refs[active] / q - 1) > 0.1) or np.any(refs[~active] != 0):
        raise ValueError("Uncalibrated reference")
    x = load("current_a", (n, 2, 2, BINS)).sum(-1, dtype=float) * dt
    noise = spec["gate_noise_c"]
    calls, ambiguous = bench.measure(x, q, noise)
    desired = rows[:, 2, None] == np.arange(2)
    wrong = int(np.sum((calls & ~desired).any(1)))
    good = (calls == desired).all(1) & ~ambiguous.any(1)
    blank = x[~active]
    spread = blank.std(0, ddof=1)
    # Check both directions and both polarities after paired blank subtraction.
    results = []
    for port in (0, 1):
        selection = rows[:, 2] == port
        response = x[selection] - blank
        gain = response[:, port] / refs[selection]
        cross = response[:, 1 - port]
        gain_error = abs(gain.mean(0) - 1) + 5 * gain.std(0, ddof=1) / np.sqrt(BLOCKS)
        upper = abs(cross.mean(0)) + 5 * cross.std(0, ddof=1) / np.sqrt(BLOCKS)
        results.append(
            dict(
                port=port,
                gain_error=gain_error.tolist(),
                cross_bound_c=upper.tolist(),
                resolved=bool(
                    (gain_error <= 0.1).all()
                    and (upper <= 5 * noise).all()
                    and (gain.std(0) > 0).all()
                ),
            )
        )
    valid_noise = bool(((spread > 0) & (spread <= 1.5 * noise)).all())
    return dict(
        source="simulation" if synthetic else "external/unverified",
        fixture_id=identity,
        physical_validation=False,
        physical_test_ready=False,
        manifest_sha256=manifest,
        noise_check=valid_noise,
        blank_sd_c=spread.tolist(),
        ports=results,
        wrong=wrong,
        ambiguous=int(ambiguous.any(1).sum()),
        correct=int(good.sum()),
        rows=n,
        screen=bool(valid_noise and good.all() and all(r["resolved"] for r in results)),
    )


def fixture_data(spec, rows, manifest, seed, mode):
    if mode not in ("nominal", "spill", "swap", "open", "bridge", "edge_loss", "noisy", "stuck"):
        raise ValueError("Unknown failure")
    rng = np.random.default_rng(seed)
    n = len(rows)
    targets = rows[:, 2, None] == np.arange(2)
    refs = (
        np.asarray(spec["edge_target_c"])
        * (rows[:, 2, None] != -1)
        * rng.uniform(0.99, 1.01, (n, 2))
    )
    response = targets[:, :, None] * refs[:, None, :]
    if mode in ("spill", "bridge"):
        response += response[:, ::-1] * (spec["spill"] if mode == "spill" else 1.0)
    if mode == "swap":
        response = response[:, ::-1]
    if mode == "open":
        response.fill(0)
    if mode == "edge_loss":
        response[:, :, 1] = 0
    noise = spec["gate_noise_c"] * {"noisy": 5.0, "stuck": 0.0}.get(mode, 1.0)
    current = (
        response[:, :, :, None] / BINS + rng.normal(0, noise / np.sqrt(BINS), (n, 2, 2, BINS))
    ) / spec["dt_s"]
    return dict(
        fixture_id=np.asarray("synthetic"),
        manifest_sha256=np.asarray(manifest),
        dt_s=np.asarray(spec["dt_s"]),
        row_id=rows[:, 0],
        reference_port=rows[:, 2],
        reference_c=refs,
        clipped=np.zeros(n),
        dropped=np.zeros(n),
        sync_error_s=np.zeros(n),
        current_a=current,
    )


def analyse(folder, path):
    manifest = verify(folder)
    spec, _, rows = plan()
    with np.load(path, allow_pickle=False) as raw:
        return dict(**score(raw, spec, rows, manifest), raw_sha256=m.pc.digest(path))


def rehearse(folder):
    spec, _, rows = plan()
    manifest = verify(folder)
    results = []
    for seed in (172100, 172200, 172300):
        for mode in ("nominal", "spill", "swap", "open", "bridge", "edge_loss", "noisy", "stuck"):
            raw = fixture_data(spec, rows, manifest, seed, mode)
            row = score(raw, spec, rows, manifest, synthetic=True)
            results.append(dict(seed=seed, mode=mode, **row))
            print(seed, mode, row["screen"], row["wrong"], row["ambiguous"])
    m.temporal.save(
        "isolation17",
        dict(candidate="17", physical_test_ready=False, results=results),
        [
            m.BASE,
            m.FIXTURE,
            Path(__file__),
            Path(bench.__file__),
            Path(bench.c.__file__),
            Path(m.__file__),
            Path(m.duplex.__file__),
            Path(m.pc.__file__),
            folder / "manifest.json",
            folder / "references.csv",
            folder / "fixture.json",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "rehearse", "analyse"])
    parser.add_argument("--kit", type=Path, default=OUT)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        prepare(args.kit)
    elif args.action == "rehearse":
        rehearse(args.kit)
    else:
        if not args.raw:
            parser.error("Analysis requires --raw")
        result = analyse(args.kit, args.raw)
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result["screen"] else 1)
