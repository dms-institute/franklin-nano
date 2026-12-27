"""Fixed-size four-recording check for a stationary, nonliving article."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import fixture16 as f
from . import joint16 as j
from . import matched as m

COUNT = 4


def pool(records, blocks):
    """Equal-size groups. Retain within- and between-recording variation."""
    if len(records) != COUNT or blocks < 2 or len({r["article_id"] for r in records}) != 1:
        raise ValueError("Require four recordings of the same article")
    sources = {r["source"] for r in records}
    if len(sources) != 1 or not sources.issubset({"simulation", "external/unverified"}):
        raise ValueError("Mixed evidence")
    if "external/unverified" in sources:
        for key in ("raw_sha256", "dummy_sha256", "trace_digest"):
            if len({r[key] for r in records}) != COUNT:
                raise ValueError("Repeated capture or reference")
        if len({r["manifest_sha256"] for r in records}) != 1:
            raise ValueError("Inconsistent plans")
    checks = []
    for cmd in (0, 1):
        mean = np.array([r["late"][cmd]["mean_e"] for r in records])
        se = np.array([r["late"][cmd]["sem_e"] for r in records])
        if not np.isfinite([mean, se]).all() or np.any(se < 0):
            raise ValueError("Invalid session summary")
        ss = blocks * ((blocks - 1) * np.sum(se**2) + np.sum((mean - mean.mean()) ** 2))
        n = blocks * COUNT
        sem = float(np.sqrt(ss / (n * (n - 1))))
        checks.append(
            dict(
                command=cmd,
                mean_e=float(mean.mean()),
                sem_e=sem,
                resolved=bool(np.all(mean > 0) and sem > 0 and mean.mean() > 5 * sem),
            )
        )
    return dict(
        source=records[0]["source"],
        article_id=records[0]["article_id"],
        physical_validation=False,
        physical_test_ready=False,
        blocks_per_capture=blocks,
        pooled=checks,
        joint_screen=all(r["fixture_screen"] for r in records)
        and all(x["resolved"] for x in checks),
    )


def analyse(folder, paths):
    from hashlib import sha256

    if len(paths) != COUNT:
        raise ValueError("Exactly four raw/reference pairs required")
    records = []
    for path, dummy in paths:
        r = j.analyse(folder, path, dummy)
        with np.load(path, allow_pickle=False) as raw:
            # Also reject a repeated delayed trace in a repacked archive.
            r["trace_digest"] = sha256(raw["delayed_e"].astype("<f8").tobytes()).hexdigest()
        records.append(r)
    report = pool(records, f.fixture()[0].values["trials"])
    return dict(**report, records=records)


def rehearse():
    manifest = f.verify(f.KIT)
    b, t, z, spec = f.fixture()
    rows = []
    for root in (165000, 165100, 165200):
        conditions = [(1.0, False), (1 / 16, False), (1 / 16, True)]
        groups = [[] for _ in conditions]
        for repeat in range(COUNT):
            seed = root + 10 * repeat
            # Carry prior read-only decay into both branches. Independent dark starts.
            elapsed = spec["article_read_s"] * repeat
            survival = float(
                np.exp(
                    -elapsed * b.values["reporter_bleach_yield"] * z["absorptions_per_reporter_s"]
                )
            )
            aged = dict(
                z,
                direct_e=[v * survival for v in z["direct_e"]],
                memory_input_per_bin=z["memory_input_per_bin"] * survival,
            )
            with TemporaryDirectory() as tmp:
                dummy = Path(tmp) / "reference.csv"
                raw, pairs = f.simulate(b, t, aged, spec, seed)
                m.write_dummy(dummy, pairs)
                front = f.score(raw, dummy, b, t, spec, synthetic=True)
                for i, (factor, empty) in enumerate(conditions):
                    raw.update(j.simulate_tail(b, t, aged, spec, seed + i + 1, factor, empty=empty))
                    late = j.delayed(raw, b, t, spec)
                    groups[i].append(
                        dict(
                            seed=seed,
                            tail_seed=seed + i + 1,
                            survival=survival,
                            article_id=front["article_id"],
                            source=front["source"],
                            fixture_screen=front["fixture_screen"],
                            late=late,
                        )
                    )
                del raw
        for (factor, empty), records in zip(conditions, groups, strict=True):
            summary = pool(records, b.values["trials"])
            rows.append(
                dict(root=root, background_fraction=factor, empty=empty, records=records, **summary)
            )
            print(
                root,
                factor,
                empty,
                summary["joint_screen"],
                [round(v["mean_e"] / v["sem_e"], 2) for v in summary["pooled"]],
                flush=True,
            )
    m.temporal.save(
        "repeat16",
        dict(
            candidate="16",
            results=rows,
            manifest_sha256=manifest,
            assumed_gate_sd_c=2e-17,
            read_s=COUNT * spec["article_read_s"],
            physical_test_ready=False,
        ),
        [
            Path(__file__),
            Path(j.__file__),
            Path(f.__file__),
            Path(m.__file__),
            m.BASE,
            m.FIXTURE,
            f.KIT / "manifest.json",
            *[Path(x.__file__) for x in (m.pc, m.duplex, m.afterglow, m.temporal, m.guarded)],
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["rehearse", "analyse"])
    parser.add_argument("--kit", type=Path, default=f.KIT)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", metavar=("RAW", "DUMMY"))
    args = parser.parse_args()
    if args.action == "rehearse":
        rehearse()
    else:
        if not args.pair or len(args.pair) != COUNT:
            parser.error("Use four --pair RAW DUMMY arguments")
        result = analyse(args.kit, args.pair)
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result["joint_screen"] else 1)
