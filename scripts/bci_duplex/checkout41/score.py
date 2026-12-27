"""Offline digital checkout. Uses only NumPy and the Python standard library."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = np.dtype(
    [("row", "<u4"), ("frame", "<u4"), ("mask", "<u4"), ("fault", "<u4"), ("ns", "<u8")]
)
SHAPE = (328, 1600)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(raw):
    if raw.shape != SHAPE or raw.dtype != FORMAT:
        raise ValueError("Invalid result layout")
    if (raw["row"] != np.arange(SHAPE[0])[:, None]).any() or (
        raw["frame"] != np.arange(SHAPE[1])
    ).any():
        raise ValueError("Lost or permuted frames")
    if raw["fault"].any() or (raw["mask"] > 3).any() or (raw["ns"] > 10**9).any():
        raise ValueError("Faulted frame, unsupported mask or duration")


def queue(cost):
    """Serial completion time relative to each row's first exposure end."""
    arrivals = np.arange(cost.shape[1]) * 10000
    total = cost.astype(np.int64).cumsum(axis=1)
    return total + np.maximum.accumulate(arrivals - (total - cost.astype(np.int64)), axis=1)


def score(raw, ref, *, external=False, release_floor=False):
    verify(raw)
    arrival = np.arange(SHAPE[1]) * 10000
    done = raw["ns"].astype(np.int64) if external else queue(raw["ns"])
    if (done < arrival).any() or (np.diff(done, axis=1) < 0).any():
        raise ValueError("Noncausal or reordered completion clock")
    if release_floor:
        if external:
            raise ValueError("External timestamps must remain unmodified")
        done = np.maximum(done, arrival + 5000)
    latency = done - arrival
    if len(ref["rows"]) != len(raw):
        raise ValueError("Incomplete reference")
    clean = active = control = mismatch = failed_controls = 0
    failures = []
    early = late = gap_only = 0
    for i, row in enumerate(ref["rows"]):
        mask = raw["mask"][i]
        actual = [np.flatnonzero(mask & (1 << j)).tolist() for j in (0, 1)]
        expected = np.zeros(len(mask), dtype=np.uint32)
        for j, indices in enumerate(row["expected_frames"]):
            expected[indices] |= 1 << j
        mismatch += int(np.count_nonzero(expected != mask))
        calls = [(done[i, ids] + row["phase_ns"]).tolist() for ids in actual]
        truth = row["truth_ns"]
        ok = all(
            len(xs) == len(ys) and all(0 <= x - y <= 50000 for x, y in zip(xs, ys, strict=True))
            for xs, ys in zip(calls, truth, strict=True)
        )
        for xs, ys in zip(calls, truth, strict=True):
            if len(xs) == len(ys) == 1:
                early += int(xs[0] < ys[0])
                late += int(xs[0] > ys[0] + 50000)
        if row["group"] == "close" and ok:
            site = row["site"]
            gap = calls[1 - site][0] - calls[site][0]
            ok = 25000 <= gap <= 75000
            gap_only += int(not ok)
        if row["group"] in ("flat", "quiet"):
            control += 1
            failed_controls += int(not ok)
        else:
            active += 1
            clean += int(ok)
        if not ok:
            failures.append(dict(row=i, group=row["group"], calls_ns=calls))
    return dict(
        source="external/unverified" if external else "host timing on simulated inputs",
        physical_test_ready=False,
        physical_validation=False,
        frames=raw.size,
        mismatched_frames=mismatch,
        active=active,
        clean_active=clean,
        controls=control,
        failed_controls=failed_controls,
        latency_ns_p50_p99_max=np.percentile(latency, [50, 99, 100]).tolist(),
        frames_over_5us=int((latency > 5000).sum()),
        early_calls=early,
        late_calls=late,
        gap_only=gap_only,
        failures=failures,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("--external", type=Path, help="Independent capture manifest")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ref = json.loads(Path("reference.json").read_text())
    if digest(Path("fixture.bin")) != ref["fixture_sha256"]:
        raise ValueError("Input digest mismatch")
    content = args.result.read_bytes()
    result_hash = hashlib.sha256(content).hexdigest()
    raw = np.frombuffer(content, dtype=FORMAT).reshape(SHAPE)
    if args.external:
        manifest = json.loads(args.external.read_text())
        if (
            manifest["fixture_sha256"] != ref["fixture_sha256"]
            or manifest["result_sha256"] != result_hash
            or manifest["clock"] != "elapsed_ns"
            or not isinstance(manifest["receiver_id"], str)
            or not manifest["receiver_id"].strip()
        ):
            raise ValueError("Invalid capture provenance")
    report = score(raw, ref, external=bool(args.external))
    if not args.external:
        floor = score(raw, ref, release_floor=True)
        report["simulated_5us_floor"] = {
            key: floor[key]
            for key in ("clean_active", "early_calls", "late_calls", "gap_only", "failed_controls")
        }
    report.update(result_sha256=result_hash, fixture_sha256=ref["fixture_sha256"])
    if args.external:
        report["receiver_id"] = manifest["receiver_id"]
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print({k: v for k, v in report.items() if k != "failures"})
    return int(bool(report["mismatched_frames"] or report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
