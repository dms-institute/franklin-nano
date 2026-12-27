"""Score independent digital receiver captures against the frozen C41 fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import readiness42 as audit

host = audit.host
REFERENCE = "da2f1029e206c2066e532e92bdb4dc68ce3996837c5a0fd254709a4f86fe6cee"


def inspect_capture(result, manifest):
    labels = (audit.kit / "reference.json").read_bytes()
    if hashlib.sha256(labels).hexdigest() != REFERENCE:
        raise ValueError("Changed reference")
    ref = json.loads(labels)
    fixture = ref["fixture_sha256"]
    if host.digest(audit.kit / "fixture.bin") != fixture:
        raise ValueError("Changed fixture")
    meta = manifest.read_bytes()
    info = json.loads(meta)
    if result.stat().st_size != host.FORMAT.itemsize * int(np.prod(host.SHAPE)):
        raise ValueError("Invalid capture length")
    content = result.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if (
        info.get("clock") != "elapsed_ns"
        or info.get("fixture_sha256") != fixture
        or info.get("result_sha256") != digest
        or not isinstance(info.get("receiver_id"), str)
        or not info["receiver_id"].strip()
    ):
        raise ValueError("Invalid capture provenance")
    raw = np.frombuffer(content, dtype=host.FORMAT).reshape(host.SHAPE)
    legacy = host.score(raw, ref, external=True)
    failures = []

    def rows():
        for i, row in enumerate(ref["rows"]):
            phase = row["phase_ns"]
            truth = [[v * 1e-9 for v in port] for port in row["truth_ns"]]
            calls, ends = [], []
            for j in range(2):
                frames = np.flatnonzero(raw["mask"][i] & (1 << j))
                calls.append(((raw["ns"][i, frames].astype(np.int64) + phase) * 1e-9).tolist())
                ends.append(((frames * 10000 + phase) * 1e-9).tolist())
            delivery = audit.score(truth, calls)
            estimate = audit.score(truth, ends, 20e-6)
            if not delivery["clean"] or not estimate["clean"]:
                failures.append(
                    dict(row=i, group=row["group"], delivery=delivery, estimate=estimate)
                )
            yield row["group"], truth, calls, ends

    summary = audit.summarize(rows())
    return dict(
        source="unverified digital capture on synthetic inputs",
        physical_validation=False,
        physical_test_ready=False,
        receiver_id=info["receiver_id"],
        result_sha256=digest,
        fixture_sha256=fixture,
        reference_sha256=REFERENCE,
        manifest_sha256=hashlib.sha256(meta).hexdigest(),
        legacy41=legacy,
        timing42=summary,
        failed_rows=failures,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("--external", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    report = inspect_capture(args.result, args.external)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    legacy = report["legacy41"]
    return int(bool(report["failed_rows"] or legacy["failures"] or legacy["mismatched_frames"]))


if __name__ == "__main__":
    raise SystemExit(main())
