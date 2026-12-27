"""Audit one dual-camera 100 ms timing export. Integer nanoseconds, no hardware access."""

import argparse
import csv
import json
from pathlib import Path

HEADER = ["clock_id", "trigger", "reference_ns", "bound_ns"] + [
    f"{field}_{view}"
    for view in "AB"
    for field in ("frame", "trigger", "end_ns", "delivery_ns", "clipped")
]


def review(rows):
    count = 0
    errors = {}
    starts = {}
    last = {}
    peak_skew = peak_latency = drift = 0
    missing = 0

    def check(ok, key):
        if not ok:
            errors[key] = errors.get(key, 0) + 1

    for i, row in enumerate(rows):
        if None in row or None in row.values() or not row["clock_id"].strip():
            raise ValueError("Incomplete timing row")
        if not i:
            clock = row["clock_id"]
            trigger = int(row["trigger"])
            origin = int(row["reference_ns"])
        check(row["clock_id"] == clock, "clock_change")
        check(int(row["trigger"]) == trigger + i, "trigger_sequence")
        ref = int(row["reference_ns"])
        u = int(row["bound_ns"])
        if u < 0:
            raise ValueError("Negative timestamp bound")
        check(u <= 1000, "timestamp_bound")
        check(
            abs(ref - origin - i * 10000) <= u + int(starts.setdefault("bound", u)),
            "reference_drift",
        )
        for view in "AB":
            frame = int(row[f"frame_{view}"])
            check(frame == starts.setdefault(view, frame) + i, "frame_sequence")
            check(int(row[f"trigger_{view}"]) == int(row["trigger"]), "unmatched_trigger")
            check(row[f"clipped_{view}"] == "0", "clipped")
            end = int(row[f"end_ns_{view}"])
            check(view not in last or end > last[view], "clock_reset")
            last[view] = end
            # Reference marks the intended end of exposure, on the same clock.
            drift = max(drift, abs(end - ref))
            check(abs(end - ref) <= 2 * u, "exposure_alignment")
            value = row[f"delivery_ns_{view}"]
            if not value:
                missing += 1
                continue
            delay = int(value) - end
            peak_latency = max(peak_latency, delay + 2 * u)
            check(delay >= 2 * u and delay + 2 * u <= 5000, "delivery_window")
        peak_skew = max(peak_skew, abs(last["A"] - last["B"]) + 2 * u)
        count += 1
    check(count == 10000, "block_length")
    return dict(
        frames_per_view=count,
        errors=errors,
        missing_deliveries=missing,
        peak_skew_bound_ns=peak_skew if count else None,
        peak_exposure_offset_ns=drift if count else None,
        peak_delivery_bound_ns=peak_latency if count and not missing else None,
        timing_screen=not errors and not missing,
        physical_test_ready=False,
        physical_validation=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    try:
        with args.capture.open(newline="", encoding="utf-8") as stream:
            rows = csv.DictReader(stream, strict=True)
            if rows.fieldnames != HEADER:
                raise ValueError("Expected " + ",".join(HEADER))
            result = review(rows)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(not result["timing_screen"])


if __name__ == "__main__":
    raise SystemExit(main())
