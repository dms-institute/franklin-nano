"""Offline timing review for an already matched two-port inert fixture record."""

import argparse
import json
import math
from pathlib import Path


def score(events):
    """Use absolute worst-case timestamp error bounds on one shared clock."""
    if not isinstance(events, list) or len(events) != 2:
        raise ValueError("Expected two matched events")
    delays = []
    bounds = []
    for event in events:
        for key in ("reference_us", "call_us", "reference_bound_us", "call_bound_us"):
            x = event.get(key)
            if type(x) not in (int, float) or not math.isfinite(x):
                raise ValueError(f"Invalid {key}")
            if key.endswith("bound_us") and x < 0:
                raise ValueError("Negative error bound")
        delays.append(event["call_us"] - event["reference_us"])
        bounds.append(event["call_bound_us"] + event["reference_bound_us"])
    a, b = events
    if {a.get("port"), b.get("port")} != {"A", "B"}:
        raise ValueError("Expected both ports")
    if not a.get("clock_id", "").strip() or a["clock_id"] != b.get("clock_id"):
        raise ValueError("Shared clock required")
    intervals = [(d - u, d + u) for d, u in zip(delays, bounds, strict=True)]
    margin = min(
        b[k + "_us"] - a[k + "_us"] - a[k + "_bound_us"] - b[k + "_bound_us"]
        for k in ("reference", "call")
    )
    gap = abs(delays[1] - delays[0]) + sum(bounds)
    if not all(math.isfinite(x) for x in (gap, margin, *intervals[0], *intervals[1])):
        raise ValueError("Timing arithmetic overflow")
    return dict(
        delay_intervals_us=intervals,
        minimum_order_margin_us=margin,
        maximum_gap_error_us=gap,
        timing_within_bounds={
            str(limit): margin > 0
            and gap <= 25
            and all(lo >= 0 and hi <= limit for lo, hi in intervals)
            for limit in (25, 50)
        },
        physical_test_ready=False,
        physical_validation=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.record.read_text()))
    print(json.dumps(result, indent=2))
    return int(not result["timing_within_bounds"]["25"])


if __name__ == "__main__":
    raise SystemExit(main())
