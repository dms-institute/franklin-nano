"""Review two-port inert fixture exports offline. No instrument access."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .timing50 import score

PORTS = "AB"
ORDERS = ("quiet", "AB", "BA")
COMMANDS = ("off", "A", "B")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), "Invalid numeric value")
    return x


def review(data):
    clock = data["clock_id"]
    require(isinstance(clock, str) and clock.strip(), "Missing clock")
    ids = data["article_ids"]
    require(
        set(ids) == set(PORTS)
        and all(isinstance(v, str) and v.strip() == v and v for v in ids.values())
        and ids["A"] != ids["B"],
        "Distinct article IDs required",
    )
    u = number(data["timestamp_bound_us"])
    v = number(data["monitor_bound_v"])
    require(min(u, v) >= 0, "Negative uncertainty")
    rows = {}
    for row in data["records"]:
        key = order, cmd = row["order"], row["command"]
        require(
            order in ORDERS and cmd in COMMANDS and key not in rows,
            "Unexpected or duplicate condition",
        )
        require(row["clock_id"] == clock and row["article_ids"] == ids, "Clock or article changed")
        require(row["clipped"] is False and row["dropped"] is False, "Invalid capture")
        require(number(row["duration_us"]) == 100000, "Expected 100 ms block")
        for field in ("references_us", "calls_us", "article_v", "dummy_v"):
            require(set(row[field]) == set(PORTS), "Missing port")
        for p in PORTS:
            calls = row["calls_us"][p]
            require(
                isinstance(calls, list) and all(0 <= number(t) < 100000 for t in calls),
                "Invalid calls",
            )
            ref = row["references_us"][p]
            if order == "quiet":
                require(ref is None, "Unexpected quiet reference")
            else:
                require(0 <= number(ref) < 100000, "Invalid reference")
            for field in ("article_v", "dummy_v"):
                number(row[field][p])
        if order != "quiet":
            refs = row["references_us"]
            require(
                math.isclose(refs[order[1]] - refs[order[0]], 50, rel_tol=0, abs_tol=1e-8),
                "Wrong reference order or spacing",
            )
        rows[key] = row
    require(len(rows) == 9, "Incomplete control matrix")
    pairs = {}
    outputs = {}
    quiet = {}
    for (order, cmd), row in rows.items():
        calls = row["calls_us"]
        label = order + "_" + cmd
        if order == "quiet":
            quiet[cmd] = {p: len(calls[p]) for p in PORTS}
        else:
            counts = {p: len(calls[p]) for p in PORTS}
            timing = None
            if all(n == 1 for n in counts.values()):
                timing = score(
                    [
                        dict(
                            port=p,
                            clock_id=clock,
                            reference_us=row["references_us"][p],
                            call_us=calls[p][0],
                            reference_bound_us=u,
                            call_bound_us=u,
                        )
                        for p in order
                    ]
                )
            pairs[label] = dict(counts=counts, timing=timing)
        if cmd == "off":
            continue
        off = rows[order, "off"]
        intervals = {}
        for p in PORTS:
            delta = number(
                (row["article_v"][p] - off["article_v"][p])
                - (row["dummy_v"][p] - off["dummy_v"][p])
            )
            intervals[p] = [number(delta - 4 * v), number(delta + 4 * v)]
        lo, hi = intervals[cmd]
        other_lo, other_hi = intervals["B" if cmd == "A" else "A"]
        outputs[label] = dict(
            neighbor_excludes_zero=other_lo > 0 or other_hi < 0,
            addressed=cmd,
            intervals_v=intervals,
            addressed_excludes_zero=lo > 0 or hi < 0,
        )
    return dict(
        article_ids=ids,
        clock_id=clock,
        pairs=pairs,
        quiet_calls=quiet,
        monitor=outputs,
        clean_pairs_25us=sum(
            bool(p["timing"] and p["timing"]["timing_within_bounds"]["25"]) for p in pairs.values()
        ),
        physical_test_ready=False,
        physical_validation=False,
        decision="hold",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    content = args.capture.read_bytes()
    try:
        report = review(json.loads(content))
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    report["input_sha256"] = hashlib.sha256(content).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(
        report["clean_pairs_25us"] != 6
        or any(sum(q.values()) for q in report["quiet_calls"].values())
        or any(r["neighbor_excludes_zero"] for r in report["monitor"].values())
        or not all(r["addressed_excludes_zero"] for r in report["monitor"].values())
    )


if __name__ == "__main__":
    raise SystemExit(main())
