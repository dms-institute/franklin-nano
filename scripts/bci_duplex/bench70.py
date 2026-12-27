"""End-to-end revision-anchored offline bench acceptance gate (Candidate 70).

Combines the packet69 preflight dossier validator with stricter timing67 paired
delivery-gap scoring, quiet68 multi-block 100 ms Clopper-Pearson false-call
bounds, and independent stimulation output-monitor selectivity.

Physical validation remains False until a real physical acquisition and verified
dossier pass every gate.
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from pathlib import Path

from franklin_nano.simulation.optical_link import bench_gate as bg
from franklin_nano.simulation.optical_link import review_packet as rp

from . import packet69 as p69
from .readout64 import r, s


def _make_synthetic_run_data(quiet_blocks_per_cond: int = 512) -> dict:
    """Build a synthetic acquisition payload purely for validator self-testing."""
    paired = []
    for order in ("AB", "BA"):
        first, second = order[0], order[1]
        for idx in range(10):
            t0 = 0.005 + idx * 0.001
            refs = {first: t0, second: t0 + 50e-6}
            calls = {first: [t0 + 12e-6], second: [t0 + 63e-6]}
            paired.append(
                dict(
                    order=order,
                    command="off",
                    references_s=refs,
                    calls_s=calls,
                    clipped=False,
                    dropped=False,
                )
            )
    quiet = [
        dict(
            command=cond,
            duration_s=0.1,
            calls_s={"A": [], "B": []},
            clipped=False,
            dropped=False,
        )
        for cond in bg.QUIET_CONDITIONS
        for _ in range(quiet_blocks_per_cond)
    ]
    outputs = [
        dict(
            command="A",
            article_v={"A": 0.025, "B": 0.001},
            article_off_v={"A": 0.001, "B": 0.001},
            dummy_v={"A": 0.002, "B": 0.001},
            dummy_off_v={"A": 0.001, "B": 0.001},
        ),
        dict(
            command="B",
            article_v={"A": 0.001, "B": 0.025},
            article_off_v={"A": 0.001, "B": 0.001},
            dummy_v={"A": 0.001, "B": 0.002},
            dummy_off_v={"A": 0.001, "B": 0.001},
        ),
    ]
    return dict(
        source="synthetic_self_test",
        timestamp_bound_s=1e-6,
        monitor_bound_v=0.001,
        paired_trials=paired,
        quiet_blocks=quiet,
        output_monitor=outputs,
    )


def run_self_checks(spec: rp.PacketSpec, archived: set[str]) -> dict:
    """Exercise all positive and negative acceptance gates without writing fake evidence."""
    good_run = _make_synthetic_run_data(512)
    blank_res = bg.evaluate_bench_run(
        manifest_path=p69.PACKET_DIR / "manifest.template.json",
        spec=spec,
        archived_digests=archived,
        run_data=good_run,
    )
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        valid_manifest = p69._make_valid_synthetic_dossier(tmp, spec)

        # 1. Complete synthetic run passes all 4 gates, physical_validation stays False.
        pass_res = bg.evaluate_bench_run(
            manifest_path=valid_manifest,
            spec=spec,
            archived_digests=archived,
            run_data=good_run,
        )

        # 2. Single-block quiet test (N=1 per condition) fails the <= 1% upper-bound screen.
        short_quiet = _make_synthetic_run_data(1)
        short_res = bg.evaluate_bench_run(
            manifest_path=valid_manifest,
            spec=spec,
            archived_digests=archived,
            run_data=short_quiet,
        )

        # 3. Delivery gap outside 25-75 us (individual delays <= 25 us, gap = 20 us) fails.
        bad_gap = copy.deepcopy(good_run)
        for row in bad_gap["paired_trials"]:
            first, second = row["order"][0], row["order"][1]
            t0 = row["references_s"][first]
            # First call late (+22 us), second call early (+2 us) => gap = 30 us - 10 us = 20 us.
            row["calls_s"][first] = [t0 + 22e-6]
            row["calls_s"][second] = [t0 + 42e-6]
        gap_res = bg.evaluate_bench_run(
            manifest_path=valid_manifest,
            spec=spec,
            archived_digests=archived,
            run_data=bad_gap,
        )

        # 4. Non-zero neighbor stimulation crosstalk fails selectivity gate.
        bad_out = copy.deepcopy(good_run)
        bad_out["output_monitor"][0]["article_v"]["B"] = 0.015
        out_res = bg.evaluate_bench_run(
            manifest_path=valid_manifest,
            spec=spec,
            archived_digests=archived,
            run_data=bad_out,
        )

    checks = dict(
        blank_dossier_blocks_run=(
            not blank_res["all_acceptance_gates_passed"]
            and not blank_res["gates"]["dossier_ready"]
        ),
        single_quiet_block_rejected=(
            not short_res["all_acceptance_gates_passed"]
            and not short_res["gates"]["quiet_100ms_pass"]
        ),
        delivery_gap_out_of_window_rejected=(
            not gap_res["all_acceptance_gates_passed"]
            and not gap_res["gates"]["paired_timing_pass"]
        ),
        neighbor_crosstalk_rejected=(
            not out_res["all_acceptance_gates_passed"]
            and not out_res["gates"]["output_selectivity_pass"]
        ),
        synthetic_run_passes_gates_without_physical_validation=(
            pass_res["all_acceptance_gates_passed"] is True
            and pass_res["physical_validation"] is False
        ),
    )
    return dict(
        checks=checks,
        all_self_checks_passed=all(checks.values()),
        single_block_upper_prob=short_res["quiet"]["conditions"]["off"]["A"]["upper_probability"],
        full_512_block_upper_prob=pass_res["quiet"]["conditions"]["off"]["A"]["upper_probability"],
    )


def run() -> int:
    s.c.r.audit(r.root / "packet69.json")
    spec, meta = p69.build_spec()
    archived = p69.archived_digests()
    selftest = run_self_checks(spec, archived)
    report = dict(
        source="Revision-anchored offline bench acceptance gate self-test",
        physical_validation=False,
        physical_test_ready=False,
        packet_anchor=str(r.root / "packet69.json"),
        benchmark_context=meta,
        self_checks=selftest,
    )
    s.r.m.temporal.save(
        "bench70",
        report,
        [
            Path(__file__),
            Path(bg.__file__),
            Path(rp.__file__),
            Path(p69.__file__),
            r.root / "packet69.json",
            *[r.root / name for name in p69.ANCHOR_FILES],
        ],
    )
    passed = sum(selftest["checks"].values())
    total = len(selftest["checks"])
    print(
        f"bench70: {passed}/{total} acceptance-gate self-checks passed "
        "(physical_test_ready=False)"
    )
    return 0 if selftest["all_self_checks_passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None, help="Dossier manifest.json")
    parser.add_argument("--run", type=Path, default=None, help="Acquisition export JSON")
    args = parser.parse_args()
    if args.manifest is None and args.run is None:
        return run()
    if args.manifest is None or args.run is None:
        parser.error("Provide both --manifest and --run, or neither to run self-checks")
    spec, _ = p69.build_spec()
    run_data = json.loads(args.run.read_bytes())
    result = bg.evaluate_bench_run(
        manifest_path=args.manifest,
        spec=spec,
        archived_digests=p69.archived_digests(),
        run_data=run_data,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["all_acceptance_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
