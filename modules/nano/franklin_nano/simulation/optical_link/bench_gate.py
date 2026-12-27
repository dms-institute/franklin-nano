"""Revision-anchored offline bench acceptance gate for two-site optical BCI runs.

Couples:
1. Pre-run dossier identity and 200 nm / 80-20 split validation (`review_packet`),
2. Stricter paired delivery-gap scoring (25-75 us including timestamp uncertainty),
3. Multi-block 100 ms quiet false-call control screen (Bonferroni Clopper-Pearson <= 1%),
4. Independent stimulation output-monitor selectivity (addressed != 0, neighbor ~ 0).

Synthetic self-tests never set physical_validation=True.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from scipy.stats import beta

from . import review_packet as rp

PORTS: tuple[str, str] = ("A", "B")
QUIET_CONDITIONS: tuple[str, ...] = ("off", "A", "B")
PAIR_ORDERS: tuple[str, str] = ("AB", "BA")


def _finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def clopper_pearson_upper(
    failures: int, total: int, *, alpha: float = 0.05, checks: int = 6
) -> float:
    """One-sided Bonferroni-adjusted Clopper-Pearson upper confidence bound."""
    if not isinstance(failures, int) or not isinstance(total, int):
        raise ValueError("failures and total must be integers")
    if not 0 <= failures <= total or total < 1:
        raise ValueError("Invalid failure/total block count")
    if not (_finite(alpha) and 0.0 < float(alpha) < 1.0) or checks < 1:
        raise ValueError("Invalid alpha or check count")
    if failures == total:
        return 1.0
    return float(beta.ppf(1.0 - float(alpha) / checks, failures + 1, total - failures))


def score_paired_trials(
    trials: list[dict[str, Any]],
    *,
    timestamp_bound_s: float,
    max_delay_s: float = 25e-6,
    gap_bounds_s: tuple[float, float] = (25e-6, 75e-6),
    min_pass_rate: float = 0.85,
) -> dict[str, Any]:
    """Score paired AB/BA trials with individual latency and strict delivery-gap bounds."""
    if not _finite(timestamp_bound_s) or float(timestamp_bound_s) < 0.0:
        raise ValueError("timestamp_bound_s must be finite and nonnegative")
    if not isinstance(trials, list) or not trials:
        return dict(passed=False, total=0, accepted=0, pass_rate=0.0, errors=["No paired trials"])

    u = float(timestamp_bound_s)
    gap_lo, gap_hi = float(gap_bounds_s[0]), float(gap_bounds_s[1])
    errors: list[str] = []
    accepted = 0
    invalid = 0
    delays_s: list[float] = []
    gaps_s: list[float] = []

    for idx, row in enumerate(trials):
        order = row.get("order")
        if order not in PAIR_ORDERS:
            errors.append(f"Trial {idx}: invalid order {order!r}")
            invalid += 1
            continue
        if row.get("clipped") is not False or row.get("dropped") is not False:
            invalid += 1
            continue
        refs = row.get("references_s", {})
        calls = row.get("calls_s", {})
        if set(refs) != set(PORTS) or set(calls) != set(PORTS):
            errors.append(f"Trial {idx}: missing port in references_s or calls_s")
            invalid += 1
            continue
        first, second = order[0], order[1]
        if not (_finite(refs[first]) and _finite(refs[second])):
            invalid += 1
            continue
        ref_gap = float(refs[second]) - float(refs[first])
        if abs(ref_gap - 50e-6) > 1e-9:
            errors.append(f"Trial {idx}: reference spacing {ref_gap:.3e} s != 50 us")
            invalid += 1
            continue
        c1, c2 = calls[first], calls[second]
        if (
            not isinstance(c1, list)
            or not isinstance(c2, list)
            or len(c1) != 1
            or len(c2) != 1
            or not (_finite(c1[0]) and _finite(c2[0]))
        ):
            continue
        d1 = float(c1[0]) - float(refs[first])
        d2 = float(c2[0]) - float(refs[second])
        gap = float(c2[0]) - float(c1[0])
        delays_s.extend((d1, d2))
        gaps_s.append(gap)
        delay_ok = (
            d1 >= 0.0
            and d2 >= 0.0
            and d1 + 2.0 * u <= max_delay_s + 1e-12
            and d2 + 2.0 * u <= max_delay_s + 1e-12
        )
        gap_ok = (gap - 2.0 * u >= gap_lo - 1e-12) and (gap + 2.0 * u <= gap_hi + 1e-12)
        if delay_ok and gap_ok:
            accepted += 1

    total = len(trials)
    rate = accepted / total
    if invalid:
        errors.append(f"{invalid} paired trial(s) clipped, dropped, or malformed")
    if rate < min_pass_rate:
        errors.append(f"Paired pass rate {rate:.4f} < required {min_pass_rate:.4f}")
    return dict(
        passed=not errors,
        total=total,
        accepted=accepted,
        invalid=invalid,
        pass_rate=rate,
        max_delay_s=max(delays_s) if delays_s else None,
        min_gap_s=min(gaps_s) if gaps_s else None,
        max_gap_s=max(gaps_s) if gaps_s else None,
        errors=errors,
    )


def score_quiet_blocks(
    blocks: list[dict[str, Any]],
    *,
    expected_duration_s: float = 0.1,
    max_upper_prob: float = 0.01,
) -> dict[str, Any]:
    """Score multi-block 100 ms quiet controls with 6-way Bonferroni Clopper-Pearson limit."""
    if not isinstance(blocks, list) or not blocks:
        return dict(passed=False, errors=["No quiet control blocks provided"], conditions={})

    counts: dict[str, dict[str, list[int]]] = {
        cond: {p: [0, 0] for p in PORTS} for cond in QUIET_CONDITIONS
    }
    errors: list[str] = []
    for idx, row in enumerate(blocks):
        cond = row.get("command")
        if cond not in QUIET_CONDITIONS:
            errors.append(f"Quiet block {idx}: invalid command {cond!r}")
            continue
        if row.get("clipped") is not False or row.get("dropped") is not False:
            errors.append(f"Quiet block {idx}: clipped or dropped capture")
            continue
        dur = row.get("duration_s")
        if not _finite(dur) or abs(float(dur) - expected_duration_s) > 1e-9:
            errors.append(f"Quiet block {idx}: duration {dur} != {expected_duration_s}")
            continue
        calls = row.get("calls_s", {})
        if set(calls) != set(PORTS):
            errors.append(f"Quiet block {idx}: missing port")
            continue
        for p in PORTS:
            port_calls = calls[p]
            if not isinstance(port_calls, list) or not all(
                _finite(t) and 0.0 <= float(t) < expected_duration_s for t in port_calls
            ):
                errors.append(f"Quiet block {idx}: invalid call timestamps on port {p}")
                continue
            counts[cond][p][1] += 1
            if port_calls:
                counts[cond][p][0] += 1

    summary: dict[str, Any] = {}
    for cond in QUIET_CONDITIONS:
        summary[cond] = {}
        for p in PORTS:
            failed, total = counts[cond][p]
            if total < 1:
                errors.append(f"Quiet condition {cond!r} port {p}: zero valid blocks")
                ub = 1.0
            else:
                ub = clopper_pearson_upper(failed, total, alpha=0.05, checks=6)
                if ub > max_upper_prob:
                    errors.append(
                        f"Quiet condition {cond!r} port {p}: upper bound {ub:.4f} > "
                        f"{max_upper_prob:.4f} ({failed}/{total})"
                    )
            summary[cond][p] = dict(failed_blocks=failed, total_blocks=total, upper_probability=ub)
    return dict(passed=not errors, conditions=summary, errors=errors)


def score_output_selectivity(
    outputs: list[dict[str, Any]],
    *,
    monitor_bound_v: float,
) -> dict[str, Any]:
    """Verify independent stimulation monitor shows addressed != 0 and neighbor ~ 0."""
    if not _finite(monitor_bound_v) or float(monitor_bound_v) < 0.0:
        raise ValueError("monitor_bound_v must be finite and nonnegative")
    if not isinstance(outputs, list) or not outputs:
        return dict(passed=False, errors=["No stimulation output-monitor records"], checks={})

    v_u = float(monitor_bound_v)
    errors: list[str] = []
    by_cmd: dict[str, Any] = {}
    seen_cmds: set[str] = set()
    for row in outputs:
        cmd = row.get("command")
        if cmd not in PORTS:
            errors.append(f"Invalid output command {cmd!r}")
            continue
        seen_cmds.add(cmd)
        other = "B" if cmd == "A" else "A"
        deltas: dict[str, float] = {}
        intervals: dict[str, list[float]] = {}
        ok_row = True
        for p in PORTS:
            vals = [
                row.get(k, {}).get(p)
                for k in ("article_v", "article_off_v", "dummy_v", "dummy_off_v")
            ]
            if not all(_finite(x) for x in vals):
                errors.append(f"Command {cmd} port {p}: non-finite monitor reading")
                ok_row = False
                continue
            art, art_off, dum, dum_off = (float(x) for x in vals)
            delta = (art - art_off) - (dum - dum_off)
            deltas[p] = delta
            intervals[p] = [delta - 4.0 * v_u, delta + 4.0 * v_u]
        if not ok_row:
            continue
        addr_lo, addr_hi = intervals[cmd]
        nbr_lo, nbr_hi = intervals[other]
        addr_nonzero = addr_lo > 0.0 or addr_hi < 0.0
        nbr_zero = nbr_lo <= 0.0 <= nbr_hi
        if not addr_nonzero:
            errors.append(f"Command {cmd}: addressed port {cmd} interval includes zero")
        if not nbr_zero:
            errors.append(f"Command {cmd}: neighbor port {other} interval excludes zero")
        by_cmd[cmd] = dict(
            addressed_excludes_zero=addr_nonzero,
            neighbor_includes_zero=nbr_zero,
            intervals_v=intervals,
        )
    if seen_cmds != set(PORTS):
        errors.append("Output-monitor selectivity must cover both commands A and B")
    return dict(passed=not errors, checks=by_cmd, errors=errors)


def evaluate_bench_run(
    *,
    manifest_path: Path,
    spec: rp.PacketSpec,
    archived_digests: set[str],
    run_data: dict[str, Any],
) -> dict[str, Any]:
    """Run the complete end-to-end preflight + bench acquisition acceptance gate."""
    dossier = rp.review_manifest(manifest_path, spec, archived_digests)
    paired = score_paired_trials(
        run_data.get("paired_trials", []),
        timestamp_bound_s=run_data.get("timestamp_bound_s", -1.0),
        max_delay_s=25e-6,
        gap_bounds_s=spec.pair_gap_bounds_s,
        min_pass_rate=0.85,
    )
    quiet = score_quiet_blocks(
        run_data.get("quiet_blocks", []),
        expected_duration_s=spec.quiet_block_s,
        max_upper_prob=0.01,
    )
    output = score_output_selectivity(
        run_data.get("output_monitor", []),
        monitor_bound_v=run_data.get("monitor_bound_v", -1.0),
    )
    gates = dict(
        dossier_ready=bool(dossier["ready"]),
        paired_timing_pass=bool(paired["passed"]),
        quiet_100ms_pass=bool(quiet["passed"]),
        output_selectivity_pass=bool(output["passed"]),
    )
    all_pass = all(gates.values())
    is_physical = (
        run_data.get("source") == "physical_measurement"
        and all_pass
        and isinstance(run_data.get("raw_capture_sha256"), str)
        and len(run_data["raw_capture_sha256"]) == 64
        and run_data["raw_capture_sha256"] not in archived_digests
    )
    return dict(
        source=run_data.get("source", "unspecified"),
        gates=gates,
        all_acceptance_gates_passed=all_pass,
        physical_validation=bool(is_physical),
        dossier=dossier,
        paired=paired,
        quiet=quiet,
        output_selectivity=output,
    )
