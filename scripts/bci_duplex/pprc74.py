"""Cooperative two-pool optical PPRC evaluation on the locked 250-copy design (Candidate 74).

Evaluates the hypothetical cooperative two-pool optical PPRC (and all negative
controls: reset, disabled, dark_pairs, passive_exchange, replay, and passive
Candidate 02 control) directly on the locked 250-copy x 2048-reporter
(512,000 reporters/site, 32 channels/copy, 80/20 optical split) photon budget
from layout57 / reference59 / coupled72.

Also sweeps optical tap throughput (0.5x, 0.85x dual-view, 1.0x nominal, 1.5x,
2.0x) to locate the exact photon threshold for >= 85% three-phase XOR accuracy.

Simulation only: assumed_material=True, physical_validation=False,
physical_test_ready=False.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from franklin_nano.simulation.optical_link import optical_memory

from . import cooperative, learning
from .local63 import r, s

SEED_START = 740100
SEEDS = list(range(SEED_START, SEED_START + 12))

# Cooperative two-pool material parameters (same assumed material as integrated.py),
# scaled proportionally to 250 copies/site (250 * 16 = 4,000 centers per pool).
COOP_CENTERS_PER_COPY_POOL = 16
COOP_LIFETIME_S = 100e-6
COOP_RADIATIVE_YIELD = 0.6
COOP_PAIR_RATE_S_INV = 2.0e5
COOP_PAIR_YIELD = 0.6

THROUGHPUT_SWEEP = (0.50, 0.85, 1.00, 1.50, 2.00)


def _score_mode(
    signal: np.ndarray,
    tile,
    seeds: list[int],
    *,
    replay: bool = False,
    integrate: bool = True,
    ledger: float | None = None,
) -> dict[str, Any]:
    runs = np.array(
        [learning.episode(signal, tile, seed, replay=replay, integrate=integrate) for seed in seeds]
    )
    adaptive = runs[:, 0]
    return dict(
        adaptive_mean=float(adaptive.mean()),
        adaptive_phases=adaptive.mean(axis=0).tolist(),
        frozen_phases=runs[:, 1].mean(axis=0).tolist(),
        seed_sd=float(adaptive.mean(axis=1).std(ddof=1)),
        ledger_max_error=ledger,
        mean_signal_e=float(signal.sum(-1).mean()),
    )


def evaluate_budget(
    tile,
    budget: dict[str, Any],
    centers_per_pool: int,
    seeds: list[int],
    *,
    full_controls: bool = True,
) -> dict[str, Any]:
    """Evaluate cooperative PPRC and optional ablation/negative controls on one budget."""
    bank = optical_memory.OpticalBank(
        centers_per_pool,
        COOP_LIFETIME_S,
        0.0,
        COOP_RADIATIVE_YIELD,
        COOP_PAIR_RATE_S_INV,
        COOP_PAIR_YIELD,
    )
    base, err = cooperative.responses(bank, budget)
    fine, _ = cooperative.responses(bank, budget, substeps=32)
    rel_l2 = float(np.linalg.norm(base - fine) / np.linalg.norm(fine))

    modes: dict[str, Any] = {
        "integrated": _score_mode(base, tile, seeds, ledger=err),
    }
    if full_controls:
        modes["resolved"] = _score_mode(base, tile, seeds, integrate=False, ledger=err)
        modes["merged"] = _score_mode(
            base[:, : learning.STEPS] + base[:, learning.STEPS :],
            tile,
            seeds,
            ledger=err,
        )
        modes["replay"] = _score_mode(base, tile, seeds, replay=True, ledger=err)
        for name, model, opts in (
            ("disabled", replace(bank, pair_rate_s_inv=0.0), {}),
            ("dark_pairs", replace(bank, pair_yield=0.0), {}),
            ("passive_exchange", replace(bank, exchange_s_inv=2.0e4, pair_rate_s_inv=0.0), {}),
            ("reset", bank, dict(reset=True)),
            ("leak_10", bank, dict(leak=0.10)),
            ("history", bank, dict(history=True)),
        ):
            sig, e = cooperative.responses(model, budget, **opts)
            modes[name] = _score_mode(sig, tile, seeds, ledger=e)

        passive = optical_memory.OpticalBank(centers_per_pool, COOP_LIFETIME_S, 2.0e4, 0.6)
        p_sig, p_err = learning.optical_responses(tile, budget, passive, "coupled")
        modes["candidate02_passive_control"] = _score_mode(
            p_sig, tile, seeds, integrate=False, ledger=p_err
        )

    return dict(
        assumed_material=True,
        model=asdict(bank),
        seeds=seeds,
        memory_input_per_bin=float(budget["memory_input_per_bin"]),
        detection_fraction=float(budget["detection_fraction"]),
        relative_l2_8_vs_32=rel_l2,
        pair_e_by_code=base[:, learning.STEPS :].sum(axis=1).tolist(),
        input_photons_by_code=learning.task_light(budget).sum(axis=(1, 2)).tolist(),
        modes=modes,
    )


def run() -> int:
    root = r.root
    paths = [
        root / "layout57.json",
        root / "reference59.json",
        root / "coupled72.json",
        s.tr.MODEL,
    ]
    layout, ref, coupled, geo = map(s.c.r.audit, paths)
    b, t, _ = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)

    copies_per_site = int(layout["copies_per_site"])
    reporters_per_copy = int(layout["reporters_per_copy"])
    total_reporters = copies_per_site * reporters_per_copy
    base_reporters = t.units * t.reporters_per_unit
    reporter_ratio = total_reporters / base_reporters
    matched_read = float(geo["matched_read"])

    # Exact 250-copy x 2048-reporter 20% optical storage tap scaled by circular matched_read.
    base_budget = dict(z)
    base_budget["memory_input_per_bin"] = (
        float(z["memory_input_per_bin"]) * reporter_ratio * matched_read
    )
    centers_per_pool = copies_per_site * COOP_CENTERS_PER_COPY_POOL

    # Dual-view camera transmission is 0.85 per view in layout57/coupled72.
    dual_view_budget = dict(base_budget)
    dual_view_budget["detection_fraction"] = float(base_budget["detection_fraction"]) * 0.85

    nominal_res = evaluate_budget(t, base_budget, centers_per_pool, SEEDS, full_controls=True)
    dual_view_res = evaluate_budget(
        t, dual_view_budget, centers_per_pool, SEEDS, full_controls=True
    )

    sweep = []
    for scale in THROUGHPUT_SWEEP:
        scaled = dict(base_budget)
        scaled["detection_fraction"] = float(base_budget["detection_fraction"]) * scale
        res = evaluate_budget(t, scaled, centers_per_pool, SEEDS, full_controls=False)
        integ = res["modes"]["integrated"]
        sweep.append(
            dict(
                throughput_scale=scale,
                adaptive_mean=integ["adaptive_mean"],
                adaptive_phases=integ["adaptive_phases"],
                min_phase=min(integ["adaptive_phases"]),
                mean_signal_e=integ["mean_signal_e"],
                pair_e_code11=res["pair_e_by_code"][3],
                passes_85pct_all_phases=all(p >= 0.85 for p in integ["adaptive_phases"]),
            )
        )

    def _controls_check(res: dict[str, Any]) -> dict[str, bool]:
        m = res["modes"]
        integ_phases = m["integrated"]["adaptive_phases"]
        return dict(
            integrated_ge_85pct_all_phases=all(p >= 0.85 for p in integ_phases),
            history_ge_85pct_mean=m["history"]["adaptive_mean"] >= 0.85,
            negative_controls_near_chance=all(
                m[k]["adaptive_mean"] < 0.60
                for k in (
                    "reset",
                    "disabled",
                    "passive_exchange",
                    "replay",
                    "candidate02_passive_control",
                )
            ),
            ledger_balanced=m["integrated"]["ledger_max_error"] < 1e-7,
            substep_converged=res["relative_l2_8_vs_32"] < 1e-2,
        )

    nominal_checks = _controls_check(nominal_res)
    dual_view_checks = _controls_check(dual_view_res)

    nom_phases = [round(p * 100, 1) for p in nominal_res["modes"]["integrated"]["adaptive_phases"]]
    dual_phases = [
        round(p * 100, 1) for p in dual_view_res["modes"]["integrated"]["adaptive_phases"]
    ]
    print(
        f"pprc74 nominal (1.00x, {centers_per_pool} centers/pool, "
        f"in={base_budget['memory_input_per_bin']:.1f} ph/bin): "
        f"integrated={nominal_res['modes']['integrated']['adaptive_mean']*100:.2f}% "
        f"phases={nom_phases} "
        f"reset={nominal_res['modes']['reset']['adaptive_mean']*100:.1f}% "
        f"pass85={nominal_checks['integrated_ge_85pct_all_phases']}",
        flush=True,
    )
    print(
        f"pprc74 dual-view (0.85x): "
        f"integrated={dual_view_res['modes']['integrated']['adaptive_mean']*100:.2f}% "
        f"phases={dual_phases} "
        f"reset={dual_view_res['modes']['reset']['adaptive_mean']*100:.1f}% "
        f"pass85={dual_view_checks['integrated_ge_85pct_all_phases']}",
        flush=True,
    )
    for row in sweep:
        print(
            f"  sweep {row['throughput_scale']:.2f}x: "
            f"mean={row['adaptive_mean']*100:.2f}% "
            f"min_phase={row['min_phase']*100:.2f}% "
            f"pair_e(11)={row['pair_e_code11']:.1f} "
            f"pass85={row['passes_85pct_all_phases']}",
            flush=True,
        )

    report = dict(
        source="Cooperative two-pool optical PPRC evaluation on locked 250-copy / 32-ch design",
        physical_validation=False,
        physical_test_ready=False,
        assumed_material=True,
        locked_design=dict(
            copies_per_site=copies_per_site,
            reporters_per_copy=reporters_per_copy,
            total_reporters_per_site=total_reporters,
            channels_per_copy=32,
            direct_fraction=float(ref["direct_fraction"]),
            storage_fraction=round(1.0 - float(ref["direct_fraction"]), 12),
            matched_read_scale=matched_read,
            centers_per_pool=centers_per_pool,
            coupled72_strict_pass=next(
                row["paired_strict_pass"]
                for row in coupled["sweep"]
                if int(row["channels_per_copy"]) == 32
            ),
        ),
        nominal_100pct=nominal_res,
        dual_view_85pct=dual_view_res,
        nominal_checks=nominal_checks,
        dual_view_checks=dual_view_checks,
        throughput_sweep=sweep,
    )
    s.r.m.temporal.save(
        "pprc74",
        report,
        [
            *paths,
            Path(__file__),
            Path(cooperative.__file__),
            Path(learning.__file__),
            Path(optical_memory.__file__),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
