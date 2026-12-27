"""End-to-end held-out verification suite for Candidate 02 (Duplex Optical Tile)."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from franklin_nano.compatibility.medium import check_water_path, water_transmission
from franklin_nano.simulation.optical_link.duplex import Tile, brightness

from physical_agent.hardware.nano_microscope import Bench

from . import learning, library, trial

DEFAULT_TILE = Tile(side=10, reporters_per_unit=2000)


def _passes_timing(stats: dict, *, require_pair: bool = False) -> dict:
    sens = [s["rate"] for s in stats["sensitivity"] if s["n"] > 0]
    false_rates = [f["rate"] for f in stats["false_probability"] if f["n"] > 0]
    sens_ok = all(r >= 0.90 for r in sens) if sens else True
    false_ok = all(r <= 0.01 for r in false_rates) if false_rates else True
    clip_ok = stats["clipping"]["count"] == 0
    pair_ok = (stats["pair_recovery"]["rate"] >= 0.90) if require_pair else True
    return {
        "sensitivity_ge_90pct": sens_ok,
        "false_rate_le_1pct": false_ok,
        "zero_clipping": clip_ok,
        "pair_recovery_ge_90pct": pair_ok,
        "passed": sens_ok and false_ok and clip_ok and pair_ok,
    }


def _evaluate_stress(
    bench: Bench,
    base_tile: Tile,
    base_catalog: library.Catalog,
    *,
    n: int,
    seed: int,
) -> dict:
    """Held-out duplex pair & actuated stress margins."""
    wave_nm = bench.device.read_wavelength_m * 1e9
    water_2mm = water_transmission(wavelength_nm=wave_nm, path_length_m=2e-3)
    cases = [
        ("water_2mm", base_tile, dict(transmission=water_2mm), {}),
        ("transmission_85pct", base_tile, dict(transmission=0.85), {}),
        ("drift_250nm", base_tile, dict(drift_m=250e-9), {}),
        ("live_75pct", base_tile, {}, dict(live_fraction=0.75)),
        ("ref_scale_90pct", base_tile, {}, dict(reference_scale=0.90)),
        ("ref_scale_110pct", base_tile, {}, dict(reference_scale=1.10)),
        ("reporter_dot_shape", replace(base_tile, reporter="dot_shape"), {}, {}),
        ("reporter_vf_proxy", replace(base_tile, reporter="vf_proxy"), {}, {}),
    ]
    results = {}
    for idx, (label, tile, bright_kw, run_kw) in enumerate(cases):
        budget = brightness(
            bench.device,
            bench.scope,
            bench.values["particle_diameter_m"],
            tile,
            **bright_kw,
        )
        optical, reader = base_catalog.observations(bench, tile, budget)
        pair_stats, _, _ = trial.run_condition(
            base_catalog, optical, reader, bench, tile, budget,
            "pair", True, n, seed + 100 + idx, testing=True, **run_kw,
        )
        act_stats, _, _ = trial.run_condition(
            base_catalog, optical, reader, bench, tile, budget,
            "actuated", True, n, seed + 200 + idx, testing=True, **run_kw,
        )
        results[label] = {
            "direct_e": budget["direct_e"],
            "pair": pair_stats,
            "actuated": act_stats,
            "pair_check": _passes_timing(pair_stats, require_pair=True),
            "actuated_check": _passes_timing(act_stats, require_pair=False),
        }
    return results


def run_suite(
    tile: Tile = DEFAULT_TILE,
    *,
    n_blocks: int = 200,
    stress_blocks: int = 64,
    memory_seeds: int = 10,
    seed: int = 2026,
) -> dict:
    t0 = perf_counter()
    bench = Bench()
    diameter = bench.values["particle_diameter_m"]
    budget = brightness(bench.device, bench.scope, diameter, tile)
    water_check = check_water_path(
        wavelength_nm=bench.device.read_wavelength_m * 1e9,
        path_length_mm=2.0,
    )
    catalog = library.build(bench, tile)
    actuation = library.actuation_report(catalog)
    optical, reader = catalog.observations(bench, tile, budget)

    conditions = {}
    checks = {}
    for name in ("blank", "single", "pair"):
        stats, _, _ = trial.run_condition(
            catalog, optical, reader, bench, tile, budget,
            name, False, n_blocks, seed, testing=True,
        )
        key = f"{name}_no_command"
        conditions[key] = stats
        checks[key] = _passes_timing(stats, require_pair=(name == "pair"))

    for name in trial.CHANNELS:
        stats, _, _ = trial.run_condition(
            catalog, optical, reader, bench, tile, budget,
            name, True, n_blocks, seed + 1, testing=True,
        )
        key = f"{name}_with_command"
        conditions[key] = stats
        checks[key] = _passes_timing(stats, require_pair=(name in ("pair", "dual", "matched")))

    actuation_selective = all(
        row["target_s"] is not None and row["neighbor_s"] is None
        for row in actuation
    )
    dual_ordered = all(
        row["first_s"] is not None
        and row["second_s"] is not None
        and row["second_s"] > row["first_s"]
        for row in actuation
    )

    stress = _evaluate_stress(bench, tile, catalog, n=stress_blocks, seed=seed)
    memory = learning.evaluate(tile, budget, range(seed, seed + memory_seeds))
    coupled_mean = memory["modes"]["coupled"]["mean"][0]
    digital_mean = memory["modes"]["digital_product"]["mean"][0]

    scorecard = {
        "geometry_within_5um_spacing": budget["size_m"] < tile.spacing_m,
        "actuation_selective_all_gains": actuation_selective,
        "dual_actuation_ordered_all_gains": dual_ordered,
        "all_nominal_timing_and_duplex_conditions_passed": all(
            c["passed"] for c in checks.values()
        ),
        "passive_optical_memory_xor_above_80pct": all(x >= 0.80 for x in coupled_mean),
        "external_digital_controller_xor_above_90pct": all(x >= 0.90 for x in digital_mean),
    }

    return {
        "candidate": "duplex-optical-tile-02",
        "elapsed_s": round(perf_counter() - t0, 2),
        "tile": asdict(tile),
        "budget": budget,
        "water_check_2mm": asdict(water_check),
        "actuation_deterministic": actuation,
        "held_out_blocks_per_condition": n_blocks,
        "conditions": conditions,
        "condition_checks": checks,
        "stress": stress,
        "optical_memory": memory,
        "scorecard": scorecard,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=DEFAULT_TILE.side)
    parser.add_argument("--reporters", type=int, default=DEFAULT_TILE.reporters_per_unit)
    parser.add_argument("--blocks", type=int, default=200)
    parser.add_argument("--stress-blocks", type=int, default=64)
    parser.add_argument("--memory-seeds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("runs/bci_duplex/report.json"))
    args = parser.parse_args(argv)

    tile = Tile(side=args.side, reporters_per_unit=args.reporters)
    report = run_suite(
        tile,
        n_blocks=args.blocks,
        stress_blocks=args.stress_blocks,
        memory_seeds=args.memory_seeds,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    size_um = report["budget"]["size_m"] * 1e6
    direct_e, xtalk_e = report["budget"]["direct_e"]
    print(f"Wrote {args.out} in {report['elapsed_s']}s")
    print(
        f"Tile: {tile.side}x{tile.side} ({tile.units} units, {size_um:.2f} um), "
        f"direct_e={direct_e:.1f} (crosstalk {xtalk_e:.2f})"
    )
    print("Scorecard:")
    for k, v in report["scorecard"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
