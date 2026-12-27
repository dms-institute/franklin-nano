"""Candidate 15. Unified end-to-end simulation of the integrated nanobot stack.

Combines sensing, selective Bio HH stimulation, blind timing recovery,
cooperative two-pool optical PPRC, external 96-node MZM reservoir closed-loop
control, guarded shared-budget routing, fixed-slot optical return witness,
32-site parallel readout with adaptive gain tracking, and a noisy
single-particle electrical/optical bench checkout on one shared 20x20 tile.

Simulation only: physical_validation is always False. Hypothetical material
parameters (cooperative pair emission, dye proxy, actuator RC/responsivity)
are reported explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from franklin_nano.compatibility.medium import check_water_path
from franklin_nano.simulation.optical_link import duplex, optical_memory, timing
from scipy.constants import c, h

from physical_agent.hardware.nano_microscope import Bench
from physical_agent.hardware.particle_checkout import (
    CONDITIONS,
    DUMMY_FIELDS,
    GATE_S,
    OBS,
    PLAN,
    dummy_check,
    rehearsal,
    unit_budget,
)
from physical_agent.hardware.particle_checkout import (
    schedule as particle_schedule,
)
from physical_agent.hardware.particle_checkout import (
    score as particle_score,
)

from . import (
    clock_check,
    closed_loop,
    cooperative,
    guarded,
    history,
    learning,
    library,
    peak_check,
    photonic,
    return_check,
    temporal,
)
from . import trial as duplex_trial

ROOT = Path("runs/bci_duplex")
PROFILES = ROOT / "bench_reference" / "profiles.csv"

# Hypothetical cooperative two-pool PPRC specification for the 20x20 shared 20% tap.
COOP_CENTERS_PER_POOL = 6400
COOP_LIFETIME_S = 100e-6
COOP_RADIATIVE_YIELD = 0.6
COOP_PAIR_RATE_S_INV = 2.0e5
COOP_PAIR_YIELD = 0.6


def _sha256(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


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


def _witness_observe_multi(
    ports: np.ndarray,
    expected: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    *,
    repeats: int = 1,
    crossed: bool = False,
    transmission: float = 1.0,
) -> np.ndarray:
    """Fixed-slot return witness supporting silent, single-site, and dual-site requests."""
    tile = cfg["tile"]
    total = np.zeros(ports.shape, dtype=float)
    valid = np.ones(len(ports), dtype=bool)
    for _ in range(repeats):
        for slot in range(2):
            mask = np.arange(2) == slot
            adc = return_check.observe(
                ports & mask, cfg, rng, crossed=crossed, transmission=transmission
            )
            total[:, slot] += adc[:, slot]
            other = adc[:, 1 - slot]
            bad_other = (
                ~np.isfinite(other)
                | (other >= tile["well_e"])
                | (other > tile["background_e"] + 0.5 * tile["leakage_e"])
            )
            valid &= ~bad_other
    avg = total / repeats
    level = (avg - tile["background_e"]) / tile["leakage_e"]
    confirmed = (
        valid
        & np.isfinite(avg).all(axis=1)
        & (avg < tile["well_e"]).all(axis=1)
        & np.where(expected, level >= 0.65, level <= 0.50).all(axis=1)
    )
    return confirmed


def witness_interlock_multi(
    commands: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    *,
    fault: str = "stable",
    repeats: int = 1,
) -> dict:
    """Wire fixed-slot optical return witness onto live closed-loop Bio HH commands."""
    if fault not in ("stable", "crossed", "common", "duplicated", "lost", "weak", "late"):
        raise ValueError(f"Unknown witness fault: {fault}")
    cmd = np.asarray(commands, dtype=bool)
    n = len(cmd)
    active = cmd.any(axis=1)
    ports = cmd.copy()
    if fault in ("crossed", "common"):
        ports = ports[:, ::-1]
    elif fault == "duplicated":
        ports = np.repeat(ports.any(axis=1, keepdims=True), 2, axis=1)
    loads = ports.copy()
    if fault == "late":
        loads[n // 2 :] = loads[n // 2 :, ::-1]
    crossed = fault == "common"
    transmission = {"lost": 0.0, "weak": 0.7}.get(fault, 1.0)

    pre_ok = np.zeros(n, dtype=bool)
    post_ok = np.zeros(n, dtype=bool)
    if active.any():
        pre_ok[active] = _witness_observe_multi(
            ports[active],
            cmd[active],
            cfg,
            rng,
            repeats=repeats,
            crossed=crossed,
            transmission=transmission,
        )
        post_ok[active] = _witness_observe_multi(
            loads[active],
            cmd[active],
            cfg,
            rng,
            repeats=repeats,
            crossed=crossed,
            transmission=transmission,
        )

    # First failed post-dispatch feedback permanently latches interlock off for the run.
    ready = active & pre_ok
    clear = np.logical_and.accumulate(~(ready & ~post_ok))
    sent = ready & np.r_[True, clear[:-1]]
    trip = sent & ~post_ok
    delivered = np.where(sent[:, None], loads, False)
    wrong = (delivered & ~cmd).any(axis=1) | ((delivered != cmd).any(axis=1) & sent)
    correct = active & sent & (delivered == cmd).all(axis=1)
    manifested = active & (ports != cmd).any(axis=1)
    blocked_manifested = manifested & ~sent
    pilot_bins = int(active.sum()) * 2 * repeats
    feedback_bins = int(sent.sum()) * 2 * repeats
    return {
        "fault": fault,
        "repeats": repeats,
        "transmission": transmission,
        "active_requests": int(active.sum()),
        "manifested_faults": int(manifested.sum()),
        "blocked_manifested_faults": int(blocked_manifested.sum()),
        "sent": int(sent.sum()),
        "correct_dispatches": int(correct.sum()),
        "withheld": int((active & ~sent).sum()),
        "wrong_dispatches": int(wrong.sum()),
        "first_alarm_episode": int(np.flatnonzero(trip)[0]) if trip.any() else None,
        "pilot_bins": pilot_bins,
        "feedback_bins": feedback_bins,
        "sent_mask": sent,
        "delivered_mask": delivered,
    }


def _evaluate_cooperative_pprc(tile: duplex.Tile, budget: dict, seeds: list[int]) -> dict:
    bank = optical_memory.OpticalBank(
        COOP_CENTERS_PER_POOL,
        COOP_LIFETIME_S,
        0.0,
        COOP_RADIATIVE_YIELD,
        COOP_PAIR_RATE_S_INV,
        COOP_PAIR_YIELD,
    )
    base, err = cooperative.responses(bank, budget)
    fine, _ = cooperative.responses(bank, budget, substeps=32)
    rel_l2 = float(np.linalg.norm(base - fine) / np.linalg.norm(fine))

    def score_mode(name: str, signal: np.ndarray, *, replay=False, integrate=True, ledger=None):
        runs = np.array(
            [learning.episode(signal, tile, s, replay=replay, integrate=integrate) for s in seeds]
        )
        adaptive = runs[:, 0]
        return {
            "adaptive_mean": float(adaptive.mean()),
            "adaptive_phases": adaptive.mean(axis=0).tolist(),
            "frozen_phases": runs[:, 1].mean(axis=0).tolist(),
            "seed_sd": float(adaptive.mean(axis=1).std(ddof=1)),
            "ledger_max_error": ledger,
            "mean_signal_e": float(signal.sum(-1).mean()),
        }

    modes = {
        "integrated": score_mode("integrated", base, ledger=err),
        "resolved": score_mode("resolved", base, integrate=False, ledger=err),
        "merged": score_mode(
            "merged",
            base[:, : learning.STEPS] + base[:, learning.STEPS :],
            ledger=err,
        ),
        "replay": score_mode("replay", base, replay=True, ledger=err),
    }
    for name, model, opts in (
        ("disabled", replace(bank, pair_rate_s_inv=0.0), {}),
        ("dark_pairs", replace(bank, pair_yield=0.0), {}),
        ("passive_exchange", replace(bank, exchange_s_inv=2.0e4, pair_rate_s_inv=0.0), {}),
        ("reset", bank, dict(reset=True)),
        ("leak_10", bank, dict(leak=0.10)),
        ("history", bank, dict(history=True)),
    ):
        sig, e = cooperative.responses(model, budget, **opts)
        modes[name] = score_mode(name, sig, ledger=e)

    # Also test the Candidate 02 passive-only reference directly on this 20x20 budget.
    passive = optical_memory.OpticalBank(COOP_CENTERS_PER_POOL, COOP_LIFETIME_S, 2.0e4, 0.6)
    p_sig, p_err = learning.optical_responses(tile, budget, passive, "coupled")
    modes["candidate02_passive_control"] = score_mode(
        "candidate02_passive_control", p_sig, integrate=False, ledger=p_err
    )
    return {
        "assumed_material": True,
        "model": asdict(bank),
        "seeds": seeds,
        "relative_l2_8_vs_32": rel_l2,
        "pair_e_by_code": base[:, learning.STEPS :].sum(axis=1).tolist(),
        "input_photons_by_code": learning.task_light(budget).sum(axis=(1, 2)).tolist(),
        "modes": modes,
    }


def _evaluate_noisy_particle_checkout(bench: Bench, seed: int) -> dict:
    """Simulate a realistic noisy single-particle front-end through particle_checkout."""
    import csv
    from tempfile import TemporaryDirectory

    cfg = json.loads(json.dumps(bench.records))
    cfg["trials"]["value"] = 300
    cfg["seed"]["value"] = seed
    p_bench = Bench(json.dumps(cfg))
    budget = unit_budget(p_bench)
    n_blocks = p_bench.values["trials"]
    # For ±10% gain precision at 5σ across n_blocks, single-gate SD must satisfy
    # 5 * sqrt(2) * sd / (sqrt(n_blocks) * |q|) <= 0.10 -> ~0.121 fC at n=300.
    max_dummy_gate_sd_c = float(
        0.10 * abs(budget["on_charge_c"]) * np.sqrt(n_blocks) / (5.0 * np.sqrt(2.0))
    )
    gain_true = 1.01

    def simulate_at_sd(amp_sd_c: float, stream_seed: int) -> dict:
        rng = np.random.default_rng(stream_seed)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dummy_path = folder / "dummy.csv"
            with dummy_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(DUMMY_FIELDS)
                for block in range(n_blocks):
                    for edge in ("on_charge_c", "off_charge_c"):
                        inj = budget[edge]
                        blank, err = rng.normal(0.0, amp_sd_c, 2)
                        writer.writerow([block, inj, blank, gain_true * inj + err, 0, 0])
            dummy = dummy_check(dummy_path, p_bench, budget)

            obs = rehearsal(p_bench, budget)
            cap_path = folder / "simulated_noisy.csv"
            with cap_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(PLAN + OBS)
                for row in particle_schedule(p_bench):
                    vals = list(obs(row))
                    vals[0] = "sim-article-01" if row[1] else "blank"
                    vals[7] = float(vals[7]) + rng.normal(0.0, amp_sd_c)
                    vals[8] = float(vals[8]) + rng.normal(0.0, amp_sd_c)
                    writer.writerow((*row, *vals))
            scored = particle_score(cap_path, p_bench)
        return {
            "assumed_amplifier_sd_c": amp_sd_c,
            "dummy": dummy,
            "dummy_resolved": all(v["resolved"] for v in dummy.values()),
            "contrasts": scored["contrasts"],
            "all_contrasts_resolved": scored["all_contrasts_resolved"],
        }

    nominal = simulate_at_sd(1.0e-16, seed + 77)
    coarser = simulate_at_sd(5.0e-16, seed + 78)
    return {
        "source": "simulation",
        "physical_validation": False,
        "simulated_gain": gain_true,
        "rows": len(CONDITIONS) * n_blocks,
        "gate_s": GATE_S,
        "unit_on_charge_c": budget["on_charge_c"],
        "unit_off_charge_c": budget["off_charge_c"],
        "max_on_contrast_sd_c": budget["max_on_contrast_sd_c"],
        "max_dummy_gate_sd_c": max_dummy_gate_sd_c,
        **nominal,
        "coarser_0p5fc_check": {
            "assumed_amplifier_sd_c": coarser["assumed_amplifier_sd_c"],
            "dummy_resolved": coarser["dummy_resolved"],
            "all_contrasts_resolved": coarser["all_contrasts_resolved"],
        },
    }


def _evaluate_guarded_shared_budget(cfg: dict, waves: np.ndarray, seed: int) -> dict:
    model = guarded.BANK
    cal = guarded.integrate(cfg, waves, seed, 512, cal=True, bank=model)
    if cal["clipped"].any():
        raise ValueError("Clipped guarded calibration")
    span, cut = temporal.calibrate(cal["delayed"], cal["code"])
    test = guarded.integrate(cfg, waves, seed + 1, 1024, bank=model)
    goal = np.isin(test["code"], [1, 2]).astype(int)
    gain = np.array([1.02, 0.98])
    disturbed = test["delayed"] * gain
    x, estimate = guarded.correct(disturbed, gain, cfg["tile"], np.random.default_rng(seed + 2))
    p, confident, _ = guarded.decode(x, span, cut, np.random.default_rng(seed + 4))
    unassisted = confident & ~test["clipped"]
    digital = test["direct"][:, 0] ^ test["direct"][:, 1]
    enabled = unassisted & (digital == p) & test["valid"]
    routes = {}
    for i, name in enumerate(("stable", "reversed", "blocked")):
        accepted = guarded.route(cfg, p, enabled, seed + 10 + i, name)
        routes[name] = guarded.score_routes(accepted, p, goal)

    inv_out = {}
    for i, mode in enumerate(("silent", "pair")):
        data = guarded.integrate(cfg, waves, seed + 50 + 10 * i, 256, fault=mode)
        accepted = guarded.route(
            cfg, np.zeros(256, int), data["valid"] & ~data["clipped"], seed + 51 + 10 * i, "stable"
        )
        inv_out[mode] = guarded.rate(accepted.any(axis=1))

    return {
        "assumed_material": True,
        "estimate": estimate.tolist(),
        "afterglow_corrected": guarded.rate((p == goal) & ~test["clipped"]),
        "digital": guarded.rate((digital == goal) & ~test["clipped"] & test["valid"]),
        "stable_route": routes["stable"],
        "reversed_route": routes["reversed"],
        "blocked_route": routes["blocked"],
        "invalid_silent_any_output": inv_out["silent"],
        "invalid_pair_any_output": inv_out["pair"],
        "intercepted_j": (
            cfg["budget"]["read_power_intercepted_w"]
            * 4
            * temporal.WIDTH
            * temporal.DT
            * guarded.POWER
        ),
    }


def run(
    *,
    seed: int = 150000,
    timing_blocks: int = 200,
    coop_seeds: int = 12,
    episodes: int = 1024,
    parallel_n: int = 1024,
) -> dict:
    t0 = perf_counter()
    b = Bench()
    t = photonic.geometry(b)  # 20x20, 4.38 um, 2,000 rep/unit, NA 1.2 @ 536 nm, 20% memory tap
    budget = duplex.brightness(
        b.device, b.scope, b.values["particle_diameter_m"], t, read_scale=1.0
    )
    cfg = {"tile": asdict(t), "budget": budget}

    # Stage 1: Water-path absorption checks across read, emission, and command wavelengths.
    water = {
        "read_2mm": asdict(
            check_water_path(wavelength_nm=b.device.read_wavelength_m * 1e9, path_length_mm=2.0)
        ),
        "emission_536nm_2mm": asdict(check_water_path(wavelength_nm=536.0, path_length_mm=2.0)),
        "pulse_2mm": asdict(
            check_water_path(wavelength_nm=b.values["pulse_wavelength_m"] * 1e9, path_length_mm=2.0)
        ),
    }

    # Stage 2: Calibrate pair clock from noisy observations only, then build Bio HH catalog.
    base_cat = library.build(b, t)
    base_opt, base_reader = base_cat.observations(b, t, budget)
    cal_records = duplex_trial.run_condition(
        base_cat, base_opt, base_reader, b, t, budget, "dual", True, 256, seed + 1
    )[1]
    pair_clock = clock_check.fit_clock(base_cat, cal_records)
    cat = library.build(b, t, pair_clock=pair_clock)
    actuation = library.actuation_report(cat)
    optical, reader = cat.observations(b, t, budget)
    correction = timing.calibrate_reference(t, np.random.default_rng(seed + 2), reference_scale=0.9)

    conditions = {}
    condition_checks = {}
    for name in duplex_trial.CHANNELS:
        stats, _, _ = duplex_trial.run_condition(
            cat,
            optical,
            reader,
            b,
            t,
            budget,
            name,
            True,
            timing_blocks,
            seed + 10,
            testing=True,
            reference_scale=0.9,
            correction=correction,
        )
        conditions[name] = stats
        condition_checks[name] = _passes_timing(
            stats, require_pair=(name in ("pair", "dual", "matched"))
        )

    actuation_selective = all(
        row["target_s"] is not None and row["neighbor_s"] is None for row in actuation
    )
    dual_ordered = all(
        row["first_s"] is not None
        and row["second_s"] is not None
        and 25e-6 <= (row["second_s"] - row["first_s"]) <= 75e-6
        for row in actuation
    )

    # Stage 3: Cooperative two-pool PPRC using the exact shared 20% memory tap.
    coop = _evaluate_cooperative_pprc(t, budget, list(range(seed + 100, seed + 100 + coop_seeds)))

    # Stage 4 + 5: Closed-loop 96-node MZM ring -> Bio HH response + live return witness.
    bits = history.histories(seed + 200, episodes)
    inputs_stats, inp_rec, _ = duplex_trial.run_condition(
        cat,
        optical,
        reader,
        b,
        t,
        budget,
        "single",
        False,
        bits.size,
        seed + 201,
        first_site=bits.ravel(),
        reference_scale=0.9,
        correction=correction,
    )
    observed, valid = closed_loop.flags(inp_rec["prediction_s"], inp_rec["clipped"])
    chosen, models = history.compare(bits, observed, seed + 210)
    goals = history.tasks(bits)[:, :2]
    commands = chosen[:, :2] & valid[:, None]
    first = np.random.default_rng(seed + 202).integers(0, 2, episodes)
    truth, pred, clip = closed_loop.response(
        cat, optical, reader, b, t, budget, commands, first, seed + 203, correction
    )
    loop_modes = {}
    for name, adapt in (("nominal", False), ("swapped", False), ("adaptive", True)):
        fault = np.zeros(episodes, dtype=bool)
        if name != "nominal":
            fault[episodes // 3 : 2 * episodes // 3] = True
        net, changes = closed_loop.rewire(commands, pred, clip, fault, adapt=adapt)
        loop_modes[name] = closed_loop.evaluate(
            goals, commands, first, truth, pred, clip, valid, net
        )
        loop_modes[name]["rerouted_from_episode"] = changes

    witness_results = {}
    for idx, (label, fault_name, repeats) in enumerate(
        (
            ("stable", "stable", 1),
            ("crossed", "crossed", 1),
            ("common", "common", 1),
            ("duplicated", "duplicated", 1),
            ("lost", "lost", 1),
            ("late", "late", 1),
            ("weak_1x", "weak", 1),
            ("weak_32x", "weak", 32),
        )
    ):
        w = witness_interlock_multi(
            commands,
            cfg,
            np.random.default_rng(seed + 300 + idx),
            fault=fault_name,
            repeats=repeats,
        )
        # Remove numpy arrays before JSON serialization.
        sent_mask = w.pop("sent_mask")
        w.pop("delivered_mask")
        if label == "stable":
            active = commands.any(axis=1)
            quiet_ok = (~active) | sent_mask
            joint_ev = closed_loop.evaluate(
                goals,
                commands,
                first,
                truth,
                pred,
                clip,
                valid & quiet_ok,
                np.zeros(episodes, bool),
            )
            w["closed_loop_joint"] = joint_ev["joint"]
        witness_results[label] = w

    # Guarded shared-budget afterglow + veto check on the same 20x20 cfg.
    profiles = np.loadtxt(PROFILES, delimiter=",", skiprows=1)
    waves = temporal.waveforms(profiles)
    guard_report = _evaluate_guarded_shared_budget(cfg, waves, seed + 400)

    # Stage 6: 32-site parallel readout scaling with ±2% gain step + buffered tracking.
    parallel_32 = peak_check.screen(
        cfg,
        profiles,
        seed + 500,
        16,
        n=parallel_n,
        drift=0.02,
        start=-20,
        duration=40,
        reference_bins=2048,
        continuous=True,
        residual=0.02,
        track=True,
        buffered=True,
    )

    # Stage 7: Noisy single-particle electrical + optical front-end rehearsal.
    particle = _evaluate_noisy_particle_checkout(b, seed + 600)

    # Unified optical energy ledger (per episode / per record, intercepted at tile).
    ring_dev = history.RING.device
    witness_e_per_bin = (
        t.leakage_e
        * (h * c / 536e-9)
        / max(1e-12, budget["detection_fraction"] * budget["image_fractions"][0])
    )
    stable_w = witness_results["stable"]
    weak32_w = witness_results["weak_32x"]
    energy_ledger = {
        "read_power_per_tile_w": budget["read_power_intercepted_w"],
        "read_energy_per_100ms_block_j": budget["read_power_intercepted_w"] * library.BLOCK,
        "command_peak_w": budget["command_intercepted_w"][0],
        "command_energy_per_4ms_pulse_j": budget["command_intercepted_w"][0]
        * (library.OFF - library.ON),
        "cooperative_memory_input_j_max": float(
            max(coop["input_photons_by_code"]) * (h * c / budget["read_wavelength_m"])
        ),
        "mzm_ring_carrier_j_per_episode": history.RING.nodes
        * 6
        * ring_dev.gate_s
        * ring_dev.laser_w,
        "witness_nominal_mean_j_per_active_episode": (
            (stable_w["pilot_bins"] + stable_w["feedback_bins"])
            / max(1, stable_w["active_requests"])
            * witness_e_per_bin
        ),
        "witness_weak32_mean_j_per_active_episode": (
            (weak32_w["pilot_bins"] + weak32_w["feedback_bins"])
            / max(1, weak32_w["active_requests"])
            * witness_e_per_bin
        ),
        "parallel_32site_energy_per_400us_record_j": parallel_32["total_peak_w"]
        * parallel_32["duration_s"],
        "guarded_afterglow_write_j": guard_report["intercepted_j"],
    }

    coop_modes = coop["modes"]
    scorecard = {
        "geometry_within_5um_spacing": budget["size_m"] < t.spacing_m,
        "water_paths_under_10pct_loss": all(v["passed"] for v in water.values()),
        "bio_hh_selective_actuation_all_gains": actuation_selective,
        "bio_hh_ordered_dual_firing_all_gains": dual_ordered,
        "blind_timing_all_6_conditions_pass": all(c["passed"] for c in condition_checks.values()),
        "cooperative_pprc_xor_ge_85pct_all_phases": all(
            p >= 0.85 for p in coop_modes["integrated"]["adaptive_phases"]
        ),
        "cooperative_pprc_ablations_fail": (
            coop_modes["reset"]["adaptive_mean"] < 0.60
            and coop_modes["disabled"]["adaptive_mean"] < 0.60
            and coop_modes["dark_pairs"]["adaptive_mean"] < 0.65
            and coop_modes["replay"]["adaptive_mean"] < 0.60
            and coop_modes["candidate02_passive_control"]["adaptive_mean"] < 0.60
        ),
        "closed_loop_mzm_ring_ge_95pct": loop_modes["nominal"]["joint"]["lower"] >= 0.95,
        "closed_loop_history_required": all(
            models[k]["scores"]["both_actions"]["upper"] < 0.35
            for k in ("reset", "shuffled_history")
        ),
        "closed_loop_adaptive_rewire_recovers": (
            loop_modes["adaptive"]["joint"]["lower"] >= 0.95
            and loop_modes["swapped"]["joint"]["upper"] < 0.90
        ),
        "witness_stable_ge_95pct_zero_wrong": (
            witness_results["stable"]["wrong_dispatches"] == 0
            and witness_results["stable"]["closed_loop_joint"]["lower"] >= 0.95
        ),
        "witness_blocks_all_persistent_faults": all(
            witness_results[k]["wrong_dispatches"] == 0
            and witness_results[k]["blocked_manifested_faults"]
            == witness_results[k]["manifested_faults"]
            for k in ("crossed", "common", "duplicated")
        )
        and witness_results["lost"]["wrong_dispatches"] == 0
        and witness_results["lost"]["sent"] == 0,
        "witness_catches_late_swap": (
            witness_results["late"]["wrong_dispatches"] <= 1
            and witness_results["late"]["first_alarm_episode"] is not None
        ),
        "witness_weak_32x_recovers": (
            witness_results["weak_32x"]["wrong_dispatches"] == 0
            and witness_results["weak_32x"]["correct_dispatches"]
            == witness_results["weak_32x"]["active_requests"]
        ),
        "guarded_shared_budget_zero_wrong": (
            guard_report["stable_route"]["wrong_goal"]["count"] == 0
            and guard_report["reversed_route"]["wrong_goal"]["count"] == 0
            and guard_report["blocked_route"]["wrong_goal"]["count"] == 0
            and guard_report["invalid_silent_any_output"]["count"] == 0
            and guard_report["invalid_pair_any_output"]["count"] == 0
            and guard_report["afterglow_corrected"]["lower"] >= 0.95
        ),
        "parallel_32site_adaptive_timing_ge_95pct": parallel_32["all_timing_pass"],
        "noisy_particle_checkout_all_10_contrasts_pass": (
            particle["dummy_resolved"] and particle["all_contrasts_resolved"]
        ),
        "honest_physical_validation_false": True,
    }

    return {
        "candidate": "15-integrated-sim",
        "physical_validation": False,
        "assumed_material": True,
        "elapsed_s": round(perf_counter() - t0, 2),
        "seed": seed,
        "profiles_sha256": _sha256(PROFILES),
        "tile": asdict(t),
        "budget": budget,
        "water": water,
        "pair_clock_s": [[a, b_, d] for (a, b_), d in pair_clock.items()],
        "actuation_deterministic": actuation,
        "timing_conditions": conditions,
        "timing_checks": condition_checks,
        "cooperative_pprc": coop,
        "closed_loop": {
            "inputs": inputs_stats,
            "unusable_episodes": int((~valid).sum()),
            "models": models,
            "responses": loop_modes,
            "witness": witness_results,
        },
        "guarded_shared_budget": guard_report,
        "parallel_32site": parallel_32,
        "noisy_particle_checkout": particle,
        "energy_ledger": energy_ledger,
        "scorecard": scorecard,
        "all_simulation_checks_passed": all(scorecard.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=150000)
    parser.add_argument("--timing-blocks", type=int, default=200)
    parser.add_argument("--coop-seeds", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--parallel-n", type=int, default=1024)
    parser.add_argument("--out", type=Path, default=ROOT / "integrated.json")
    args = parser.parse_args(argv)

    report = run(
        seed=args.seed,
        timing_blocks=args.timing_blocks,
        coop_seeds=args.coop_seeds,
        episodes=args.episodes,
        parallel_n=args.parallel_n,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    args.out.with_suffix(".sha256").write_text(f"{_sha256(args.out)}  {args.out.name}\n")

    passed = sum(report["scorecard"].values())
    total = len(report["scorecard"])
    print(f"Wrote {args.out} in {report['elapsed_s']}s ({passed}/{total} checks passed)")
    for k, v in report["scorecard"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    return 0 if report["all_simulation_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
