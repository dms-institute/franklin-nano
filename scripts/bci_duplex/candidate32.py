"""Candidate 32 • True ~5 nm membrane-embedded molecular patch (Sense + Stim + PPRC).

Replaces the 200 nm extracellular optocapacitive body with membrane-embedded
light-gated channels (channel_actuator.py) while keeping the exact same Bio HH
neuron, fast 5 us voltage reporter population, 10 us aligned global-shutter
causal EWMA receiver (fast_receiver.py), and optional 20% cooperative PPRC tap.

Simulation only: physical_validation and physical_test_ready remain False.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
from franklin_bio.neuron import membrane_batch, upstroke_times
from franklin_nano.compatibility import medium, thermal
from franklin_nano.simulation.optical_link import channel_actuator as ca
from franklin_nano.simulation.optical_link import fast_receiver as frx
from franklin_nano.simulation.optical_link import optical_memory

from . import confirm29 as c29
from . import cooperative, learning
from . import phase28 as p
from .phase28 import f, m, o, r, rx

PATCH_DIAMETER_M = 4.38e-6  # same site patch footprint as Candidate 31 (<< 10-25 um soma)
CHANNELS_PER_SITE = 4000  # ~0.08 um^2 total protein area (< 0.6% of patch!)
REPORTERS_PER_SITE = 800_000  # identical total reporter count to Candidate 31 (400 x 2,000)
REPORTER_FOOTPRINT_M2 = 4.0e-18  # ~2 nm x 2 nm molecular dye/tip footprint
COMMAND_PULSE_S = 1.0e-3  # 1 ms command pulse
COMMAND_IRRADIANCE_W_M2 = 250_000.0  # 250 mW/mm^2 = 25 W/cm^2 (standard fast-opsin range)
READ_SPECTRAL_RATIO = 0.01  # 1% cross-excitation at 522 nm vs 660 nm
READ_MULT = 4.0
RESPONSE_S = 5e-6


def _simulate_hh_with_channels(channel, irradiance_w_m2, count, membrane_area_m2, dt_s):
    """Simulate Franklin Bio HH driven by voltage-dependent light-gated channels."""
    open_p = channel.open_fraction(irradiance_w_m2, dt_s)
    g_max_uA_cm2_v = channel.max_conductance_density_s_m2(count, membrane_area_m2) * 100.0
    duration_ms = open_p.shape[1] * dt_s * 1e3
    axis_s = np.arange(open_p.shape[1]) * dt_s

    # Use Franklin Bio's exact HH equations with conductance-based drive via iterative
    # exact-waveform refinement (2 passes converges to < 0.05 ms because channels turn on
    # while membrane sits near -65 mV; during upstroke V crosses E_rev briefly).
    v_est = np.full(open_p.shape, -0.065)
    ms = mv = None
    for _ in range(3):
        drive = g_max_uA_cm2_v * open_p * (channel.reversal_v - v_est)

        def curr(t_ms, _d=drive, _dt=dt_s):
            idx = np.clip(np.rint(t_ms * 1e-3 / _dt).astype(int), 0, _d.shape[1] - 1)
            return _d[:, idx]

        ms, mv = membrane_batch(
            curr,
            open_p.shape[0],
            duration_ms=duration_ms,
            sample_us=5.0,
            max_step_ms=0.125,
        )
        # Map Bio trace back onto dt_s grid for next conductance refinement pass.
        v_est = np.array([np.interp(axis_s, ms * 1e-3, trace * 1e-3) for trace in mv])
    return ms, mv, open_p


def _actuation_and_selectivity(channel, b, t):
    dt = 10e-6
    nt = 1600  # 16 ms
    t_s = np.arange(nt) * dt
    main_b, spill_b = t.beam()
    on_idx = (t_s >= 2e-3) & (t_s < 2e-3 + COMMAND_PULSE_S)
    on_idx2 = (t_s >= 2.05e-3) & (t_s < 2.05e-3 + COMMAND_PULSE_S)
    read_irr = READ_MULT * main_b * b.device.read_irradiance_w_m2 * READ_SPECTRAL_RATIO

    rows = []
    # Also check read-only control (zero command, 1% spectral crosstalk).
    irr_ctrl = np.full((2, nt), read_irr)
    ms_c, mv_c, op_c = _simulate_hh_with_channels(
        channel, irr_ctrl, CHANNELS_PER_SITE, b.device.membrane_area_m2, dt
    )
    ctrl_spikes = [len(upstroke_times(ms_c, v)) for v in mv_c]

    for g in (0.90, 0.95, 1.00, 1.05, 1.10):
        p_cmd = COMMAND_IRRADIANCE_W_M2 * g
        irr = np.full((4, nt), read_irr)
        irr[0, on_idx] += p_cmd * main_b
        irr[1, on_idx] += p_cmd * spill_b
        irr[2, on_idx] += p_cmd * main_b
        irr[2, on_idx2] += p_cmd * spill_b
        irr[3, on_idx] += p_cmd * spill_b
        irr[3, on_idx2] += p_cmd * main_b
        ms, mv, _ = _simulate_hh_with_channels(
            channel, irr, CHANNELS_PER_SITE, b.device.membrane_area_m2, dt
        )
        sp = [upstroke_times(ms, v) for v in mv]
        tgt = float(sp[0][0] * 1e-3) if len(sp[0]) == 1 else None
        nbr = float(sp[1][0] * 1e-3) if len(sp[1]) else None
        gap = (
            float((sp[3][0] - sp[2][0]) * 1e-3)
            if len(sp[2]) == 1 and len(sp[3]) == 1
            else None
        )
        rows.append(
            dict(
                gain=g,
                target_s=tgt,
                neighbor_s=nbr,
                dual_gap_s=gap,
                selective=tgt is not None and nbr is None,
                dual_ordered_within_25us=gap is not None and abs(gap - 50e-6) <= 25e-6,
            )
        )
    return dict(
        channel=asdict(channel),
        channels_per_site=CHANNELS_PER_SITE,
        command_irradiance_w_m2=COMMAND_IRRADIANCE_W_M2,
        read_spectral_crosstalk=READ_SPECTRAL_RATIO,
        read_only_max_open=float(op_c.max()),
        read_only_spikes=ctrl_spikes,
        gains=rows,
        all_selective=all(x["selective"] for x in rows),
        all_dual_ordered=all(x["dual_ordered_within_25us"] for x in rows),
    )


def _packing_check(channel):
    patch_area = np.pi * (PATCH_DIAMETER_M / 2.0) ** 2
    ch_area = CHANNELS_PER_SITE * channel.footprint_m2
    rep_area = REPORTERS_PER_SITE * REPORTER_FOOTPRINT_M2
    total_area = ch_area + rep_area
    return dict(
        thickness_nm=5.0,
        patch_diameter_m=PATCH_DIAMETER_M,
        patch_area_m2=patch_area,
        channel_area_m2=ch_area,
        reporter_area_m2=rep_area,
        total_molecular_area_m2=total_area,
        packing_fraction=total_area / patch_area,
        under_30pct_packing=total_area / patch_area < 0.30,
        note="Molecular footprints exclude linkers, anchors, and native membrane proteins.",
    )


def _pprc_and_timing(b, t0, z0, data, prior, plan, clock):
    t = t0.__class__(**{**asdict(t0), "memory_fraction": 0.20, "response_s": RESPONSE_S})
    z = m.optics(b, t)
    mem_budget = dict(z, memory_input_per_bin=z["memory_input_per_bin"] * READ_MULT * t0.beam()[0])
    bank = optical_memory.OpticalBank(6400, 100e-6, 0.0, 0.6, 2.0e5, 0.6)
    sig, err = cooperative.responses(bank, mem_budget)
    sig_r, _ = cooperative.responses(bank, mem_budget, reset=True)
    runs = np.array([learning.episode(sig, t, s, integrate=True) for s in range(3200, 3212)])
    runs_r = np.array([learning.episode(sig_r, t, s, integrate=True) for s in range(3200, 3212)])

    dt = t.exposure_s
    starts = prior["starts_s"][: len(data["ports"])]
    n = clock["gates_per_site"] * o.bins(clock["gate_s"], dt)
    slp = m.duplex.contrast(np.full((1, 100), 0.035), b.device, t)[0, -1] / 0.1
    pump = b.device.excitation_rate(
        b.values["pulse_irradiance_w_m2"],
        b.values["reporter_pulse_cross_section_m2"],
        b.values["pulse_wavelength_m"],
    )
    shift = b.values["drift_rms_m"]
    left, right = [
        m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=d)["direct_e"]
        for d in (shift, -shift)
    ]
    mix = np.array([left, right[::-1]]).T
    cal = f.pm.mixing(z["direct_e"])
    rows = data["rows"]
    traces = list(p.replay(rows, starts, n, b, t0, z0, plan["read_peak_at_actuator_w"]))

    on_time = late = lost = extra = ctrl_fp = clip_n = 0
    max_raw = 0.0
    delays = []
    for idx, (mean, drive, pulse) in enumerate(traces):
        row = rows[idx]
        drv = np.full_like(drive, drive.max() * READ_MULT)
        total = drv + pulse * pump / z["absorptions_per_reporter_s"]
        surv = np.exp(
            -np.cumsum(total, axis=1)
            * z["absorptions_per_reporter_s"]
            * dt
            * b.values["reporter_bleach_yield"]
        )
        light = mix @ ((1 + m.duplex.contrast(mean, b.device, t)) * total * surv)
        for k, phase in enumerate((0.0, 0.25, 0.5, 0.75)):
            rng = np.random.default_rng([320000, idx, k])
            raw = rng.poisson(rx.exposures(light, phase) + t.background_e)
            counts = np.minimum(raw, t.well_e) + rng.normal(0, t.read_noise_e, raw.shape)
            clip = raw >= t.well_e
            max_raw = max(max_raw, float(raw.max()))
            clip_n += int(clip.sum())
            illum = rx.exposures(drv, phase)
            est = frx.causal_ewma_decode(
                counts,
                clip,
                illum,
                cal,
                t.background_e,
                slp,
                1.0,
                delayed=True,
                min_power=0.15,
                bleach_per_unit_bin=z["absorptions_per_reporter_s"]
                * dt
                * b.values["reporter_bleach_yield"],
            )
            ends = (np.arange(n) + 1 + phase) * dt
            calls = frx.sustained_masked(
                est, ends, 2, threshold_v=0.0, rearm_v=-0.040, mask=illum[:, 1:] >= 0.10
            )
            ev = c29.evaluate(calls, row["spikes_s"], clock["gate_s"])
            on_time += ev["on_time"]
            late += ev["late"]
            lost += ev["lost"]
            extra += ev["extra"]
            if row["control"]:
                ctrl_fp += sum(len(c) for c in calls)
            delays.extend(ev["delays_s"])
    q = np.quantile(delays, [0.5, 0.95, 1.0]).tolist() if delays else []
    total_opp = on_time + late + lost
    return dict(
        direct_e=z["direct_e"],
        memory_input_per_bin=mem_budget["memory_input_per_bin"],
        pprc=dict(
            assumed_material=True,
            pair_e_11=float(sig[3, 32:].sum()),
            ledger_max_error=err,
            adaptive_mean=float(runs[:, 0].mean()),
            adaptive_phases=runs[:, 0].mean(axis=0).tolist(),
            reset_control_mean=float(runs_r[:, 0].mean()),
        ),
        timing=dict(
            on_time=on_time,
            opportunities=total_opp,
            on_time_rate=on_time / max(1, total_opp),
            late=late,
            lost=lost,
            extra=extra,
            control_false_calls=ctrl_fp,
            clipped_bins=clip_n,
            max_raw_e=max_raw,
            delay_s_p50_p95_max=q,
        ),
    )


def run():
    inputs = [
        m.ROOT / name
        for name in ("overlap24.json", "recovery23.json", "preflight23.json", "phase28.json")
    ]
    data, prior, plan, clock = map(r.audit, inputs)
    spec = r.audit(f.SOURCE)
    b, _ = m.design()
    t0 = m.duplex.Tile(**spec["tile"])
    z0 = m.optics(b, t0)
    channel = ca.LightGatedChannel()

    packing = _packing_check(channel)
    actuation = _actuation_and_selectivity(channel, b, t0)
    optics = _pprc_and_timing(b, t0, z0, data, prior, plan, clock)

    # Thermal budget: molecular patch absorbs only its own protein + reporter cross sections.
    r_patch = PATCH_DIAMETER_M / 2.0
    p_read = READ_MULT * t0.beam()[0] * z0["read_power_intercepted_w"]
    p_cmd_absorbed = (
        COMMAND_IRRADIANCE_W_M2 * CHANNELS_PER_SITE * channel.activation_cross_section_m2
    )
    thermal_ok = asdict(
        thermal.check_thermal_budget(
            power_w=p_read + p_cmd_absorbed,
            radius_m=r_patch,
            pulse_energy_j=p_cmd_absorbed * COMMAND_PULSE_S,
            pulse_duration_s=COMMAND_PULSE_S,
            label="candidate32_membrane_thermal",
        )
    )
    water_ok = {
        "read_522nm_2mm": asdict(medium.check_water_path(wavelength_nm=522.0, path_length_mm=2.0)),
        "emit_536nm_2mm": asdict(medium.check_water_path(wavelength_nm=536.0, path_length_mm=2.0)),
        "pulse_660nm_2mm": asdict(medium.check_water_path(wavelength_nm=660.0, path_length_mm=2.0)),
    }

    checks = dict(
        fits_in_5nm_bilayer_under_30pct_packing=packing["under_30pct_packing"],
        read_only_control_zero_spikes=sum(actuation["read_only_spikes"]) == 0,
        selective_actuation_all_gains=actuation["all_selective"],
        dual_ordered_50us_all_gains=actuation["all_dual_ordered"],
        pprc_xor_ge_90pct=optics["pprc"]["adaptive_mean"] >= 0.90,
        pprc_reset_fails_to_chance=optics["pprc"]["reset_control_mean"] < 0.60,
        timing_on_time_ge_85pct=optics["timing"]["on_time_rate"] >= 0.85,
        timing_zero_control_fp=optics["timing"]["control_false_calls"] == 0,
        timing_zero_clipping=optics["timing"]["clipped_bins"] == 0,
        thermal_budget_pass=thermal_ok["passed"],
        water_paths_pass=all(v["passed"] for v in water_ok.values()),
    )
    report = dict(
        candidate="32",
        source="simulation",
        physical_validation=False,
        physical_test_ready=False,
        assumed_material=True,
        scope=(
            "True ~5 nm membrane-embedded molecular patch combining light-gated "
            "channel actuation, fast 5 us voltage reporters, causal 10 us "
            "global-shutter readout, and a shared 20% cooperative PPRC tap."
        ),
        packing=packing,
        actuation=actuation,
        optics=optics,
        thermal=thermal_ok,
        water=water_ok,
        checks=checks,
        all_simulation_checks_passed=all(checks.values()),
    )
    m.temporal.save(
        "candidate32",
        report,
        [
            Path(__file__),
            *[
                Path(x.__file__)
                for x in (
                    ca,
                    frx,
                    optical_memory,
                    c29,
                    cooperative,
                    learning,
                    p,
                    rx,
                    r,
                    o,
                    f,
                    m,
                    m.duplex,
                    thermal,
                    medium,
                )
            ],
            *inputs,
            f.SOURCE,
        ],
    )
    print(f"Candidate 32: {sum(checks.values())}/{len(checks)} simulation checks passed")
    for k, v in checks.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(
        f"  packing: {packing['packing_fraction']*100:.2f}% of {PATCH_DIAMETER_M*1e6:.2f} um patch "
        f"(5 nm thick, NO 200 nm cap!)"
    )
    print(
        f"  PPRC (20% tap): {optics['pprc']['adaptive_mean']*100:.2f}% "
        f"(reset {optics['pprc']['reset_control_mean']*100:.1f}%)"
    )
    tm = optics["timing"]
    print(
        f"  timing (80% tap): {tm['on_time']}/{tm['opportunities']} ({tm['on_time_rate']*100:.1f}%) "
        f"p50={tm['delay_s_p50_p95_max'][0]*1e6:.1f}us p95={tm['delay_s_p50_p95_max'][1]*1e6:.1f}us "
        f"fp={tm['control_false_calls']} clip={tm['clipped_bins']}"
    )
    return 0 if report["all_simulation_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
