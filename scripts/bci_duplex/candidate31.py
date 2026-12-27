"""Candidate 31 • Realistic EDL capacitance + causal fast global-shutter receiver.

Addresses the two physical simulation bottlenecks identified in Candidates 27–30:
1. Replaces the assumed 500 fF planar capacitance (220x–5,951x above continuum
   EDL in 1 mM KCl; 18x–486x at 150 mM) with a 100 fF / 8x-command target (3.6x
   roughness on half a 200 nm sphere at 150 mM, 310 K) and verifies selective
   and 49.8 us dual-ordered Bio HH firing plus thermal margins.
2. Replaces the 50% Manchester read + 50 us boxcar receiver with a continuous
   aligned 10 us global-shutter read + illumination-weighted causal EWMA
   estimator (zero dark-bin blowup, zero rolling-shutter aliasing, zero future
   bins), evaluated on the exact 216 confirm29 noise streams.

Simulation only: physical_test_ready and physical_validation remain False.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.compatibility import medium, thermal
from franklin_nano.materials import library as mat_lib
from franklin_nano.simulation.optical_link import confirmation as confirm
from franklin_nano.simulation.optical_link import fast_receiver as frx
from franklin_nano.simulation.optical_link import interface_load as load
from franklin_nano.simulation.optical_link import shutter

from . import confirm29 as c29
from . import library as bio_lib
from . import phase28 as p
from .phase28 import f, m, o, r, rx

CAPACITANCE_F = 100e-15
COMMAND_POWER_MULT = 8.0
READ_MULT = 4.0
RESPONSE_S = 5e-6
EWMA_TAU_BINS = 1.0
CONFIRM_SAMPLES = 2


def _electrolyte_150mm():
    model = mat_lib.citrate_gold()
    med = copy.deepcopy(model.medium)
    med.properties["electrolyte_molarity_m"] = replace(
        med.properties["electrolyte_molarity_m"],
        value=0.150,
        source="150 mM physiological saline screening estimate",
    )
    return med


def _actuation_check(b, t, z):
    diameter = z["unit_diameter_m"]
    face = np.pi * (diameter / 2) ** 2 * t.actuator_fraction
    half_sphere = np.pi * diameter**2 / 2
    freq = 1.0 / (2.0 * np.pi * (b.device.actuator_resistance_ohm * CAPACITANCE_F))
    med150 = _electrolyte_150mm()
    edl_face = load.interface(med150, {"temperature_k": 310.0}, face, diameter, freq)
    edl_half = load.interface(med150, {"temperature_k": 310.0}, half_sphere, diameter, freq)

    main_beam, spill_beam = t.beam()
    dev = replace(
        b.device,
        actuator_capacitance_f=CAPACITANCE_F,
        pulse_irradiance_w_m2=b.device.pulse_irradiance_w_m2 * COMMAND_POWER_MULT,
    )
    rows = []
    for g in (0.90, 0.95, 1.00, 1.05, 1.10):
        m_drive = main_beam * t.actuator_fraction * t.units * g
        s_drive = spill_beam * t.actuator_fraction * t.units * g

        def curr(ms, _md=m_drive, _sd=s_drive):
            e0 = dev.current_density(ms, diameter_m=diameter, on_ms=2.0, off_ms=6.0)
            e1 = dev.current_density(ms, diameter_m=diameter, on_ms=2.05, off_ms=6.05)
            return np.array(
                [
                    _md * e0,
                    _sd * e0,
                    _md * e0 + _sd * e1,
                    _sd * e0 + _md * e1,
                ]
            )

        ms, mv = bio_lib.membrane_batch(
            curr,
            4,
            duration_ms=16.0,
            sample_us=2.0,
            edge_ms=[2.0, 2.05, 6.0, 6.05],
            max_step_ms=0.125,
        )
        sp = [bio_lib.upstroke_times(ms, v) for v in mv]
        tgt = float(sp[0][0] * 1e-3) if len(sp[0]) == 1 else None
        nbr = float(sp[1][0] * 1e-3) if len(sp[1]) else None
        gap_s = (
            float((sp[3][0] - sp[2][0]) * 1e-3)
            if len(sp[2]) == 1 and len(sp[3]) == 1
            else None
        )
        rows.append(
            dict(
                gain=g,
                target_s=tgt,
                neighbor_s=nbr,
                dual_gap_s=gap_s,
                selective=tgt is not None and nbr is None,
                dual_ordered_within_25us=gap_s is not None and abs(gap_s - 50e-6) <= 25e-6,
            )
        )
    return dict(
        capacitance_f=CAPACITANCE_F,
        resistance_ohm=b.device.actuator_resistance_ohm,
        tau_s=CAPACITANCE_F * b.device.actuator_resistance_ohm,
        command_power_mult=COMMAND_POWER_MULT,
        edl_150mm_310k_face=edl_face,
        edl_150mm_310k_half_sphere=edl_half,
        roughness_vs_face_150mm=CAPACITANCE_F / edl_face["series_capacitance_f"],
        roughness_vs_half_sphere_150mm=CAPACITANCE_F / edl_half["series_capacitance_f"],
        gains=rows,
        all_selective=all(x["selective"] for x in rows),
        all_dual_ordered=all(x["dual_ordered_within_25us"] for x in rows),
    )


def _receiver_check(b, t, z, data, prior, plan, clock):
    dt = t.exposure_s
    starts = prior["starts_s"][: len(data["ports"])]
    n = clock["gates_per_site"] * o.bins(clock["gate_s"], dt)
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
    traces = list(p.replay(rows, starts, n, b, t, z, plan["read_peak_at_actuator_w"]))

    def score_mode(label, *, continuous, response_s, tau_bins, confirm_k, thr_v, read_mult):
        tile = replace(t, response_s=response_s)
        slp = m.duplex.contrast(np.full((1, 100), 0.035), b.device, tile)[0, -1] / 0.1
        on_time = late = lost = extra = ctrl_fp = clipped_max = 0
        delays = []
        max_count = 0.0
        for idx, (mean, drive, pulse) in enumerate(traces):
            row = rows[idx]
            drv = np.full_like(drive, drive.max() * read_mult) if continuous else drive
            total = drv + pulse * pump / z["absorptions_per_reporter_s"]
            surv = np.exp(
                -np.cumsum(total, axis=1)
                * z["absorptions_per_reporter_s"]
                * dt
                * b.values["reporter_bleach_yield"]
            )
            light = mix @ ((1 + m.duplex.contrast(mean, b.device, tile)) * total * surv)
            for k, phase in enumerate((0.0, 0.25, 0.5, 0.75)):
                rng = np.random.default_rng([290000, idx, k])
                expected = rx.exposures(light, phase) + t.background_e
                raw = rng.poisson(expected)
                counts = np.minimum(raw, t.well_e) + rng.normal(0, t.read_noise_e, raw.shape)
                clip = raw >= t.well_e
                max_count = max(max_count, float(raw.max()))
                clipped_max += int(clip.sum())
                illum = rx.exposures(drv, phase)
                est = frx.causal_ewma_decode(
                    counts,
                    clip,
                    illum,
                    cal,
                    t.background_e,
                    slp,
                    tau_bins,
                    delayed=True,
                    min_power=0.15,
                    bleach_per_unit_bin=z["absorptions_per_reporter_s"]
                    * dt
                    * b.values["reporter_bleach_yield"],
                )
                ends = (np.arange(n) + 1 + phase) * dt
                calls = frx.sustained_masked(
                    est,
                    ends,
                    confirm_k,
                    threshold_v=thr_v,
                    rearm_v=-0.040,
                    mask=illum[:, 1:] >= 0.10,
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
        return dict(
            label=label,
            continuous=continuous,
            response_s=response_s,
            read_mult=read_mult,
            tau_bins=tau_bins,
            confirm_k=confirm_k,
            threshold_v=thr_v,
            on_time=on_time,
            opportunities=on_time + late + lost,
            on_time_rate=on_time / max(1, on_time + late + lost),
            late=late,
            lost=lost,
            extra=extra,
            control_false_calls=ctrl_fp,
            clipped_bins=clipped_max,
            max_raw_e=max_count,
            delay_s_p50_p95_max=q,
        )

    return dict(
        manchester_weighted=score_mode(
            "manchester_20us_ewma",
            continuous=False,
            response_s=20e-6,
            tau_bins=1.5,
            confirm_k=2,
            thr_v=0.0,
            read_mult=1.0,
        ),
        continuous_fast_0mv=score_mode(
            "continuous_4x_5us_ewma_0mv",
            continuous=True,
            response_s=RESPONSE_S,
            tau_bins=EWMA_TAU_BINS,
            confirm_k=CONFIRM_SAMPLES,
            thr_v=0.0,
            read_mult=READ_MULT,
        ),
        continuous_fast_3mv=score_mode(
            "continuous_4x_5us_ewma_3mv",
            continuous=True,
            response_s=RESPONSE_S,
            tau_bins=EWMA_TAU_BINS,
            confirm_k=CONFIRM_SAMPLES,
            thr_v=0.003,
            read_mult=READ_MULT,
        ),
        shutter_10us_global=dict(
            rows=1,
            period_s=10e-6,
            blind_pairs=0,
            pair_rank="40/40",
            totals_by_gate_end="16/16",
            source="shutter27.json",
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
    t = m.duplex.Tile(**spec["tile"])
    z = m.optics(b, t)

    actuation = _actuation_check(b, t, z)
    receiver = _receiver_check(b, t, z, data, prior, plan, clock)

    r_tile = z["size_m"] / 2.0
    p_read_cont = READ_MULT * t.beam()[0] * z["read_power_intercepted_w"]
    p_cmd = COMMAND_POWER_MULT * plan["command_peak_at_actuator_w"]
    thermal_ok = asdict(
        thermal.check_thermal_budget(
            power_w=p_read_cont + p_cmd,
            radius_m=r_tile,
            pulse_energy_j=p_cmd * m.PULSE,
            pulse_duration_s=m.PULSE,
            label="candidate31_tile_thermal",
        )
    )
    bleach_ok = asdict(
        thermal.check_operating_lifetime(
            bleach_yield=b.values["reporter_bleach_yield"],
            absorption_rate_s=READ_MULT * t.beam()[0] * z["absorptions_per_reporter_s"],
            required_duration_s=10.0,
        )
    )
    water_ok = {
        "read_522nm_2mm": asdict(medium.check_water_path(wavelength_nm=522.0, path_length_mm=2.0)),
        "emit_536nm_2mm": asdict(medium.check_water_path(wavelength_nm=536.0, path_length_mm=2.0)),
        "pulse_660nm_2mm": asdict(medium.check_water_path(wavelength_nm=660.0, path_length_mm=2.0)),
    }

    checks = dict(
        selective_actuation_all_gains=actuation["all_selective"],
        dual_ordered_49p8us_all_gains=actuation["all_dual_ordered"],
        roughness_le_5x_half_sphere_150mm=actuation["roughness_vs_half_sphere_150mm"] <= 5.0,
        receiver_on_time_ge_90pct=receiver["continuous_fast_0mv"]["on_time_rate"] >= 0.90,
        receiver_zero_control_fp=receiver["continuous_fast_0mv"]["control_false_calls"] == 0,
        receiver_zero_clipping=receiver["continuous_fast_0mv"]["clipped_bins"] == 0,
        thermal_budget_pass=thermal_ok["passed"],
        bleaching_10s_pass=bleach_ok["passed"],
        water_paths_pass=all(v["passed"] for v in water_ok.values()),
    )

    report = dict(
        candidate="31",
        source="simulation",
        physical_validation=False,
        physical_test_ready=False,
        scope=(
            "Conditional redesign closing the simulated capacitance and 50 us "
            "deadline bottlenecks. Physical electrode roughness, 5 us reporter, "
            "and 10 us global-shutter detector remain unbuilt/unmeasured."
        ),
        actuation=actuation,
        receiver=receiver,
        thermal=thermal_ok,
        photobleaching=bleach_ok,
        water=water_ok,
        checks=checks,
        all_simulation_checks_passed=all(checks.values()),
    )
    m.temporal.save(
        "candidate31",
        report,
        [
            Path(__file__),
            *[
                Path(x.__file__)
                for x in (
                    confirm,
                    frx,
                    load,
                    shutter,
                    c29,
                    bio_lib,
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
    print(f"Candidate 31: {sum(checks.values())}/{len(checks)} simulation checks passed")
    for k, v in checks.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    for key in ("manchester_weighted", "continuous_fast_0mv", "continuous_fast_3mv"):
        row = receiver[key]
        p50 = row["delay_s_p50_p95_max"][0] * 1e6 if row["delay_s_p50_p95_max"] else 0.0
        p95 = row["delay_s_p50_p95_max"][1] * 1e6 if row["delay_s_p50_p95_max"] else 0.0
        print(
            f"  {row['label']:28s}: on={row['on_time']}/{row['opportunities']} "
            f"({row['on_time_rate']*100:.1f}%) late={row['late']} lost={row['lost']} "
            f"ext={row['extra']} fp={row['control_false_calls']} clip={row['clipped_bins']} "
            f"p50={p50:.1f}us p95={p95:.1f}us"
        )
    return 0 if report["all_simulation_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
