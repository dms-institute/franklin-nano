"""Full coupled neuron + dual-camera receiver replay at 16, 32, 64 ch/copy (Candidate 72).

Extends the neuron-only channel-count scaling study (jitter71) through the full
frozen dual-camera optical receiver and timing67 strict 25-75 us delivery-gap
scoring across all 320 paired command captures (10 paired cases x 8 stochastic
channel trajectories x 4 camera phases) plus quiet controls.

At per=16 (100 fS), this script asserts an exact match against timing67.json
(254/320 original, 239/320 strict, 241/320 interpolated) before evaluating
per=32 (50 fS) and per=64 (25 fS) under identical optical seeds and calibration.

Simulation only: physical_validation and physical_test_ready remain False.
"""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import channel_noise as noise
from franklin_nano.simulation.optical_link import interval_timing as it

from . import noise65 as n65
from . import readout64 as y
from . import timing67 as t67
from .local63 import copy_layout, cr, old, r, s

SCALING_POINTS: tuple[tuple[int, float], ...] = ((16, 1.0), (32, 0.5), (64, 0.25))
PHASES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)


def _integrate_scaled(counts: np.ndarray, t, area: float, channel) -> tuple[list, np.ndarray]:
    """Integrate two-site membrane voltage and return spike times + per-exposure means."""
    density = channel.max_conductance_density_s_m2(1, area)
    steps = 4
    v = s.tr.solver.integrate(counts * density, t.exposure_s / steps, channel.reversal_v)
    clock = np.arange(v.shape[1]) * t.exposure_s / steps
    events = [
        [x * 1e-3 for x in s.tr.neuron.upstroke_times(clock * 1e3, row * 1e3)] for row in v
    ]
    mean = ((v[:, 1:] + v[:, :-1]) / 2).reshape(len(v), -1, steps).mean(axis=2)
    return events, mean


def _evaluate_point(
    *,
    per: int,
    g_scale: float,
    b,
    t,
    z,
    read_stim: float,
    read_opt: float,
    field: np.ndarray,
    matrices: np.ndarray,
    cal,
    weights: np.ndarray,
    level: float,
    correction,
    gates: dict,
    catalog: list,
    xy: np.ndarray,
    circle_nm2: float,
    rep_area_nm2: float,
) -> dict:
    """Run full coupled neuron + dual-camera receiver replay for one channel count."""
    ch = s.c.ca.LightGatedChannel(single_conductance_s=100e-15 * g_scale)
    area = b.device.membrane_area_m2
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    params = ((1, 0.85, 0.0), t.read_noise_e, t.well_e)

    total_paired = 0
    orig_pass = 0
    strict_pass = 0
    est_pass = 0
    neuron_gap_fail = 0
    rx_event_fail = 0
    delivery_gap_only_fail = 0
    quiet_neuron_pass = 0
    quiet_rx_pass = 0
    quiet_total = 0
    delivery_gaps_us: list[float] = []

    for i, (_gain, site, mode, cmd) in enumerate(catalog):
        if mode not in ("close", "quiet"):
            continue
        beams = cr.sources(field, cmd)
        counts = np.empty((n65.TRIALS * 2, 8 * cmd.shape[1] + 1), np.int32)
        for j in range(2):
            profile = field[j, :, j]
            for rep in range(n65.TRIALS):
                rng = np.random.default_rng([n65.SEED, i, rep, j])
                counts[2 * rep + j] = noise.counts(
                    rng,
                    ch,
                    field[j],
                    beams,
                    read_stim * profile / profile.mean(),
                    per,
                    t.exposure_s,
                    8,
                )
        events, mean_v = _integrate_scaled(counts, t, area, ch)
        photons, _ = y.project(b, t, z, field, matrices, read_opt, cmd)
        ids = np.arange(cmd.shape[1])

        for rep in range(n65.TRIALS):
            truth = events[2 * rep : 2 * rep + 2]
            voltage = mean_v[2 * rep : 2 * rep + 2]
            light = (photons * (1 + s.r.m.duplex.contrast(voltage, b.device, t))).sum(axis=2)

            for phase in PHASES:
                k = int(phase * 4)
                phases = np.array([k, k + 1]) / 4
                ends = (ids[None, :] + phases[:, None]) * t.exposure_s

                def expose(a, q):
                    return a if q == 1 else s.c.rx.exposures(a, q)

                frames = []
                blanks = []
                for view, q in enumerate(phases):
                    rng = np.random.default_rng([old.replay.SEED, i, k, rep, view, 0])
                    dark, _ = old.replay.sim.d.acquire(rng, 0.0, blank, *params)
                    stray = t.background_e + t.leakage_e * expose(
                        cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), q
                    )
                    frame, _ = old.replay.sim.d.acquire(rng, expose(light[view], q), stray, *params)
                    frames.append(frame)
                    blanks.append(dark)

                calls, decoded = old.decode(
                    frames,
                    blanks,
                    ends,
                    gates[site, mode],
                    t,
                    cal,
                    weights,
                    level,
                    correct=correction,
                )
                act_ok = bool(old.actuated(truth, mode, site))
                ev_ok = bool(y.event_score(truth, calls)["clean"])
                ok = act_ok and ev_ok

                if mode == "quiet":
                    quiet_total += 1
                    quiet_neuron_pass += int(act_ok)
                    quiet_rx_pass += int(ok)
                    continue

                total_paired += 1
                available = ends.max(axis=0)[r.timing.QUIET + len(weights) :] + r.timing.LATENCY
                estimates = []
                for trace, port_calls in zip(decoded, calls, strict=True):
                    filtered = np.convolve(trace[r.timing.QUIET :], weights[::-1], "valid")
                    estimates.append(it.crossings(filtered, available, port_calls, level))

                strict = ok and t67.accepted(calls, site)
                interpolated = ok and t67.accepted(estimates, site)
                orig_pass += int(ok)
                strict_pass += int(strict)
                est_pass += int(interpolated)

                actual_g = t67.gap(truth, site)
                deliv_g = t67.gap(calls, site)
                if deliv_g is not None:
                    delivery_gaps_us.append(deliv_g * 1e6)

                if actual_g is None or not (25e-6 <= actual_g <= 75e-6):
                    neuron_gap_fail += 1
                elif not ok:
                    rx_event_fail += 1
                elif not strict:
                    delivery_gap_only_fail += 1

    if neuron_gap_fail + rx_event_fail + delivery_gap_only_fail != total_paired - strict_pass:
        raise ArithmeticError("Coupled failure breakdown does not partition strict failures")

    ch_area_nm2 = per * ch.footprint_m2 * 1e18
    active_frac = (rep_area_nm2 + ch_area_nm2) / circle_nm2
    return dict(
        channels_per_copy=per,
        channels_per_site=per * len(xy),
        single_conductance_fS=100.0 * g_scale,
        channel_area_nm2=ch_area_nm2,
        active_area_nm2=rep_area_nm2 + ch_area_nm2,
        active_fraction_of_200nm_circle=active_frac,
        paired_total=total_paired,
        paired_original_pass=orig_pass,
        paired_strict_pass=strict_pass,
        paired_strict_rate=strict_pass / total_paired,
        paired_estimated_pass=est_pass,
        paired_estimated_rate=est_pass / total_paired,
        failure_breakdown=dict(
            total_failures=total_paired - strict_pass,
            neuron_gap_failures=neuron_gap_fail,
            receiver_event_failures=rx_event_fail,
            delivery_gap_only_failures=delivery_gap_only_fail,
        ),
        delivery_gap_min_us=float(min(delivery_gaps_us)) if delivery_gaps_us else None,
        delivery_gap_max_us=float(max(delivery_gaps_us)) if delivery_gaps_us else None,
        delivery_gap_std_us=float(np.std(delivery_gaps_us)) if delivery_gaps_us else None,
        quiet_total=quiet_total,
        quiet_neuron_pass=quiet_neuron_pass,
        quiet_rx_pass=quiet_rx_pass,
    )


def run() -> int:
    root = r.root
    paths = [
        root / "layout57.json",
        root / "repeat61.json",
        root / "optics49.json",
        root / "timing36.json",
        root / "timing67.json",
        s.tr.MODEL,
    ]
    layout, trained, fit, timing, baseline67, geo = map(s.c.r.audit, paths)
    b, t, intensity = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)
    xy = copy_layout.lattice(layout["copies_per_site"]) * layout["pitch_m"]
    radius = layout["radius_m"]
    field = cr.fields(xy, radius, t)
    drift = b.values["drift_rms_m"]
    shifts = [drift, drift + (t.spacing_m - s.c.PATCH_DIAMETER_M) / 2]
    matrices = np.array([y.lc.collection(b.scope, t, xy, radius, d) for d in shifts])
    read_opt = geo["matched_read"]
    read_stim = read_opt * intensity * s.c.READ_SPECTRAL_RATIO
    cal, weights, level, _ = y.old_calibration(t, timing, fit, xy, radius, z, read_opt)
    correction = partial(y.model.correct, coefs=np.array(trained["coefficients"]))
    gates = old.schedules(t)
    catalog = list(s.tr.cases(t, np.array(layout["beam"]) * layout["command_multiplier"]))
    circle_nm2 = math.pi * (radius * 1e9) ** 2
    rep_area_nm2 = layout["reporters_per_copy"] * 4.0

    sweep = []
    for per, g_scale in SCALING_POINTS:
        row = _evaluate_point(
            per=per,
            g_scale=g_scale,
            b=b,
            t=t,
            z=z,
            read_stim=read_stim,
            read_opt=read_opt,
            field=field,
            matrices=matrices,
            cal=cal,
            weights=weights,
            level=level,
            correction=correction,
            gates=gates,
            catalog=catalog,
            xy=xy,
            circle_nm2=circle_nm2,
            rep_area_nm2=rep_area_nm2,
        )
        sweep.append(row)
        fb = row["failure_breakdown"]
        print(
            f"per={per:2d} g={100 * g_scale:5.1f}fS: "
            f"strict={row['paired_strict_pass']}/{row['paired_total']} "
            f"({100 * row['paired_strict_rate']:.1f}%) "
            f"orig={row['paired_original_pass']}/{row['paired_total']} "
            f"est={row['paired_estimated_pass']}/{row['paired_total']} "
            f"fail[neuron={fb['neuron_gap_failures']} rx={fb['receiver_event_failures']} "
            f"gap={fb['delivery_gap_only_failures']}] "
            f"quiet={row['quiet_rx_pass']}/{row['quiet_total']}",
            flush=True,
        )

    base = sweep[0]
    expected_base = baseline67["totals"]
    baseline_matches_timing67 = (
        base["paired_total"] == expected_base["paired"]
        and base["paired_original_pass"] == expected_base["paired_original"]
        and base["paired_strict_pass"] == expected_base["paired_strict"]
        and base["paired_estimated_pass"] == expected_base["paired_estimated"]
    )
    if not baseline_matches_timing67:
        raise ArithmeticError(
            f"16-channel coupled baseline {base} does not match timing67 {expected_base}"
        )

    report = dict(
        source="Full coupled neuron + dual-camera optical receiver replay across channel counts",
        physical_validation=False,
        physical_test_ready=False,
        assumed_material=True,
        baseline_matches_timing67=baseline_matches_timing67,
        sweep=sweep,
        monotone_strict_improvement=all(
            sweep[k + 1]["paired_strict_pass"] >= sweep[k]["paired_strict_pass"]
            for k in range(len(sweep) - 1)
        ),
        all_quiet_controls_clean=all(
            row["quiet_rx_pass"] == row["quiet_total"] for row in sweep
        ),
    )
    s.r.m.temporal.save(
        "coupled72",
        report,
        [
            *paths,
            Path(__file__),
            Path(noise.__file__),
            Path(it.__file__),
            Path(n65.__file__),
            Path(y.__file__),
            Path(t67.__file__),
            Path(cr.__file__),
            Path(s.c.ca.__file__),
            Path(old.__file__),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
