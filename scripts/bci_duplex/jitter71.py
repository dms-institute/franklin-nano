"""Paired-jitter failure breakdown and channel-count scaling study (Candidate 71).

Decomposes the 81/320 paired failures in timing67.json into:
1. Neuron-side stochastic channel-switching gap failures (outside 25-75 us),
2. Receiver individual-event latency/count failures,
3. Receiver delivery-gap failures (where individual events passed).

Then sweeps channels_per_copy in {16, 32, 64} at matched total conductance
inside the same 250-copy, 200 nm circle layout to quantify how channel shot
noise scales with channel population (expected ~1/sqrt(N)) and area budget.

Simulation only: physical_validation and physical_test_ready remain False.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import channel_noise as noise

from . import noise65 as n65
from .local63 import copy_layout, cr, old, r, s

SCALING_POINTS = ((16, 1.0), (32, 0.5), (64, 0.25))


def timing67_breakdown(timing_report: dict) -> dict:
    """Decompose paired command failures in timing67 into disjoint root causes."""
    rows = timing_report["rows"]
    total = len(rows)
    orig_pass = sum(1 for row in rows if row["original"])
    strict_pass = sum(1 for row in rows if row["strict"])
    neuron_gap_fail = sum(
        1
        for row in rows
        if row["actual_gap_s"] is None or not (25e-6 <= row["actual_gap_s"] <= 75e-6)
    )
    rx_event_fail = sum(
        1
        for row in rows
        if row["actual_gap_s"] is not None
        and (25e-6 <= row["actual_gap_s"] <= 75e-6)
        and not row["original"]
    )
    delivery_gap_only_fail = sum(1 for row in rows if row["original"] and not row["strict"])
    if neuron_gap_fail + rx_event_fail + delivery_gap_only_fail != total - strict_pass:
        raise ArithmeticError("Failure breakdown does not partition timing67 failures")
    return dict(
        total_paired_records=total,
        original_pass=orig_pass,
        strict_pass=strict_pass,
        total_failures=total - strict_pass,
        neuron_gap_failures=neuron_gap_fail,
        receiver_event_failures=rx_event_fail,
        delivery_gap_only_failures=delivery_gap_only_fail,
    )


def run() -> int:
    root = r.root
    paths = [root / "layout57.json", root / "noise65.json", root / "timing67.json", s.tr.MODEL]
    layout, _, timing, geo = map(s.c.r.audit, paths)
    breakdown = timing67_breakdown(timing)

    b, t, intensity = s.r.sim.tr.design()
    xy = copy_layout.lattice(layout["copies_per_site"]) * layout["pitch_m"]
    field = cr.fields(xy, layout["radius_m"], t)
    catalog = [
        (i, gain, site, mode, cmd)
        for i, (gain, site, mode, cmd) in enumerate(
            s.tr.cases(t, np.array(layout["beam"]) * layout["command_multiplier"])
        )
        if mode in ("close", "quiet")
    ]
    read = geo["matched_read"] * intensity * s.c.READ_SPECTRAL_RATIO
    area = b.device.membrane_area_m2
    circle_nm2 = math.pi * (layout["radius_m"] * 1e9) ** 2
    rep_area_nm2 = layout["reporters_per_copy"] * 4.0  # 2 nm x 2 nm modeled reporter footprint

    sweep = []
    base_std_us = None
    for per, g_scale in SCALING_POINTS:
        ch = s.c.ca.LightGatedChannel(single_conductance_s=100e-15 * g_scale)
        density = ch.max_conductance_density_s_m2(1, area)
        pair_ok = pair_tot = quiet_ok = quiet_tot = 0
        gaps_us = []
        for i, _, site, mode, cmd in catalog:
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
                        read * profile / profile.mean(),
                        per,
                        t.exposure_s,
                        8,
                    )
            v = s.tr.solver.integrate(counts * density, t.exposure_s / 4, ch.reversal_v)
            clock = np.arange(v.shape[1]) * t.exposure_s / 4
            events = [
                [x * 1e-3 for x in s.tr.neuron.upstroke_times(clock * 1e3, row * 1e3)] for row in v
            ]
            for rep in range(n65.TRIALS):
                truth = events[2 * rep : 2 * rep + 2]
                ok = old.actuated(truth, mode, site)
                if mode == "close":
                    pair_ok += int(ok)
                    pair_tot += 1
                    if len(truth[0]) == 1 and len(truth[1]) == 1:
                        gaps_us.append((truth[1 - site][0] - truth[site][0]) * 1e6)
                else:
                    quiet_ok += int(ok)
                    quiet_tot += 1
        std_us = float(np.std(gaps_us))
        if base_std_us is None:
            base_std_us = std_us
        ch_area_nm2 = per * ch.footprint_m2 * 1e18
        active_frac = (rep_area_nm2 + ch_area_nm2) / circle_nm2
        row = dict(
            channels_per_copy=per,
            channels_per_site=per * len(xy),
            single_conductance_fS=100.0 * g_scale,
            channel_area_nm2=ch_area_nm2,
            active_fraction_of_200nm_circle=active_frac,
            quiet_pass=quiet_ok,
            quiet_total=quiet_tot,
            pairs_pass=pair_ok,
            pairs_total=pair_tot,
            pair_pass_rate=pair_ok / pair_tot,
            gap_min_us=float(min(gaps_us)),
            gap_max_us=float(max(gaps_us)),
            gap_std_us=std_us,
            std_ratio_vs_16=std_us / base_std_us,
        )
        sweep.append(row)
        print(
            f"per={per:2d} g={100 * g_scale:5.1f}fS: quiet={quiet_ok}/{quiet_tot} "
            f"pairs={pair_ok}/{pair_tot} ({100 * pair_ok / pair_tot:.1f}%) "
            f"gap=[{min(gaps_us):.2f}, {max(gaps_us):.2f}] us std={std_us:.2f} us "
            f"active={active_frac * 100:.2f}%",
            flush=True,
        )

    report = dict(
        source="Paired failure breakdown and stochastic channel-count scaling study",
        physical_validation=False,
        physical_test_ready=False,
        assumed_material=True,
        timing67_breakdown=breakdown,
        scaling_sweep=sweep,
        monotone_std_reduction=all(
            sweep[k + 1]["gap_std_us"] < sweep[k]["gap_std_us"] for k in range(len(sweep) - 1)
        ),
        monotone_pair_pass_improvement=all(
            sweep[k + 1]["pairs_pass"] >= sweep[k]["pairs_pass"] for k in range(len(sweep) - 1)
        ),
    )
    s.r.m.temporal.save(
        "jitter71",
        report,
        [
            *paths,
            Path(__file__),
            Path(noise.__file__),
            Path(n65.__file__),
            Path(cr.__file__),
            Path(s.c.ca.__file__),
            Path(old.__file__),
            Path(s.tr.__file__),
            Path(s.tr.solver.__file__),
            Path(s.tr.neuron.__file__),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
