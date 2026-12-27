"""Compare the fixture and alternative exposure clocks with the two-site code."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import exposure_matrix as em
from franklin_nano.simulation.optical_link import shutter

from .recovery23 import audit, m

PS = 10**12


def ticks(seconds):
    value = round(seconds * PS)
    if not np.isclose(value / PS, seconds, atol=1e-18, rtol=0):
        raise ValueError("Clock cannot be represented in picoseconds")
    return value


def run():
    inputs = [m.ROOT / name for name in ("camera23.json", "pickup23.json", "preflight23.json")]
    spec, pickup, plan = map(audit, inputs)
    bins = spec["planned"]["bins"]
    dt = ticks(spec["bin_s"])
    gate = ticks(pickup["gate_s"])
    if gate != dt * pickup["bins"] or spec["frame_period_s"] != spec["exposure_s"]:
        raise ValueError("Need compatible gates and full duty fixture")
    cases = []
    for name, rows, line, period in [
        ("fixture", spec["rows"], ticks(spec["line_s"]), ticks(spec["frame_period_s"])),
        ("gate_camera", 1, 0, gate),
        ("bin_camera", 1, 0, dt),
    ]:
        bounds = shutter.blind_range(rows, line, period, bins, dt) if period >= 2 * dt else None
        phases = {0, period // 2, period}
        if bounds:
            phases.update((bounds["best_phase_twice"], bounds["worst_phase_twice"]))
        results = []
        for phase in sorted(phases):
            a, ends = shutter.windows(rows, 2 * line, 2 * period, 2 * period, bins, 2 * dt, phase)
            diag = em.diagnostics(a)
            if name == "fixture" and phase == 0 and diag != spec["planned"]:
                raise ArithmeticError("Fixture mismatch")
            matrix = a[:, ::2] - a[:, 1::2]
            rank = int(np.linalg.matrix_rank(matrix, tol=1e-9))
            blind = len(diag["blind_pairs"])
            if bounds and not bounds["minimum"] <= blind <= bounds["maximum"]:
                raise ArithmeticError("Exposure replay disagrees with phase sweep")
            results.append(
                dict(
                    causal_read_noise_gain=shutter.causal_noise_gain(
                        bins, pickup["bins"], phase / (2 * dt)
                    )
                    if period == dt and rows == 1
                    else None,
                    phase_s=phase / (2 * PS),
                    bin_rank=diag["rank"],
                    pair_rank=rank,
                    blind_pairs=diag["blind_pairs"],
                    indistinguishable_patterns_at_least=2**blind,
                    **shutter.gate_screen(a, ends, 2 * dt, pickup["bins"]),
                )
            )
            print(
                name,
                phase / (2 * PS),
                diag["rank"],
                rank,
                blind,
                results[-1]["offline"],
                results[-1]["by_gate_end"],
            )
        cases.append(
            dict(
                name=name,
                rows=rows,
                line_s=line / PS,
                period_s=period / PS,
                exact_blind_range=None
                if bounds is None
                else [bounds["minimum"], bounds["maximum"]],
                samples=results,
            )
        )
    m.temporal.save(
        "shutter27",
        dict(
            candidate="27",
            source="simulation",
            physical_test_ready=False,
            scope="Independent rows, isolated write, no readout latency",
            unresolved_settings=plan["fixture_overrides"],
            bin_s=dt / PS,
            gate_s=gate / PS,
            bins=bins,
            cases=cases,
        ),
        [
            Path(__file__),
            Path(em.__file__),
            Path(shutter.__file__),
            Path(m.temporal.__file__),
            *inputs,
        ],
    )


if __name__ == "__main__":
    run()
