"""Full-length inert optical false-call controls with frozen camera-only correction."""

from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import beta

from . import readout64 as y
from .readout64 import old, r, s

SEED = 680000
BLOCKS = 512
MODES = ("off", "A", "B")


def upper_bound(failures, total):
    """One-sided Clopper-Pearson upper limit with six simultaneous checks."""
    if not 0 <= failures <= total or total < 1:
        raise ValueError("Invalid block count")
    return (
        1.0
        if failures == total
        else float(beta.ppf(1 - 0.05 / (2 * len(MODES)), failures + 1, total - failures))
    )


def run():
    paths = [
        r.root / name
        for name in ("repeat61.json", "layout57.json", "optics49.json", "timing36.json")
    ]
    trained, layout, fit, timing = map(s.c.r.audit, paths)
    correction = partial(y.model.correct, coefs=np.array(trained["coefficients"]))
    b, t, _ = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)
    read = s.c.r.audit(s.tr.MODEL)["matched_read"]
    xy = y.copy_layout.lattice(layout["copies_per_site"]) * layout["pitch_m"]
    radius = layout["radius_m"]
    field = y.cr.fields(xy, radius, t)
    drift = b.values["drift_rms_m"]
    shifts = [drift, drift + (t.spacing_m - s.c.PATCH_DIAMETER_M) / 2]
    matrices = np.array([y.lc.collection(b.scope, t, xy, radius, d) for d in shifts])
    cal, weights, level, _ = y.old_calibration(t, timing, fit, xy, radius, z, read)
    pre = r.timing.QUIET + len(weights)
    frames_per_block = round(0.1 / t.exposure_s)
    if abs(frames_per_block * t.exposure_s - 0.1) > 1e-12:
        raise ValueError("Block does not fit clock")
    ids = np.arange(pre + frames_per_block)
    catalog = s.tr.cases(t, np.array(layout["beam"]) * layout["command_multiplier"])
    commands = {site: cmd for gain, site, mode, cmd in catalog if mode == "same" and gain == 1}
    gates = old.schedules(t)
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    params = ((1, 0.85, 0.0), t.read_noise_e, t.well_e)
    report = {}
    for index, name in enumerate(MODES):
        cmd = np.zeros((2, len(ids)))
        gate = np.zeros_like(cmd)
        if index:
            source = commands[index - 1]
            span = slice(pre, pre + source.shape[1])
            cmd[:, span] = source
            gate[:, span] = gates[index - 1, "same"]
        photons, _ = y.project(b, t, z, field, matrices, read, cmd)
        light = (photons * (1 + s.r.m.duplex.contrast(np.full_like(cmd, -0.065), b.device, t))).sum(
            axis=2
        )
        failures = [[], []]
        peak = 0
        for rep in range(BLOCKS):
            # Randomize start phase independently per block, preserving a quarter-frame skew.
            phase = np.random.default_rng([SEED, index, rep, 2]).uniform(0, 0.75)
            phases = np.array([phase, phase + 0.25])
            ends = (ids[None, :] + phases[:, None]) * t.exposure_s
            frames = []
            blanks = []
            for view, q in enumerate(phases):
                rng = np.random.default_rng([SEED, index, rep, view])
                dark, _ = old.replay.sim.d.acquire(rng, 0.0, blank, *params)
                stray = t.background_e + t.leakage_e * s.c.rx.exposures(
                    cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), q
                )
                frame, value = old.replay.sim.d.acquire(
                    rng, s.c.rx.exposures(light[view], q), stray, *params
                )
                peak = max(peak, value)
                frames.append(frame)
                blanks.append(dark)
            calls, _ = old.decode(
                frames, blanks, ends, gate, t, cal, weights, level, correct=correction
            )
            origin = ends[:, pre].max() + r.timing.LATENCY
            for j, ts in enumerate(calls):
                if ts:
                    failures[j].append(dict(block=rep, calls_s=[v - origin for v in ts]))
        report[name] = dict(
            peak_e=peak,
            ports={
                port: dict(
                    failed_blocks=len(rows),
                    failures=rows,
                    upper_probability=upper_bound(len(rows), BLOCKS),
                )
                for port, rows in zip("AB", failures, strict=True)
            },
        )
        print(name, [len(x) for x in failures], peak, flush=True)
    result = dict(
        source="Synthetic fixed-voltage 100 ms controls",
        physical_test_ready=False,
        blocks_per_condition=BLOCKS,
        seed=SEED,
        frame_period_s=t.exposure_s,
        pre_frames=pre,
        scored_frames=frames_per_block,
        conditions=report,
    )
    s.r.m.temporal.save(
        "quiet68",
        result,
        [
            *paths,
            Path(__file__),
            Path(y.__file__),
            Path(old.__file__),
            Path(r.__file__),
            Path(y.model.__file__),
            Path(old.replay.sim.d.__file__),
            Path(y.lc.__file__),
            s.tr.MODEL,
            r.root / "receiver35" / "manifest.json",
        ],
    )


if __name__ == "__main__":
    run()
