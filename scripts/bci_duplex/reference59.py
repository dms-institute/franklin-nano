"""Full-catalog two-view synthetic readout with finite background references."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import dual_frame

from . import discrete58 as sim
from .dual53 import r, s

SEED = 590000


def subtract(frames, references, blanks):
    """Remove measured stray light, leaving the baseline expected by raw_voltage."""
    frames, references, blanks = map(lambda a: np.asarray(a, float), (frames, references, blanks))
    if (
        frames.ndim != 3
        or frames.shape[:2] != (2, 2)
        or references.shape != frames.shape
        or blanks.shape != (2, 2, 2, 256)
        or not all(np.isfinite(x).all() for x in (frames, references, blanks))
    ):
        raise ValueError("Invalid reference capture")
    return frames - references + blanks[:, 0].mean(-1, keepdims=True)


def errors(decoded, target, pre):
    if decoded.shape != target.shape or not 0 < pre < decoded.shape[1]:
        raise ValueError("Invalid calibration interval")
    diff = (decoded[:, pre:] - target[:, pre:]) ** 2
    active = target[:, pre:] > -0.04
    return dict(
        samples=diff.size,
        squared_v=float(diff.sum()),
        active_samples=int(active.sum()),
        active_squared_v=float(diff[active].sum()),
    )


def run(*, observe=None):
    (
        inputs,
        manifest,
        b,
        t,
        z,
        read,
        catalog,
        truth,
        voltage,
        views,
        offset,
        _,
        blank,
        cal,
        weights,
        fit,
    ) = sim.prepare()
    baseline = s.c.r.audit(r.root / "discrete58.json")
    if baseline["skew_s"] != t.exposure_s / 4 or baseline["offset_m"] != offset:
        raise ValueError("Changed registration")
    direct = z["direct_per_bin"] / z["emitted_per_bin"]
    if not np.isclose(
        1 - direct, z["memory_input_per_bin"] / z["emitted_per_bin"], atol=1e-12, rtol=0
    ):
        raise ValueError("Unbalanced storage split")
    cal = dict(cal, mixing=cal["mixing"] * direct)
    totals = defaultdict(Counter)
    by_mode = defaultdict(Counter)
    rows = []
    incident = []
    params = ((1, 0.85, 0.0), t.read_noise_e, t.well_e)
    for i, (gain, site, mode, cmd) in enumerate(catalog):
        pair = slice(2 * i, 2 * i + 2)
        base = cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0])
        ids = np.arange(cmd.shape[1])
        for flat in (False, True):
            v = np.full_like(voltage[pair], -0.065) if flat else voltage[pair]
            events = [[], []] if flat else [a.tolist() for a in truth[pair]]
            emission = s.emission(b, t, z, read, cmd, v)
            if not flat:
                incident.append(emission.T * z["memory_input_per_bin"])
            for k in range(4):
                phases = np.array([k, k + 1]) / 4
                ends = (ids[None, :] + phases[:, None]) * t.exposure_s

                def expose(x, q):
                    return x if q == 1 else s.c.rx.exposures(x, q)

                stray = [t.background_e + t.leakage_e * expose(base, q) for q in phases]
                signals = [
                    expose(mat @ emission * direct, q) for mat, q in zip(views, phases, strict=True)
                ]
                target = phases.mean() * v[:, 1:] + (1 - phases.mean()) * v[:, :-1]
                for rep in range(8):
                    frames = []
                    refs = []
                    blanks = []
                    for view in range(2):
                        key = [SEED, i, k, rep, view]
                        rng = np.random.default_rng([*key, int(flat)])
                        dark, _ = sim.d.acquire(rng, 0.0, blank, *params)
                        frame, _ = sim.d.acquire(rng, signals[view], stray[view], *params)
                        reference, _ = sim.d.acquire(
                            np.random.default_rng([*key, 2]), 0.0, stray[view], *params
                        )
                        frames.append(frame)
                        refs.append(reference)
                        blanks.append(dark)
                    if observe is not None:
                        observe(
                            i,
                            gain,
                            site,
                            mode,
                            k,
                            rep,
                            flat,
                            frames,
                            blanks,
                            ends,
                            t,
                            cal,
                            weights,
                            fit["threshold_v"],
                            events,
                            target,
                        )
                    for label, stream in (
                        ("none", frames),
                        ("matched", subtract(frames, refs, blanks)),
                    ):
                        group = label + ("_flat" if flat else "")
                        counts, end = dual_frame.merge(
                            stream,
                            [ids, ids],
                            ends,
                            np.zeros((2, 2, len(ids)), bool),
                            ("AB", "AB"),
                            t.exposure_s,
                            ids,
                        )
                        args = (counts, np.zeros_like(counts), np.sum(blanks, axis=0), cal)
                        calls = r.weighted(*args, end, weights, fit["threshold_v"])
                        score = r.score(events, calls)
                        score.update(errors(r.raw_voltage(*args), target, r.timing.QUIET))
                        totals[group].update(score)
                        by_mode[group + "_" + mode].update(score)
                        rows.append(
                            dict(
                                case=i,
                                gain=gain,
                                site=site,
                                mode=mode,
                                phase=k / 4,
                                rep=rep,
                                group=group,
                                truth_s=events,
                                calls_s=calls,
                                score=score,
                            )
                        )
    for counts in [*totals.values(), *by_mode.values()]:
        counts["rmse_v"] = (counts["squared_v"] / counts["samples"]) ** 0.5
        if counts["active_samples"]:
            counts["active_rmse_v"] = (counts["active_squared_v"] / counts["active_samples"]) ** 0.5
    storage = s.r.sim.memory(np.array(incident), t.exposure_s)
    if storage["max_abs_photon_residual"] > 1e-4:
        raise ArithmeticError("Storage photon accounting failed")
    report = dict(
        source="Synthetic two-site replay, matched stray-light references assumed",
        physical_test_ready=False,
        seed=SEED,
        direct_fraction=direct,
        calibration_s=r.timing.QUIET * t.exposure_s,
        deadline_s=r.LIMIT,
        storage=storage,
        totals=totals,
        by_mode=by_mode,
        rows=rows,
    )
    s.r.m.temporal.save(
        "reference59",
        report,
        [
            Path(__file__),
            Path(sim.__file__),
            Path(sim.d.__file__),
            Path(r.__file__),
            Path(s.r.sim.__file__),
            Path(s.c.optical_memory.__file__),
            Path(s.__file__),
            Path(dual_frame.__file__),
            *inputs,
            manifest,
            s.tr.MODEL,
            r.root / "discrete58.json",
        ],
    )
    for name, result in totals.items():
        print(name, dict(result))


if __name__ == "__main__":
    run()
