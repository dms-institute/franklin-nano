"""Independent camera calibration and held-out same-site amplitude replay."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import repeat_pickup as model

from . import pickup60 as old
from .dual53 import r, s

TRAIN = (0.9, 1.0, 1.1)
TEST = (0.925, 0.975, 1.025, 1.075)
SEED = 610000


def run():
    inputs, manifest, b, t, z, read, catalog, _, _, views, _, _, blank, cal, weights, fit = (
        old.replay.sim.prepare()
    )
    nominal = {site: cmd for gain, site, mode, cmd in catalog if mode == "same" and gain == 1}
    gates = old.schedules(t)
    records = [(gain, site, nominal[site] * gain) for gain in (*TRAIN, *TEST) for site in range(2)]
    _, _, intensity = s.r.sim.tr.design()
    drive = np.vstack([cmd for _, _, cmd in records]) + read * intensity * s.c.READ_SPECTRAL_RATIO
    truth, voltage = s.tr.solve(drive, b.device.membrane_area_m2, t.exposure_s, 4)
    fraction = z["direct_per_bin"] / z["emitted_per_bin"]
    cal = dict(cal, mixing=cal["mixing"] * fraction)
    params = ((1, 0.85, 0.0), t.read_noise_e, t.well_e)
    samples = defaultdict(list)
    rows = []
    totals = defaultdict(Counter)
    coefs = None
    for i, (gain, site, cmd) in enumerate(records):
        training = gain in TRAIN
        if not training and coefs is None:
            coefs = model.fit(samples)
        pair = slice(2 * i, 2 * i + 2)
        events = [a.tolist() for a in truth[pair]]
        gate = gates[site, "same"]
        signals = [
            s.emission(b, t, z, read, cmd, v)
            for v in (voltage[pair], np.full_like(voltage[pair], -0.065))
        ]
        ids = np.arange(cmd.shape[1])
        for k in range(4):
            phases = np.array([k, k + 1]) / 4
            ends = (ids[None, :] + phases[:, None]) * t.exposure_s

            def expose(a, q):
                return a if q == 1 else s.c.rx.exposures(a, q)

            scheduled = np.array([expose(gate, q) for q in phases])
            stray = [
                t.background_e
                + t.leakage_e * expose(cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), q)
                for q in phases
            ]
            light = [
                [expose(mat @ signal * fraction, q) for mat, q in zip(views, phases, strict=True)]
                for signal in signals
            ]
            for rep in range(16):
                captures = []
                for flat in (0, 1):
                    frames = []
                    blanks = []
                    for view in range(2):
                        rng = np.random.default_rng([SEED, i, k, rep, flat, view])
                        dark, _ = old.replay.sim.d.acquire(rng, 0.0, blank, *params)
                        frame, _ = old.replay.sim.d.acquire(
                            rng, light[flat][view], stray[view], *params
                        )
                        frames.append(frame)
                        blanks.append(dark)
                    captures.append((np.array(frames), np.array(blanks)))
                if training:
                    for camera in range(2):
                        key = camera, site
                        features, start = model.features(captures[0][0][key], scheduled[key])
                        trace = captures[1][0][key]
                        # Contrast against adjacent dark-command samples on both sides.
                        on = np.flatnonzero((scheduled[key] == 1) & (ids >= start))
                        off = on[-1] + 2
                        level = (
                            trace[on].mean()
                            - (trace[start - 24 : start].mean() + trace[off : off + 24].mean()) / 2
                        )
                        samples[key].append([*features, level])
                    continue
                for flat, (frames, blanks) in enumerate(captures):
                    expected = [[], []] if flat else events
                    target = (
                        np.full_like(voltage[pair, 1:], -0.065)
                        if flat
                        else phases.mean() * voltage[pair, 1:]
                        + (1 - phases.mean()) * voltage[pair, :-1]
                    )
                    for method, correct in (
                        ("prior", old.pulse_background.correct),
                        ("repeat", partial(model.correct, coefs=coefs)),
                    ):
                        calls, decoded = old.decode(
                            frames,
                            blanks,
                            ends,
                            gate,
                            t,
                            cal,
                            weights,
                            fit["threshold_v"],
                            correct=correct,
                        )
                        score = r.score(expected, calls)
                        score.update(old.replay.errors(decoded, target, r.timing.QUIET))
                        if not flat:
                            score["joint_clean"] = int(
                                old.actuated(expected, "same", site) and score["clean"]
                            )
                        totals[method + ("_flat" if flat else "")].update(score)
                        rows.append(
                            dict(
                                case=i,
                                phase=k / 4,
                                site=site,
                                gain=gain,
                                mode="same",
                                rep=rep,
                                method=method,
                                group="flat" if flat else "simulated",
                                truth_s=expected,
                                calls_s=calls,
                                score=score,
                            )
                        )
    for method in ("repeat", "prior"):
        old.check_controls([row for row in rows if row["method"] == method])
    for counts in totals.values():
        counts["rmse_v"] = (counts["squared_v"] / counts["samples"]) ** 0.5
    report = dict(
        source="Synthetic repeat calibration and held-out amplitudes",
        physical_test_ready=False,
        train=TRAIN,
        test=TEST,
        seed=SEED,
        coefficients=coefs.tolist(),
        training_samples_per_detector=len(samples[0, 0]),
        deadline_s=r.LIMIT,
        totals=totals,
        rows=rows,
    )
    s.r.m.temporal.save(
        "repeat61",
        report,
        [
            Path(__file__),
            Path(model.__file__),
            Path(old.__file__),
            Path(old.replay.__file__),
            Path(old.replay.sim.__file__),
            Path(s.tr.__file__),
            Path(s.__file__),
            Path(r.__file__),
            Path(old.pulse_background.__file__),
            *inputs,
            manifest,
            s.tr.MODEL,
            r.root / "pickup60.json",
        ],
    )
    print(totals)


if __name__ == "__main__":
    run()
