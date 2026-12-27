"""Stress dual-camera timing and spatial registration on archived responses."""

import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import dual_frame

from . import dual53 as d
from .dual53 import r, s


def run():
    inputs = [
        r.root / name
        for name in ("optics49.json", "timing36.json", "dual53_530000.json", "dual53_530001.json")
    ]
    fit, timing, *archives = map(s.c.r.audit, inputs)
    manifest = r.root / "receiver35" / "manifest.json"
    ref = json.loads(manifest.read_bytes())
    if str(manifest) not in timing["source_sha256"] or ref["kit_sha256"] != timing["kit_sha256"]:
        raise ValueError("Calibration mismatch")
    data = s.c.r.audit(s.tr.SOURCE)
    geo = s.c.r.audit(s.tr.MODEL)
    b, t, _ = s.r.sim.tr.design()
    if b.scope.optical_transmission != 0.5 or t.memory_fraction != 0.2:
        raise ValueError("Reference changed")
    z = s.r.m.optics(b, t)
    read = geo["matched_read"]
    mix = np.array(geo["matched_mixing"]) / (1 - t.memory_fraction)
    drift = b.values["drift_rms_m"]
    gap = t.spacing_m - s.c.PATCH_DIAMETER_M
    if gap <= 0:
        raise ValueError("No clearance")

    def matrix_at(delta):
        left, right = [
            s.g.pp.patch_optics(
                b.scope, t, s.c.PATCH_DIAMETER_M / 2, drift_m=x, gaussian_read=True
            )[1]
            for x in (drift + delta, -drift - delta)
        ]
        return np.array([left, right[::-1]]).T * z["detection_fraction"] * z["emitted_per_bin"]

    matrices = [matrix_at(x) for x in (0, gap / 2)]
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    weights = np.array(fit["weights"])
    rows = []
    for i, (record, (gain, site, mode, cmd)) in enumerate(
        zip(data["rows"], s.tr.cases(t, geo["disk_beam"]), strict=True)
    ):
        if (gain, site, mode) != (record["gain"], record["site"], record["mode"]):
            raise ValueError("Changed case")
        if gain not in (0.9, 1.1):
            continue
        if not record["actuation_ok"]:
            raise ValueError("Unqualified response")
        emission = s.emission(b, t, z, read, cmd, np.array(record["voltage_v"]))
        light = [matrix @ emission for matrix in matrices]
        base = cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0])
        n = base.shape[1]
        ids = np.arange(n)
        invalid = np.zeros((2, 2, n), bool)
        for k in range(4):
            for skew in (0, 1):
                phases = [k / 4, (k + skew) / 4]
                ends = (ids[None, :] + np.array(phases)[:, None]) * t.exposure_s

                def expose(x, phase):
                    return x if phase == 1 else s.c.rx.exposures(x, phase)

                pickups = [expose(base, q) for q in phases]
                for offset in (0, 1):
                    signals = [expose(light[0], phases[0]), expose(light[offset], phases[1])]
                    for rep in range(8):
                        frames = []
                        blanks = []
                        for view in (0, 1):
                            rng = np.random.default_rng([540000, i, k, 85, rep, view + 1])
                            cfg = (1, 0.85, 0.0)
                            dark, _ = d.acquire(rng, 0.0, blank, cfg, t.read_noise_e, t.well_e)
                            frame, _ = d.acquire(
                                rng,
                                signals[view],
                                t.background_e + t.leakage_e * pickups[view],
                                cfg,
                                t.read_noise_e,
                                t.well_e,
                            )
                            frames.append(frame)
                            blanks.append(dark)
                        x, end = dual_frame.merge(
                            frames, [ids, ids], ends, invalid, ("AB", "AB"), t.exposure_s, ids
                        )
                        cal = dict(ref, read=read, mixing=mix * 2 * 0.85 / 0.5)
                        calls = r.weighted(
                            x,
                            np.mean(pickups, axis=0),
                            np.sum(blanks, axis=0),
                            cal,
                            end,
                            weights,
                            fit["threshold_v"],
                        )
                        rows.append(
                            dict(
                                case=i,
                                phase=k / 4,
                                rep=rep,
                                offset_m=offset * gap / 2,
                                skew_s=skew * t.exposure_s / 4,
                                calls_s=calls,
                                score=r.score(record["truth_s"], calls),
                            )
                        )
    totals = {}
    for row in rows:
        key = f"{row['offset_m'] > 0}_{row['skew_s'] > 0}"
        totals.setdefault(key, d.Counter()).update(row["score"])
    prior = s.c.r.audit(r.root / "factor54.json")
    if totals["False_False"] != prior["totals"]["2_0.85"]:
        raise ValueError("Aligned baseline changed")
    print(totals)
    s.r.m.temporal.save(
        "registration55",
        dict(
            source="Synthetic integrated response replay",
            seed=540000,
            physical_test_ready=False,
            deadline_s=r.LIMIT,
            totals=totals,
            rows=rows,
        ),
        [
            Path(__file__),
            Path(dual_frame.__file__),
            r.root / "factor54.json",
            Path(s.g.pp.__file__),
            Path(s.c.rx.__file__),
            Path(d.__file__),
            Path(r.__file__),
            Path(s.__file__),
            Path(s.tr.__file__),
            manifest,
            *inputs,
            s.tr.SOURCE,
            s.tr.MODEL,
        ],
    )


if __name__ == "__main__":
    run()
