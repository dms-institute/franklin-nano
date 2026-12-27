"""Separate view count from assumed transmission on archived virtual responses."""

import json
from pathlib import Path

import numpy as np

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
    left, right = [
        s.g.pp.patch_optics(b.scope, t, s.c.PATCH_DIAMETER_M / 2, drift_m=x, gaussian_read=True)[1]
        for x in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["emitted_per_bin"]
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
        light = matrix @ s.emission(b, t, z, read, cmd, np.array(record["voltage_v"]))
        for k in range(4):
            ends = (np.arange(light.shape[1]) + k / 4) * t.exposure_s
            pickup = s.c.rx.exposures(cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), k / 4)
            signal = s.c.rx.exposures(light, k / 4)
            background = t.background_e + t.leakage_e * pickup
            for trans in (0.5, 0.85):
                for rep in range(8):
                    x = np.zeros_like(signal)
                    a = np.zeros_like(blank)
                    for views in (1, 2):
                        # Keep the entire first view fixed while adding the second.
                        seed = [540000, i, k, int(100 * trans), rep, views]
                        rng = np.random.default_rng(seed)
                        cfg = (1, trans, 0.0)
                        dark, peak0 = d.acquire(rng, 0.0, blank, cfg, t.read_noise_e, t.well_e)
                        frame, peak1 = d.acquire(
                            rng, signal, background, cfg, t.read_noise_e, t.well_e
                        )
                        x += frame
                        a += dark
                        cal = dict(ref, read=read, mixing=mix * views * trans / 0.5)
                        calls = r.weighted(x, pickup, a, cal, ends, weights, fit["threshold_v"])
                        rows.append(
                            dict(
                                case=i,
                                phase=k / 4,
                                rep=rep,
                                views=views,
                                transmission=trans,
                                peak_e=max(peak0, peak1),
                                calls_s=calls,
                                score=r.score(record["truth_s"], calls),
                            )
                        )
    totals = {}
    for views in (1, 2):
        for trans in (0.5, 0.85):
            counts = d.Counter()
            for row in rows:
                if row["views"] == views and row["transmission"] == trans:
                    counts.update(row["score"])
            totals[f"{views}_{trans}"] = dict(counts)
    print(totals)
    s.r.m.temporal.save(
        "factor54",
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
