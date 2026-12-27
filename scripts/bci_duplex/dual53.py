"""Offline two-view optical collection study on archived synthetic inputs."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import optics49 as o

r, s = o.r, o.s
CONFIGS = {"original": (1, 0.5, 0.0), "opposed": (2, 0.85, 0.0), "reserved": (2, 0.85, 0.2)}


def budget(collection, views, transmission, tap):
    if (
        views not in (1, 2)
        or not 0 < collection <= 0.5
        or not 0 < transmission <= 1
        or not 0 <= tap < 1
    ):
        raise ValueError("Invalid collection budget")
    collected = views * collection
    return dict(
        collected=collected,
        direct=collected * transmission * (1 - tap),
        reserved=collected * transmission * tap,
        lost=1 - collected * transmission,
    )


def acquire(rng, signal, background, config, noise, well):
    views, transmission, tap = config
    scale = transmission / 0.5
    mean = (signal * (1 - tap) + background) * scale
    if np.any(mean < 0) or not np.isfinite(mean).all():
        raise ValueError("Invalid mean")
    # Separate non-overlapping solid angles of a Poisson emitter, aligned in time and space.
    total = np.zeros_like(mean, dtype=float)
    peak = 0
    for _ in range(views):
        counts = rng.poisson(mean)
        peak = max(peak, int(counts.max()))
        if peak >= well:
            raise ValueError("Saturated view")
        total += counts + rng.normal(0, noise, counts.shape)
    return total, peak


def run(seed=530000):
    prior = r.root / "optics49.json"
    fit = s.c.r.audit(prior)
    limit = s.c.r.audit(r.root / "limit52.json")
    data = s.c.r.audit(s.tr.SOURCE)
    geo = s.c.r.audit(s.tr.MODEL)
    b, t, _ = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)
    if b.scope.optical_transmission != 0.5 or t.memory_fraction != 0.2:
        raise ValueError("Reference optics changed")
    timing = r.root / "timing36.json"
    manifest = r.root / "receiver35" / "manifest.json"
    model = s.c.r.audit(timing)
    ref = json.loads(manifest.read_bytes())
    if ref["kit_sha256"] != model["kit_sha256"] or str(manifest) not in model["source_sha256"]:
        raise ValueError("Archived receiver calibration mismatch")
    read = geo["matched_read"]
    mix = np.array(geo["matched_mixing"]) / (1 - t.memory_fraction)
    drift = b.values["drift_rms_m"]
    left, right = [
        s.g.pp.patch_optics(b.scope, t, s.c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True)[1]
        for d in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["emitted_per_bin"]
    cases = list(s.tr.cases(t, geo["disk_beam"]))
    drives = {site: cmd for gain, site, mode, cmd in cases if gain == 1 and mode == "same"}
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    weights = np.array(fit["weights"])
    report = {}
    for n, (name, config) in enumerate(CONFIGS.items()):
        views, trans, tap = config
        cal = dict(ref, read=read, mixing=mix * views * trans / 0.5 * (1 - tap))
        report[name] = dict(budget=budget(b.scope.collection, *config), peak_e=0, groups={})

        def replay(
            group, v, cmd, truth, idx, reps, phases=4, *, n=n, config=config, name=name, cal=cal
        ):
            light = matrix @ s.emission(b, t, z, read, cmd, v)
            for k in range(phases):
                ends = (np.arange(v.shape[1]) + k / 4) * t.exposure_s
                pickup = s.c.rx.exposures(cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), k / 4)
                signal = s.c.rx.exposures(light, k / 4)
                background = t.background_e + t.leakage_e * pickup
                for rep in range(reps):
                    rng = np.random.default_rng([seed, n, *idx, k, rep])
                    a, m = acquire(rng, 0.0, blank, config, t.read_noise_e, t.well_e)
                    x, p = acquire(rng, signal, background, config, t.read_noise_e, t.well_e)
                    report[name]["peak_e"] = max(report[name]["peak_e"], m, p)
                    calls = r.weighted(x, pickup, a, cal, ends, weights, fit["threshold_v"])
                    counts = r.score(truth, calls)
                    counts["clean50"] = r.score(truth, calls, 50e-6)["clean"]
                    report[name]["groups"].setdefault(group, Counter()).update(counts)

        for i, (row, (gain, site, mode, cmd)) in enumerate(zip(data["rows"], cases, strict=True)):
            if (gain, site, mode) != (row["gain"], row["site"], row["mode"]):
                raise ValueError("Catalog mismatch")
            if gain not in (0.9, 1.1):
                continue
            if not row["actuation_ok"]:
                raise ValueError("Archived response failed")
            v = np.array(row["voltage_v"])
            replay("integrated", v, cmd, row["truth_s"], [0, i], 8)
            replay("flat", np.full_like(v, -0.065), cmd, [[], []], [1, i], 8)
            if mode == "single":
                grid = np.arange(v.shape[1])
                for j in range(limit["choices"]):
                    shift = j * limit["delay_s"]
                    shifted = np.array([np.interp(grid - shift / t.exposure_s, grid, x) for x in v])
                    truth = [[ts + shift for ts in port] for port in row["truth_s"]]
                    replay("shifted", shifted, cmd, truth, [2, i, j], 8)
            if mode == "close":
                v[1 - site, 5:] = v[site, :-5]
                v[1 - site, :5] = v[site, 0]
                truth = [
                    [row["truth_s"][site][0] + abs(p - site) * 5 * t.exposure_s] for p in (0, 1)
                ]
                for target in (0, 1):
                    drive = np.zeros_like(v)
                    drive[:, 325:425] = drives[target][:, 325:425]
                    replay("pairs", v, drive, truth, [3, i, target], 16)
        if views == 2:
            quiet = np.full((2, r.timing.QUIET + len(weights) + 10000), -0.065)
            for m in range(3):
                drive = np.zeros_like(quiet)
                if m:
                    drive[:, 325:425] = drives[m - 1][:, 325:425]
                replay(f"quiet{m}", quiet, drive, [[], []], [4, m], 320, 1)
        print(name, report[name], flush=True)
    s.r.m.temporal.save(
        f"dual53_{seed}",
        dict(
            seed=seed,
            source="synthetic opposing view model",
            configs=CONFIGS,
            results=report,
            physical_test_ready=False,
        ),
        [
            Path(__file__),
            Path(r.__file__),
            Path(s.__file__),
            prior,
            timing,
            manifest,
            r.root / "limit52.json",
            s.tr.SOURCE,
            s.tr.MODEL,
        ],
    )


if __name__ == "__main__":
    run()
    run(530001)
