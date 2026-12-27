"""Replay paired raw detector frames and audit joint timing by channel history."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import interval_timing as it

from . import readout64 as y
from .readout64 import old, r, s


def complete(rows, trials):
    """Require all scheduled phases once per channel trajectory and control."""
    expected = {(a["case"], a["trial"]): a for a in trials}
    if not expected or len(expected) != len(trials):
        raise ValueError("Duplicate or absent channel trial")
    groups = defaultdict(dict)
    old.check_controls(rows)
    for row in rows:
        if row["group"] == "flat":
            continue
        key = row["case"], row["rep"]
        phase = row["phase"]
        if key not in expected or phase in groups[key] or phase not in (0.0, 0.25, 0.5, 0.75):
            raise ValueError("Unknown trial or incorrect camera phase")
        if any(row[k] != expected[key][k] for k in ("site", "mode", "gain", "truth_s")):
            raise ValueError("Channel trial mismatch")
        groups[key][phase] = row
    if groups.keys() != expected.keys() or any(len(v) != 4 for v in groups.values()):
        raise ValueError("Incomplete phase coverage")
    return groups


def gap(pair, site):
    if len(pair) != 2 or any(len(p) != 1 for p in pair):
        return None
    return pair[1 - site][0] - pair[site][0]


def accepted(pair, site):
    return gap(pair, site) is not None and s.r.sim.ordered(pair, [site, 1 - site])


def replay(groups, paths):
    data, trained, layout, fit, timing = map(s.c.r.audit, paths[:5])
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
    correction = partial(y.model.correct, coefs=np.array(trained["coefficients"]))
    gates = old.schedules(t)
    catalog = s.tr.cases(t, np.array(layout["beam"]) * layout["command_multiplier"])
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    params = ((1, 0.85, 0.0), t.read_noise_e, t.well_e)
    with np.load(paths[5], allow_pickle=False) as archive:
        voltage = archive["voltage_v"]
    results = {}
    for i, (gain, site, mode, cmd) in enumerate(catalog):
        if mode != "close":
            continue
        photons, _ = y.project(b, t, z, field, matrices, read, cmd)
        ids = np.arange(cmd.shape[1])
        for rep in range(data["trials"]):
            idx = i * data["trials"] + rep
            trial = data["rows"][idx]
            if (trial["case"], trial["trial"], trial["site"], trial["gain"], trial["mode"]) != (
                i,
                rep,
                site,
                gain,
                mode,
            ):
                raise ValueError("Wrong trajectory")
            light = (photons * (1 + s.r.m.duplex.contrast(voltage[idx], b.device, t))).sum(axis=2)
            for phase, row in groups[i, rep].items():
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
                if calls != row["calls_s"]:
                    raise ValueError("Archived call mismatch")
                available = ends.max(axis=0)[r.timing.QUIET + len(weights) :] + r.timing.LATENCY
                estimates = []
                for trace, port_calls in zip(decoded, calls, strict=True):
                    filtered = np.convolve(trace[r.timing.QUIET :], weights[::-1], "valid")
                    estimates.append(it.crossings(filtered, available, port_calls, level))
                results[i, rep, phase] = estimates
    return results


def run():
    paths = [
        r.root / name
        for name in (
            "noise65.json",
            "repeat61.json",
            "layout57.json",
            "optics49.json",
            "timing36.json",
            "noise65.npz",
            "switch66.json",
        )
    ]
    trials = s.c.r.audit(paths[0])["rows"]
    original = s.c.r.audit(paths[-1])
    groups = complete(original["rows"], trials)
    estimates = replay(groups, paths)
    totals = Counter()
    hist = defaultdict(Counter)
    rows = []
    for (i, rep), captures in groups.items():
        passed = Counter()
        for phase, row in captures.items():
            mode, site = row["mode"], row["site"]
            truth, calls = row["truth_s"], row["calls_s"]
            ok = bool(old.actuated(truth, mode, site) and y.event_score(truth, calls)["clean"])
            if ok != bool(row["score"]["joint_clean"]):
                raise ValueError("Changed joint score")
            strict = interpolated = ok
            if mode == "close":
                estimate = estimates[i, rep, phase]
                strict = ok and accepted(calls, site)
                interpolated = ok and accepted(estimate, site)
                totals.update(
                    paired=1,
                    paired_original=int(ok),
                    paired_strict=int(strict),
                    paired_estimated=int(interpolated),
                )
                rows.append(
                    dict(
                        case=i,
                        rep=rep,
                        phase=phase,
                        site=site,
                        truth_s=truth,
                        calls_s=calls,
                        estimate_s=estimate,
                        actual_gap_s=gap(truth, site),
                        delivery_gap_s=gap(calls, site),
                        estimated_gap_s=gap(estimate, site),
                        original=ok,
                        strict=strict,
                        estimated=interpolated,
                    )
                )
            passed.update(original=int(ok), strict=int(strict), estimated=int(interpolated))
        totals.update(passed)
        for key in ("original", "strict", "estimated"):
            hist[key][str(passed[key])] += 1
    report = dict(
        source="Paired simulated camera timing",
        physical_test_ready=False,
        records=len(groups) * 4,
        histories=len(groups),
        totals=totals,
        passed_phases=hist,
        rows=rows,
    )
    s.r.m.temporal.save(
        "timing67",
        report,
        [
            *paths,
            Path(__file__),
            Path(it.__file__),
            Path(y.__file__),
            Path(old.__file__),
            Path(r.__file__),
            Path(y.model.__file__),
            s.tr.MODEL,
            r.root / "receiver35" / "manifest.json",
        ],
    )
    print(totals, hist)


if __name__ == "__main__":
    run()
