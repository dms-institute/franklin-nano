"""Replay C63 voltage and local fluorescence through the frozen C62 decoder."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import local_collection as lc

from .local63 import copy_layout, cr, old, r, s
from .repeat61 import model


def project(b, t, z, field, matrices, read, cmd):
    incident = cr.sources(field, cmd)
    rate = z["absorptions_per_reporter_s"]
    output = np.empty((len(matrices), 2, 2, cmd.shape[1]))
    storage = np.empty_like(cmd)
    for j in range(2):
        focus = field[j, :, j]
        pump = b.device.excitation_rate(
            field[j] @ incident,
            b.values["reporter_pulse_cross_section_m2"],
            b.values["pulse_wavelength_m"],
        )
        total = read * (focus / focus.mean())[:, None] + pump / rate
        local = lc.emission(total, rate * t.exposure_s * b.values["reporter_bleach_yield"])
        output[:, :, j, :] = (
            (matrices[:, :, j, :] @ local)
            / len(focus)
            * z["detection_fraction"]
            * z["direct_per_bin"]
        )
        storage[j] = local.mean(0) * z["memory_input_per_bin"]
    return output, storage


def event_score(events, calls):
    if len(events) != 2 or len(calls) != 2:
        raise ValueError("Two ports required")
    if all(len(port) <= 1 for port in events):
        return r.score(events, calls)
    if not all(np.isfinite(port).all() for port in (*events, *calls)):
        raise ValueError("Nonfinite event time")
    # The one-event decoder has no validated assignment rule for these trials.
    n = sum(map(len, events))
    return Counter(
        records=1,
        events=n,
        multi_spike_records=1,
        unscored_events=n,
        unassigned_calls=sum(map(len, calls)),
        clean=0,
    )


def run(*, stochastic=False):
    root = r.root
    paths = [
        root / name
        for name in (
            "local63.json",
            "repeat61.json",
            "layout57.json",
            "optics49.json",
            "timing36.json",
        )
    ]
    data, trained, layout, fit, timing = map(s.c.r.audit, paths)
    if stochastic:
        paths.extend([root / "noise65.json", root / "noise65.npz"])
        ensemble = s.c.r.audit(paths[-2])
        if ensemble["trials"] != 8 or len(ensemble["rows"]) != len(data["rows"]) * 8:
            raise ValueError("Unexpected channel trial count")
        with np.load(paths[-1], allow_pickle=False) as archive:
            trajectories = archive["voltage_v"]
        if (
            trajectories.shape != (len(ensemble["rows"]), 2, len(data["rows"][0]["voltage_v"][0]))
            or not np.isfinite(trajectories).all()
        ):
            raise ValueError("Invalid voltage archive")
    correction = partial(model.correct, coefs=np.array(trained["coefficients"]))
    b, t, _ = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)
    read = s.c.r.audit(s.tr.MODEL)["matched_read"]
    xy = copy_layout.lattice(layout["copies_per_site"]) * layout["pitch_m"]
    radius = layout["radius_m"]
    field = cr.fields(xy, radius, t)
    drift = b.values["drift_rms_m"]
    shifts = [drift, drift + (t.spacing_m - s.c.PATCH_DIAMETER_M) / 2]
    matrices = np.array([lc.collection(b.scope, t, xy, radius, d) for d in shifts])
    error = max(
        float(abs(m - lc.collection(b.scope, t, xy, radius, d, 40e-9, 4)).max())
        for m, d in zip(matrices, shifts, strict=True)
    )
    if error > 0.001:
        raise ArithmeticError("Unresolved per-copy collection")
    cal, weights, level, _ = old_calibration(t, timing, fit, xy, radius, z, read)
    gates = old.schedules(t)
    catalog = s.tr.cases(t, np.array(layout["beam"]) * layout["command_multiplier"])
    totals = defaultdict(Counter)
    rows = []
    incident = []
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    params = ((1, 0.85, 0.0), t.read_noise_e, t.well_e)
    for i, (record, (gain, site, mode, cmd)) in enumerate(zip(data["rows"], catalog, strict=True)):
        if (gain, site, mode) != (record["gain"], record["site"], record["mode"]):
            raise ValueError("Changed command")
        photons, memory = project(b, t, z, field, matrices, read, cmd)
        ids = np.arange(cmd.shape[1])
        for flat in (False, True):
            for rep in range(8):
                current = record
                if stochastic:
                    index = i * 8 + rep
                    current = ensemble["rows"][index]
                    if (
                        current["case"],
                        current["trial"],
                        current["site"],
                        current["gain"],
                        current["mode"],
                    ) != (i, rep, site, gain, mode):
                        raise ValueError("Channel trial identity mismatch")
                    v = trajectories[index].copy()
                else:
                    v = np.array(record["voltage_v"])
                if flat:
                    v.fill(-0.065)
                events = [[], []] if flat else current["truth_s"]
                contrast = 1 + s.r.m.duplex.contrast(v, b.device, t)
                light = (photons * contrast).sum(axis=2)
                if not flat and (stochastic or rep == 0):
                    incident.append((memory * contrast).T)
                for k in range(4):
                    phases = np.array([k, k + 1]) / 4
                    ends = (ids[None, :] + phases[:, None]) * t.exposure_s

                    def expose(a, q):
                        return a if q == 1 else s.c.rx.exposures(a, q)

                    stray = [
                        t.background_e
                        + t.leakage_e * expose(cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), q)
                        for q in phases
                    ]
                    signal = [expose(a, q) for a, q in zip(light, phases, strict=True)]
                    target = phases.mean() * v[:, 1:] + (1 - phases.mean()) * v[:, :-1]
                    frames = []
                    blanks = []
                    for view in range(2):
                        rng = np.random.default_rng([old.replay.SEED, i, k, rep, view, int(flat)])
                        dark, _ = old.replay.sim.d.acquire(rng, 0.0, blank, *params)
                        frame, _ = old.replay.sim.d.acquire(rng, signal[view], stray[view], *params)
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
                    score = event_score(events, calls)
                    score.update(old.replay.errors(decoded, target, r.timing.QUIET))
                    group = "flat" if flat else "simulated"
                    if not flat:
                        score["actuated"] = int(old.actuated(events, mode, site))
                        score["joint_clean"] = int(
                            old.actuated(events, mode, site) and score["clean"]
                        )
                    totals[group].update(score)
                    totals[group + "_" + mode].update(score)
                    rows.append(
                        dict(
                            case=i,
                            site=site,
                            mode=mode,
                            phase=k / 4,
                            rep=rep,
                            gain=gain,
                            group=group,
                            truth_s=events,
                            calls_s=calls,
                            score=score,
                        )
                    )
    old.check_controls(rows)
    for counts in totals.values():
        counts["rmse_v"] = (counts["squared_v"] / counts["samples"]) ** 0.5
    storage = s.r.sim.memory(np.array(incident), t.exposure_s)
    if storage["max_abs_photon_residual"] > 1e-4:
        raise ArithmeticError("Storage photon imbalance")
    report = dict(
        source="Per-copy optical replay on two shared voltages",
        physical_test_ready=False,
        seed=old.replay.SEED,
        deadline_s=r.LIMIT,
        totals=totals,
        rows=rows,
        storage=storage,
        max_grid_error=error,
    )
    if stochastic:
        report.update(
            source="Independent channel trials through frozen two-view receiver",
            channel_seed=ensemble["seed"],
            channel_trials=ensemble["records"],
        )
    s.r.m.temporal.save(
        "switch66" if stochastic else "readout64",
        report,
        [
            *paths,
            Path(__file__),
            Path(lc.__file__),
            Path(cr.__file__),
            Path(old.__file__),
            Path(model.__file__),
            Path(r.__file__),
            Path(s.__file__),
            Path(old.replay.sim.d.__file__),
            s.tr.MODEL,
            root / "receiver35" / "manifest.json",
        ],
    )
    print(totals["simulated"], totals["flat"])


def old_calibration(t, timing, fit, xy, radius, z, read):
    import json

    from franklin_nano.simulation.optical_link import copy_capture

    manifest = r.root / "receiver35" / "manifest.json"
    ref = json.loads(manifest.read_bytes())
    if str(manifest) not in timing["source_sha256"] or ref["kit_sha256"] != timing["kit_sha256"]:
        raise ValueError("Calibration mismatch")
    nominal = copy_capture.capture(s.r.sim.tr.design()[0].scope, t, xy, radius, 0.0)
    mixing = (
        np.array([nominal, nominal[::-1]]).T
        * z["detection_fraction"]
        * z["direct_per_bin"]
        * 2
        * 0.85
        / 0.5
    )
    return dict(ref, read=read, mixing=mixing), np.array(fit["weights"]), fit["threshold_v"], t


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stochastic", action="store_true")
    run(stochastic=parser.parse_args().stochastic)
