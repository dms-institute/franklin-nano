"""Paired, causal receiver timings on fixed synthetic detector inputs."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import bypass47 as old

sim = old.sim
timing = sim.mon.t
root = old.root
SEED = 480001
LIMIT = 25e-6


def fit(kit, ref):
    """Center the real call in [0,25] us using only earlier interior training traces."""
    target = LIMIT / 2 - timing.LATENCY - ref["sample_s"] / 2
    readings = []
    for i, row in enumerate(ref["rows"]):
        if row["flat"] or row["gain"] not in (0.95, 1, 1.05):
            continue
        y = kit["signal_e"][i]
        v = timing.filtered(y, np.zeros_like(y), np.zeros((2, 2, 1)), ref)
        for j, events in enumerate(row["truth_s"]):
            for event in events:
                readings.append(np.interp(event + target, kit["end_s"][i, timing.WIDTH :], v[j]))
    if not readings:
        raise ValueError("No calibration events")
    return float(np.median(readings))


def score(truth, calls, deadline=LIMIT):
    if len(truth) != 2 or len(calls) != 2 or any(len(port) > 1 for port in truth):
        raise ValueError("Expected one reference event at most per port")
    out = Counter(records=1, events=sum(map(len, truth)))
    for ts, ys in zip(truth, calls, strict=True):
        if not np.all(np.isfinite([*ts, *ys])):
            raise ValueError("Nonfinite timestamp")
        if not ts:
            out["extra"] += len(ys)
            continue
        if not ys:
            out["missing"] += 1
            continue
        out["extra"] += len(ys) - 1
        delay = ys[0] - ts[0]
        out["early" if delay < -1e-15 else "late" if delay > deadline + 1e-15 else "hits"] += 1
    clean = out["hits"] == out["events"] and not out["extra"]
    if clean and out["events"] == 2:
        delta = truth[1][0] - truth[0][0]
        gap = calls[1][0] - calls[0][0]
        clean = delta * gap > 0 and abs(delta - gap) <= LIMIT + 1e-15
    out["clean"] = int(clean)
    return out


def raw_voltage(counts, monitor, blanks, ref):
    bg, on = blanks.mean(axis=-1)
    y = counts[:, 1:] - bg[:, None] - monitor[:, 1:] * (on - bg)[:, None]
    demixed = np.linalg.solve(ref["mixing"], y) / ref["read"]
    scale = demixed[:, : timing.QUIET].mean(axis=1)
    if not np.isfinite(scale).all() or np.any(abs(scale - 1) > 0.1):
        raise ValueError("Invalid preamble")
    correction = np.exp(np.arange(1, y.shape[1] + 1) * ref["bleach"] * ref["read"])
    return (demixed * correction / scale[:, None] - 1) / ref["slope"] - 0.065


def kernel(kit, ref):
    # Weight recent frames by the slope of the training waveform.
    samples = []
    grid = np.arange(-31, 2) * ref["sample_s"] + 13e-6
    for i, row in enumerate(ref["rows"]):
        if row["flat"] or row["gain"] not in (0.95, 1, 1.05):
            continue
        y = kit["signal_e"][i]
        traces = raw_voltage(y, np.zeros_like(y), np.zeros((2, 2, 1)), ref)
        for j, events in enumerate(row["truth_s"]):
            for event in events:
                samples.append(np.interp(event + grid, kit["end_s"][i, 1:], traces[j]))
    template = np.median(samples, axis=0)
    weights = np.maximum(0, template[2:] - template[:-2])
    weights /= weights.sum()
    return weights, float(weights @ template[1:-1])


def weighted(counts, monitor, blanks, ref, ends, weights, level):
    v = raw_voltage(counts, monitor, blanks, ref)[:, timing.QUIET :]
    smoothed = np.array([np.convolve(x, weights[::-1], "valid") for x in v])
    return sim.c.frx.sustained_masked(
        smoothed, ends[timing.QUIET + len(weights) :] + timing.LATENCY, 1, threshold_v=level
    )


def route(confirmed, advisory):
    """Tag first-event hints on each port. Confirmation takes priority on ties."""
    for j, (accepted, hints) in enumerate(zip(confirmed, advisory, strict=True)):
        if hints and (not accepted or hints[0] < accepted[0]):
            yield j, hints[0], "hint"
        for t in accepted:
            yield j, t, "confirmed"


def compare(confirmed, advisory, truth):
    result = Counter()
    for j, t, kind in route(confirmed, advisory):
        if kind != "hint":
            continue
        result["hints"] += 1
        later = [a for a in confirmed[j] if a > t]
        if not later or later[0] - t > 50e-6 + 1e-15:
            result["unconfirmed"] += 1
        elif not truth[j] or t < truth[j][0]:
            result["premature"] += 1
        elif t - truth[j][0] > LIMIT + 1e-15:
            result["late"] += 1
        else:
            result["timely"] += 1
            result["lead_ns"] += round((later[0] - t) * 1e9)
    return result


def run():
    data = sim.c.r.audit(sim.tr.SOURCE)
    geo = sim.c.r.audit(sim.tr.MODEL)
    prior = root / "bypass47.json"
    sim.c.r.audit(prior)
    kit, ref, model = sim.mon.frozen()
    threshold = fit(kit, ref)
    weights, weighted_level = kernel(kit, ref)
    del kit
    b, t, _ = sim.r.sim.tr.design()
    z = sim.r.m.optics(b, t)
    read = geo["matched_read"]
    calibration = dict(
        ref, read=read, mixing=np.asarray(geo["matched_mixing"]) / (1 - t.memory_fraction)
    )
    drift = b.values["drift_rms_m"]
    left, right = [
        sim.g.pp.patch_optics(
            b.scope, t, sim.c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True
        )[1]
        for d in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["emitted_per_bin"]
    cases = list(sim.tr.cases(t, geo["disk_beam"]))
    drives = {site: cmd for gain, site, mode, cmd in cases if gain == 1 and mode == "same"}
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    groups = {}
    advisory = {}

    def trial(v, cmd, k, truth, group, seed, loss=0):
        light = sim.emission(b, t, z, read, cmd, v)
        pickup = sim.c.rx.exposures(cmd / (sim.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), k / 4)
        signal = sim.c.rx.exposures(matrix @ light, k / 4) * (1 - loss)
        ends = (np.arange(v.shape[1]) + k / 4) * t.exposure_s
        rng = np.random.default_rng([SEED, *seed])
        blanks = sim.mon.noisy(rng, blank, t.read_noise_e, t.well_e)
        counts = sim.mon.noisy(
            rng, signal + t.background_e + t.leakage_e * pickup, t.read_noise_e, t.well_e
        )
        # Static transmission loss is measured in the simulated calibration.
        cal = dict(calibration, mixing=calibration["mixing"] * (1 - loss))
        streams = {}
        for label, level in (
            ("baseline", model["threshold_v"]),
            ("centered", threshold),
            ("weighted", weighted_level),
        ):
            calls = (
                weighted(counts, pickup, blanks, cal, ends, weights, level)
                if label == "weighted"
                else timing.calibrated(counts, pickup, blanks, cal, ends, level, timing.LATENCY)
            )
            streams[label] = calls
            result = score(truth, calls)
            result["clean50"] = score(truth, calls, 50e-6)["clean"]
            groups.setdefault(group, {}).setdefault(label, Counter()).update(result)
            if label == "centered" and group == "pairs":
                delayed = [[x + 5e-6 for x in xs] for xs in calls]
                groups[group].setdefault("extra_5us", Counter()).update(score(truth, delayed))

        advisory.setdefault(group, Counter()).update(
            compare(streams["baseline"], streams["weighted"], truth)
        )

    for i, (row, case) in enumerate(zip(data["rows"], cases, strict=True)):
        if row["gain"] not in (0.9, 1.1):
            continue
        if not row["actuation_ok"]:
            raise ValueError("Archived response failed")
        v = np.array(row["voltage_v"])
        for k in range(4):
            for rep in range(8):
                trial(v, case[3], k, row["truth_s"], "integrated", [0, i, k, rep])
                trial(np.full_like(v, -0.065), case[3], k, [[], []], "flat", [1, i, k, rep])
        if row["mode"] != "close":
            continue
        j = row["site"]
        v[1 - j, 5:] = v[j, :-5]
        v[1 - j, :5] = v[j, 0]
        truth = [[row["truth_s"][j][0] + abs(p - j) * 5 * t.exposure_s] for p in (0, 1)]
        for target in (0, 1):
            cmd = np.zeros_like(v)
            cmd[:, 325:425] = drives[target][:, 325:425]
            for k in range(4):
                for rep in range(16):
                    for loss, name in ((0, "pairs"), (0.2, "loss20"), (0.4, "loss40")):
                        trial(v, cmd, k, truth, name, [2, i, target, k, rep], loss)
    v = np.full((2, timing.QUIET + timing.WIDTH + 10000), -0.065)
    for m in range(3):
        cmd = np.zeros_like(v)
        if m:
            cmd[:, 325:425] = drives[m - 1][:, 325:425]
        for rep in range(100):
            trial(v, cmd, 0, [[], []], f"quiet{m}", [3, m, rep])
    report = dict(
        source="synthetic receiver",
        physical_test_ready=False,
        seed=SEED,
        weights=weights.tolist(),
        weighted_threshold_v=weighted_level,
        threshold_v=threshold,
        prior_threshold_v=model["threshold_v"],
        limit_s=LIMIT,
        assumed_latency_s=timing.LATENCY,
        groups=groups,
        advisory=advisory,
    )
    sim.r.m.temporal.save(
        "receiver48",
        report,
        [
            Path(__file__),
            Path(timing.__file__),
            Path(sim.__file__),
            sim.tr.MODEL,
            sim.tr.SOURCE,
            prior,
            sim.mon.BASE,
        ],
    )
    print(threshold, groups)


if __name__ == "__main__":
    run()
