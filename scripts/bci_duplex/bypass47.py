"""Paired receiver replay with the optional optical memory path bypassed."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import readiness42 as audit

sim = audit.sim
root = audit.root
SEED = 470000


def sample(seed, signal, background, t, blank):
    """Keep existing shot and read noise. Add only the recovered signal photons."""
    if not 0 < t.memory_fraction < 1 or np.any(signal < 0):
        raise ValueError("Invalid optical split")
    rng = np.random.default_rng(seed)
    blanks = sim.mon.noisy(rng, blank, t.read_noise_e, t.well_e)
    mean = signal + t.background_e + background
    raw = rng.poisson(mean)
    original = raw + rng.normal(0, t.read_noise_e, raw.shape)
    extra = np.random.default_rng([SEED, *seed]).poisson(
        signal * t.memory_fraction / (1 - t.memory_fraction)
    )
    if np.any(raw + extra >= t.well_e):
        raise ValueError("Saturated receiver")
    return blanks, original, original + extra, int((raw + extra).max())


def transition(counts, a, b):
    counts[("both" if b else "lost") if a else ("gained" if b else "neither")] += 1


def run():
    src = root / "candidate39.json"
    prior = root / "readiness42.json"
    joint = sim.c.r.audit(src)
    scores = sim.c.r.audit(prior)
    geo = sim.c.r.audit(sim.tr.MODEL)
    data = sim.c.r.audit(sim.tr.SOURCE)
    b, t, _ = sim.r.sim.tr.design()
    z = sim.r.m.optics(b, t)
    ref, model = sim.mon.frozen()[1:]
    read = geo["matched_read"]
    gain = 1 / (1 - t.memory_fraction)
    if not np.isclose(gain * z["direct_per_bin"], z["emitted_per_bin"], rtol=1e-12):
        raise ValueError("Recovered light exceeds budget")
    refs = [
        dict(ref, read=read, mixing=np.asarray(geo["matched_mixing"]) * scale)
        for scale in (1, gain)
    ]
    drift = b.values["drift_rms_m"]
    left, right = [
        sim.g.pp.patch_optics(
            b.scope, t, sim.c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True
        )[1]
        for d in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["direct_per_bin"]
    cases = list(sim.tr.cases(t, geo["disk_beam"]))
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    peak = 0

    def signals(v, cmd, k):
        light = sim.emission(b, t, z, read, cmd, v)
        pickup = sim.c.rx.exposures(cmd / (sim.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), k / 4)
        return (
            sim.c.rx.exposures(matrix @ light, k / 4),
            pickup,
            (np.arange(v.shape[1]) + k / 4) * t.exposure_s,
        )

    def decode(seed, signal, pickup, ends):
        nonlocal peak
        blanks, on, off, maximum = sample(seed, signal, t.leakage_e * pickup, t, blank)
        peak = max(peak, maximum)
        return [
            sim.mon.t.calibrated(
                counts, pickup, blanks, cal, ends, model["threshold_v"], sim.mon.t.LATENCY
            )
            for counts, cal in zip((on, off), refs, strict=True)
        ]

    def record(rows, group, truth, calls):
        ends = [[x - sim.mon.t.LATENCY for x in port] for port in calls]
        rows.append((group, truth, calls, ends))
        return audit.score(truth, ends, 20e-6)["clean"]

    changes = Counter()
    records = [[], []]
    causal = [0, 0]
    for item in joint["records"]:
        i = item["index"]
        row = data["rows"][i]
        k = int(item["phase"] * 4)
        flat = item["group"] == "flat"
        v = np.array(row["voltage_v"])
        truth = [[], []] if flat else row["truth_s"]
        if flat:
            v.fill(-0.065)
        calls = decode([sim.SEED, i, int(flat), k], *signals(v, cases[i][3], k))
        if calls[0] != item["calls_s"]:
            raise ValueError("Baseline receiver changed")
        ok = []
        for j, out in enumerate(calls):
            record(records[j], item["group"], truth, out)
            result = sim.mon.t.check(dict(row, flat=flat, truth_s=truth), out)
            ok.append(result["clean"] and (flat or row["actuation_ok"]))
            if any(truth):
                causal[j] += int(ok[j])
        if any(truth):
            transition(changes, *ok)
    integrated = list(map(audit.summarize, records))
    if integrated[0] != scores["c39"]:
        raise ValueError("Archived scoring mismatch")
    drives = {site: cmd for g, site, mode, cmd in cases if mode == "same" and g == 1}
    pairs = [[], []]
    paired = Counter()
    for mode in ("off", "first", "second"):
        for i, row in enumerate(data["rows"]):
            if row["mode"] != "close":
                continue
            j = row["site"]
            v = np.array(row["voltage_v"])
            v[1 - j, 5:] = v[j, :-5]
            v[1 - j, :5] = v[j, 0]
            truth = [[row["truth_s"][j][0] + abs(p - j) * 5 * t.exposure_s] for p in (0, 1)]
            cmd = np.zeros_like(v)
            if mode != "off":
                cmd[:, 325:425] = drives[j if mode == "first" else 1 - j][:, 325:425]
            for k in range(4):
                inputs = signals(v, cmd, k)
                for rep in range(10):
                    calls = decode([audit.SEED, 2, i, k, rep], *inputs)
                    ok = [
                        record(rows, mode, truth, out)
                        for rows, out in zip(pairs, calls, strict=True)
                    ]
                    if mode != "off":
                        transition(paired, *ok)
    challenge = list(map(audit.summarize, pairs))
    if challenge[0] != scores["pairs"]:
        raise ValueError("Pair baseline changed")
    quiet = {}
    for m, mode in enumerate(("off", "port0", "port1")):
        v = np.full((2, sim.mon.t.QUIET + sim.mon.t.WIDTH + 10000), -0.065)
        cmd = np.zeros_like(v)
        if m:
            cmd[:, 325:425] = drives[m - 1][:, 325:425]
        inputs = signals(v, cmd, 0)
        events = np.array(
            [
                [[len(port) for port in out] for out in decode([audit.SEED, 1, m, i], *inputs)]
                for i in range(audit.BLOCKS)
            ]
        )
        if int(events[:, 0].sum()) != scores["quiet_100ms"][mode]["false_events"]:
            raise ValueError("Quiet baseline changed")
        quiet[mode] = dict(
            blocks=audit.BLOCKS,
            false_events=events.sum(axis=0).tolist(),
            flagged_blocks=(events > 0).sum(axis=0).tolist(),
        )
    report = dict(
        source="paired synthetic optical replay",
        physical_test_ready=False,
        seed=SEED,
        arms=["memory", "bypass"],
        memory_fraction=t.memory_fraction,
        signal_gain=gain,
        integrated=integrated,
        causal_clean=causal,
        causal_changes=dict(changes),
        exact_pairs=challenge,
        command_pair_changes=dict(paired),
        quiet_100ms=quiet,
        max_raw_e=peak,
        well_e=t.well_e,
    )
    sim.r.m.temporal.save(
        "bypass47",
        report,
        [
            Path(__file__),
            Path(audit.__file__),
            Path(sim.__file__),
            Path(sim.mon.t.__file__),
            src,
            prior,
            sim.tr.MODEL,
            sim.tr.SOURCE,
        ],
    )
    print(causal, changes, paired, peak, quiet)


if __name__ == "__main__":
    run()
