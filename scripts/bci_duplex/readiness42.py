"""Original timing endpoint and synthetic two-port optical receiver controls."""

import json
from pathlib import Path

import numpy as np

from . import candidate39 as sim
from .checkout41 import score as host

root = sim.r.m.ROOT
kit = root / "checkout41"
SEED = 420000
BLOCKS = 400


def score(truth, calls, offset=0.0):
    """One reference event at most per port. Each call can earn one hit."""
    if len(truth) != 2 or len(calls) != 2 or any(len(a) > 1 for a in truth):
        raise ValueError("Expected two single-event ports")
    hits = n = extra = 0
    tol = 25e-6 + 1e-15
    for ts, ys in zip(truth, calls, strict=True):
        if not np.isfinite([*ts, *ys, offset]).all():
            raise ValueError("Invalid timestamp")
        hit = int(bool(ts) and any(abs(y - offset - ts[0]) <= tol for y in ys))
        hits += hit
        n += len(ts)
        extra += len(ys) - hit
    clean = hits == n and not extra
    if clean and n == 2:
        gap = truth[1][0] - truth[0][0]
        observed = calls[1][0] - calls[0][0]
        clean = gap * observed > 0 and abs(gap - observed) <= tol
    return dict(events=n, hits=hits, unmatched=extra, clean=int(clean), records=1)


def summarize(rows):
    result = {}
    for group, truth, calls, ends in rows:
        for name, times, offset in (("reported", calls, 0), ("frame_estimate", ends, 20e-6)):
            s = score(truth, times, offset)
            for key in (group, "active" if s["events"] else "control"):
                dst = result.setdefault(name, {}).setdefault(key, {})
                for field, value in s.items():
                    dst[field] = dst.get(field, 0) + value
    return result


def archive(data, joint):
    ref = json.loads((kit / "reference.json").read_text())
    saved = json.loads((kit / "scored.json").read_text())
    if (
        host.digest(kit / "host.bin") != saved["result_sha256"]
        or host.digest(kit / "fixture.bin") != ref["fixture_sha256"]
    ):
        raise ValueError("Checkout changed")
    raw = np.fromfile(kit / "host.bin", dtype=host.FORMAT).reshape(host.SHAPE)
    host.verify(raw)
    done = host.queue(raw["ns"])
    nominal, queued = [], []
    for i, (a, b) in enumerate(zip(joint["records"], ref["rows"], strict=True)):
        row = data["rows"][a["index"]]
        truth = [[], []] if a["group"] == "flat" else row["truth_s"]
        phase = a["phase"] * 10000
        if (
            b["group"] != a["group"]
            or phase != b["phase_ns"]
            or b["truth_ns"] != [[v * 1e9 for v in x] for x in truth]
        ):
            raise ValueError("Reference mismatch")
        calls, ends = [], []
        for j in range(2):
            frames = np.flatnonzero(raw["mask"][i] & (1 << j))
            if len(frames) != len(a["calls_s"][j]) or not np.allclose(
                (frames * 10000 + phase) * 1e-9 + joint["latency_s"],
                a["calls_s"][j],
                atol=1e-14,
                rtol=0,
            ):
                raise ValueError("Detector mismatch")
            ends.append(((frames * 10000 + phase) * 1e-9).tolist())
            calls.append(((done[i, frames] + phase) * 1e-9).tolist())
        nominal.append((a["group"], truth, a["calls_s"], ends))
        queued.append((a["group"], truth, calls, ends))
    return dict(c39=summarize(nominal), host41=summarize(queued))


def stress(data, geo):
    b, t, _ = sim.r.sim.tr.design()
    if t.spacing_m != 5e-6:
        raise ValueError("Changed port spacing")
    z = sim.r.m.optics(b, t)
    _, ref0, model = sim.mon.frozen()
    read = geo["matched_read"]
    ref = dict(ref0, read=read, mixing=geo["matched_mixing"])
    drift = b.values["drift_rms_m"]
    left, right = [
        sim.g.pp.patch_optics(
            b.scope, t, sim.c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True
        )[1]
        for d in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["direct_per_bin"]
    dt = t.exposure_s
    if not np.isclose(dt, 1e-5, rtol=0, atol=1e-15):
        raise ValueError("Changed frame duration")
    cases = list(sim.tr.cases(t, geo["disk_beam"]))
    drives = {site: cmd for gain, site, mode, cmd in cases if mode == "same" and gain == 1}
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e

    def inputs(v, cmd, k):
        phase = k / 4
        light = sim.emission(b, t, z, read, cmd, v)
        pickup = sim.c.rx.exposures(cmd / (sim.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), phase)
        mean = sim.c.rx.exposures(matrix @ light, phase) + t.background_e + t.leakage_e * pickup
        return mean, pickup, (np.arange(v.shape[1]) + phase) * dt

    def decode(seed, mean, pickup, ends):
        rng = np.random.default_rng([SEED, *seed])
        blanks = sim.mon.noisy(rng, blank, t.read_noise_e, t.well_e)
        counts = sim.mon.noisy(rng, mean, t.read_noise_e, t.well_e)
        return sim.mon.t.calibrated(
            counts, pickup, blanks, ref, ends, model["threshold_v"], sim.mon.t.LATENCY
        )

    pairs = []
    controls = {}
    ports = []
    for mode in ("off", "first", "second"):
        for i, row in enumerate(data["rows"]):
            if row["mode"] != "close":
                continue
            j = row["site"]
            v = np.array(row["voltage_v"])
            # Delay a copy of the first reference waveform by exactly five frames.
            v[1 - j, 5:] = v[j, :-5]
            v[1 - j, :5] = v[j, 0]
            truth = [[row["truth_s"][j][0] + abs(p - j) * 5 * dt] for p in (0, 1)]
            cmd = np.zeros_like(v)
            if mode != "off":
                target = j if mode == "first" else 1 - j
                cmd[:, 325:425] = drives[target][:, 325:425]
                if any(cmd[target, int(x[0] / dt)] <= 0 for x in truth):
                    raise ValueError("Missing command overlap")
            for k in range(4):
                signals = inputs(v, cmd, k)
                for rep in range(10):
                    calls = decode([2, i, k, rep], *signals)
                    ends = [[x - sim.mon.t.LATENCY for x in port] for port in calls]
                    pairs.append((mode, truth, calls, ends))
                    if mode != "off":
                        for port in (0, 1):
                            label = "commanded" if port == target else "other"
                            ports.append(
                                (label, [truth[port], []], [calls[port], []], [ends[port], []])
                            )
    prefix = sim.mon.t.QUIET + sim.mon.t.WIDTH
    for m, mode in enumerate(("off", "port0", "port1")):
        v = np.full((2, prefix + 10000), -0.065)
        cmd = np.zeros_like(v)
        if m:
            cmd[:, 325:425] = drives[m - 1][:, 325:425]
        signals = inputs(v, cmd, 0)
        events = np.array([[len(a) for a in decode([1, m, i], *signals)] for i in range(BLOCKS)])
        controls[mode] = dict(
            blocks=BLOCKS,
            scored_frames=10000,
            flagged_per_port=(events > 0).sum(axis=0).tolist(),
            false_events=int(events.sum()),
            per_group_second=(events.sum(axis=0) / (BLOCKS * 0.1)).tolist(),
            any_port_blocks=int((events.sum(axis=1) > 0).sum()),
        )
    return dict(
        pairs=summarize(pairs),
        ports=summarize(ports),
        spacing_m=t.spacing_m,
        gap_s=5 * dt,
        quiet_100ms=controls,
        zero_failure_upper95=1 - 0.05 ** (1 / BLOCKS),
    )


def run():
    joint = root / "candidate39.json"
    data = sim.c.r.audit(sim.tr.SOURCE)
    report = archive(data, sim.c.r.audit(joint))
    report.update(stress(data, sim.c.r.audit(sim.tr.MODEL)))
    report.update(
        source="synthetic receiver audit",
        seed=SEED,
        physical_test_ready=False,
        program_sha256=host.digest(Path("../BCI_NANOBOTS_RESEARCH_PROGRAM.md")),
    )
    sim.r.m.temporal.save(
        "readiness42",
        report,
        [
            Path(__file__),
            Path(host.__file__),
            Path(sim.__file__),
            Path(sim.mon.__file__),
            Path(sim.mon.t.__file__),
            sim.tr.SOURCE,
            sim.tr.MODEL,
            joint,
            *[kit / name for name in ("reference.json", "host.bin", "scored.json", "fixture.bin")],
        ],
    )
    print(report["pairs"], report["quiet_100ms"])


if __name__ == "__main__":
    run()
