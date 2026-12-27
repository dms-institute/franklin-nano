"""Offline two-port receiver checkout. No hardware access or biological test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import candidate34 as prev

sim, c, m = prev.sim, prev.c, prev.m
SEED = 350000
ROOT = m.ROOT / "receiver35"
SOURCES = [
    Path(__file__),
    prev.tr.SOURCE,
    sim.tr.SOURCE,
    *[
        Path(x.__file__)
        for x in (prev, sim, prev.tr, sim.tr, c, c.rx, c.frx, c.p, c.f.pm, m.duplex)
    ],
]


def digest(arrays):
    h = hashlib.sha256()
    for key, a in sorted(arrays.items()):
        h.update(json.dumps([key, a.dtype.str, a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def plan():
    """Exposure-integrated electronic targets. No actuator output."""
    b, t, _ = sim.tr.design()
    z = m.optics(b, t)
    drift = b.values["drift_rms_m"]
    left, right = [
        m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=d)["direct_e"]
        for d in (drift, -drift)
    ]
    mix = np.array([left, right[::-1]]).T
    targets, monitor, ends, rows = [], [], [], []
    for mod in (prev.tr, sim.tr):
        data = c.r.audit(mod.SOURCE)
        for row, case in zip(data["rows"], mod.commands(t), strict=True):
            if mod is sim.tr:
                gain, ports, cmd = case
                if len(ports) != 2:
                    continue
                site, mode = ports[0], "close"
            else:
                gain, site, mode, cmd = case
            v = np.asarray(row["voltage_v"])
            for flat in (False, True):
                light, read, bleach = sim.emission(
                    b, t, z, cmd, np.full_like(v, -0.065) if flat else v
                )
                for k in range(4):
                    phase = k / 4
                    targets.append(c.rx.exposures(mix @ light, phase))
                    monitor.append(
                        c.rx.exposures(cmd / (c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), phase)
                    )
                    ends.append((np.arange(v.shape[1]) + phase) * t.exposure_s)
                    rows.append(
                        dict(
                            mode=mode,
                            site=site,
                            gain=gain,
                            phase=phase,
                            flat=flat,
                            truth_s=[[], []] if flat else row["truth_s"],
                        )
                    )
    order = np.random.default_rng(SEED).permutation(len(rows))
    kit = dict(
        signal_e=np.asarray(targets)[order],
        pickup=np.asarray(monitor)[order],
        end_s=np.asarray(ends)[order],
        row_id=np.arange(len(rows)),
    )
    ref = dict(
        rows=[rows[i] for i in order],
        kit_sha256=digest(kit),
        well_e=t.well_e,
        background_e=t.background_e,
        leak_e=t.leakage_e,
        noise_e=t.read_noise_e,
        mixing=c.f.pm.mixing(z["direct_e"]).tolist(),
        bleach=float(bleach),
        read=float(read[0, 0]),
        slope=float(m.duplex.contrast(np.full((1, 100), 0.035), b.device, t)[0, -1] / 0.1),
        sample_s=t.exposure_s,
        seed=SEED,
        source="simulation",
        physical_test_ready=False,
        physical_validation=False,
        source_sha256={str(x.resolve().relative_to(Path.cwd())): m.pc.digest(x) for x in SOURCES},
    )
    return kit, ref


def rehearsal(kit, ref):
    rng = np.random.default_rng(SEED + 1)

    def camera(mean):
        return rng.poisson(mean) + rng.normal(0, ref["noise_e"], mean.shape)

    means = ref["background_e"] + kit["signal_e"] + ref["leak_e"] * kit["pickup"]
    blanks = np.full((2, 2, 256), ref["background_e"])
    blanks[1] += ref["leak_e"]
    return dict(
        source=np.array("simulation"),
        receiver_id=np.array("virtual"),
        kit_sha256=np.array(ref["kit_sha256"]),
        counts_e=camera(means),
        blank_e=camera(blanks),
        row_id=kit["row_id"].copy(),
        end_s=kit["end_s"].copy(),
        monitor=kit["pickup"].copy(),
        reference_e=kit["signal_e"].copy(),
        clipped=np.zeros(means.shape, bool),
        dropped=np.zeros(means.shape, bool),
        blank_fault=np.zeros(blanks.shape, bool),
    )


def assess(raw, kit, ref, *, external=True):
    """No noise synthesis, truth-assisted fitting or implicit physical certification."""

    def label(key):
        x = raw[key]
        if x.shape != () or x.dtype.kind != "U" or not x.item().strip():
            raise ValueError("Invalid " + key)
        return x.item()

    def field(key, shape, kind="f"):
        x = raw[key]
        if x.shape != shape or x.dtype.kind not in kind or not np.isfinite(x).all():
            raise ValueError("Invalid " + key)
        return x

    if label("source") != ("external" if external else "simulation"):
        raise ValueError("Wrong evidence type")
    if label("kit_sha256") != ref["kit_sha256"] or digest(kit) != ref["kit_sha256"]:
        raise ValueError("Mismatched kit")
    shape = kit["signal_e"].shape
    n, _, bins = shape
    if not np.array_equal(field("row_id", (n,), "iu"), kit["row_id"]):
        raise ValueError("Row order")
    for key, dims in (("clipped", shape), ("dropped", shape), ("blank_fault", (2, 2, 256))):
        if field(key, dims, "b").any():
            raise ValueError("Capture fault " + key)
    times = field("end_s", (n, bins))
    if np.max(abs(times - kit["end_s"])) > 1e-6 or np.any(np.diff(times, axis=1) <= 0):
        raise ValueError("Clock mismatch")
    monitor = field("monitor", shape)
    if (monitor < 0).any() or np.max(abs(monitor - kit["pickup"])) > 0.05:
        raise ValueError("Command monitor mismatch")
    signal = field("reference_e", shape)
    if (signal < 0).any() or np.max(abs(signal - kit["signal_e"])) > 0.05 * kit["signal_e"].max():
        raise ValueError("Reference mismatch")
    counts = field("counts_e", shape)
    blanks = field("blank_e", (2, 2, 256))
    if max(counts.max(), blanks.max()) >= ref["well_e"]:
        raise ValueError("Well capacity exceeded")
    bg, on = blanks.mean(axis=2)
    leak = on - bg
    if (bg < 0).any() or (leak < 0).any() or (blanks.std(axis=2) == 0).any():
        raise ValueError("Invalid blank calibration")
    results = []
    for i, row in enumerate(ref["rows"]):
        y = counts[i] - bg[:, None] - monitor[i] * leak[:, None]
        read = np.full_like(y, ref["read"])
        read[:, 0] *= row["phase"]
        v = c.frx.causal_ewma_decode(
            y,
            np.zeros_like(y, bool),
            read,
            np.array(ref["mixing"]),
            0.0,
            ref["slope"],
            1.0,
            bleach_per_unit_bin=ref["bleach"],
        )
        calls = c.frx.sustained_masked(v, times[i, 1:], 2)
        truth = row["truth_s"]
        delays, extra, missed = c.p.match(calls, truth)
        late = sum(d > 50e-6 for d in delays)
        site = row["site"]
        ports = (
            []
            if row["flat"]
            else ([site, 1 - site] if row["mode"] in ("neighbor", "close") else [site])
        )
        correct = all(len(truth[j]) == int(j in ports) for j in range(2))
        if row["mode"] == "close":
            correct = correct and sim.ordered(calls, ports) and sim.ordered(truth, ports)
        results.append(
            dict(
                row_id=i,
                group="flat" if row["flat"] else row["mode"],
                clean=correct and not (extra or missed or late),
                calls_s=calls,
                extra=extra,
                missed=missed,
                late=late,
            )
        )
    summary = {}
    for group in ("single", "close", "same", "neighbor", "flat"):
        rows = [x for x in results if x["group"] == group]
        summary[group] = dict(
            trials=len(rows),
            **{k: sum(x[k] for x in rows) for k in ("clean", "extra", "missed", "late")},
        )
    return dict(
        source="external/unverified" if external else "simulation",
        physical_test_ready=False,
        physical_validation=False,
        receiver_id=label("receiver_id"),
        kit_sha256=ref["kit_sha256"],
        background_e=bg.tolist(),
        leak_e=leak.tolist(),
        all_clean=all(r["clean"] for r in results),
        summary=summary,
        records=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "rehearse", "analyse"])
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    kit, ref = plan()
    path = ROOT / "targets.npz"
    manifest = ROOT / "manifest.json"
    if args.action == "prepare":
        ROOT.mkdir(exist_ok=True)
        np.savez_compressed(path, **kit)
        manifest.write_text(json.dumps(ref, indent=2, allow_nan=False) + "\n")
        return
    with np.load(path, allow_pickle=False) as saved:
        if digest(saved) != ref["kit_sha256"] or json.loads(manifest.read_text()) != ref:
            raise ValueError("Stale or modified checkout")
    if args.action == "rehearse":
        report = assess(rehearsal(kit, ref), kit, ref, external=False)
        out = ROOT / "rehearsal.json"
    else:
        if not args.raw or not args.out:
            parser.error("Specify --raw and a new --out path")
        raw_hash = m.pc.digest(args.raw)
        with np.load(args.raw, allow_pickle=False) as raw:
            report = assess(raw, kit, ref)
        if m.pc.digest(args.raw) != raw_hash:
            raise ValueError("Capture changed during analysis")
        report["raw_sha256"] = raw_hash
        out = args.out
    report["manifest_sha256"] = m.pc.digest(manifest)
    with out.open("x" if args.action == "analyse" else "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["summary"])
    return int(args.action == "analyse" and not report["all_clean"])


if __name__ == "__main__":
    raise SystemExit(main())
