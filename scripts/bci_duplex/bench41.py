"""Export digital inputs matching every archived C39 detector replay."""

import json
import shutil
from pathlib import Path

import numpy as np

from . import candidate39 as sim
from .checkout41 import score

c, r, tr = sim.c, sim.r, sim.tr
ROOT = r.m.ROOT / "checkout41"


def generate():
    prior = r.m.ROOT / "candidate39.json"
    joint = c.r.audit(prior)
    data = c.r.audit(tr.SOURCE)
    geometry = c.r.audit(tr.MODEL)
    b, t, _ = r.sim.tr.design()
    z = r.m.optics(b, t)
    ref, model = sim.mon.frozen()[1:]
    read = geometry["matched_read"]
    drift = b.values["drift_rms_m"]
    left, right = [
        sim.g.pp.patch_optics(b.scope, t, c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True)[1]
        for d in (drift, -drift)
    ]
    matrix = np.array([left, right[::-1]]).T * z["detection_fraction"] * z["direct_per_bin"]
    values = [
        *geometry["matched_mixing"][0],
        read,
        ref["bleach"],
        ref["slope"],
        model["threshold_v"],
        t.well_e,
    ]
    ROOT.mkdir(exist_ok=True)
    fixture = ROOT / "fixture.bin"
    entries = []
    with fixture.open("wb") as f:
        np.asarray(values, dtype="<f8").tofile(f)
        for i, (row, case) in enumerate(
            zip(data["rows"], tr.cases(t, geometry["disk_beam"]), strict=True)
        ):
            cmd = case[3]
            v = np.array(row["voltage_v"])
            for flat in (False, True):
                signal = sim.emission(b, t, z, read, cmd, np.full_like(v, -0.065) if flat else v)
                for k in range(4):
                    phase = k / 4
                    expected = joint["records"][len(entries)]
                    if (
                        expected["index"] != i
                        or expected["phase"] != phase
                        or (expected["group"] == "flat") != flat
                    ):
                        raise ValueError("Replay catalog mismatch")
                    pickup = c.rx.exposures(cmd / (c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), phase)
                    light = c.rx.exposures(matrix @ signal, phase)
                    rng = np.random.default_rng([sim.SEED, i, int(flat), k])
                    blank = np.full((2, 2, 256), t.background_e)
                    blank[1] += t.leakage_e
                    bg, on = sim.mon.noisy(rng, blank, t.read_noise_e, t.well_e).mean(axis=2)
                    counts = sim.mon.noisy(
                        rng, light + t.background_e + t.leakage_e * pickup, t.read_noise_e, t.well_e
                    )
                    np.r_[bg, on - bg].astype("<f8").tofile(f)
                    np.column_stack((counts.T, pickup.T)).astype("<f8").tofile(f)
                    frames = [
                        [round((x - joint["latency_s"]) / t.exposure_s - phase) for x in site]
                        for site in expected["calls_s"]
                    ]
                    truth = (
                        [[], []] if flat else [[x * 1e9 for x in site] for site in row["truth_s"]]
                    )
                    entries.append(
                        dict(
                            group=expected["group"],
                            phase_ns=k * 2500,
                            site=row["site"],
                            expected_frames=frames,
                            truth_ns=truth,
                        )
                    )
    if len(entries) != score.SHAPE[0] or counts.shape[1] != score.SHAPE[1] or t.exposure_s != 1e-5:
        raise ValueError("Unsupported shape or clock")
    record = dict(
        source="simulation",
        physical_validation=False,
        physical_test_ready=False,
        fixture_sha256=score.digest(fixture),
        rows=entries,
        inputs={
            str(p): score.digest(p)
            for p in (prior, tr.SOURCE, tr.MODEL, Path(__file__).relative_to(Path.cwd()))
        },
    )
    (ROOT / "reference.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    for name in ("receiver.cpp", "score.py"):
        shutil.copyfile(Path(__file__).parent / "checkout41" / name, ROOT / name)


if __name__ == "__main__":
    generate()
