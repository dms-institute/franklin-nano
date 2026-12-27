"""Nonliving receiver kit. Exercise negative controls through the actual file reader."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.bci_duplex import bench
from scripts.bci_duplex.prepare_bench import collective

ROOT = Path(__file__).resolve().parents[2] / "runs/bci_duplex"
KIT = ROOT / "bench"


def test_bounds():
    source = json.loads((ROOT / "late_probe.json").read_bytes())
    one = collective(source, 1)
    result = collective(source, 420)
    assert result["max_mean_loss_e"] == pytest.approx(one["max_mean_loss_e"] * 420)
    assert 0.5008 < result["accuracy_upper"] < 0.5009
    ceiling = source["dyes"]["2"]["cases"]["tile_concentrated"]["write_ceiling"]
    assert collective(source, 800000)["accuracy_upper"] == ceiling
    with pytest.raises(ValueError):
        collective(source, 0)


def test_fixed_stimuli():
    info = bench.verify(KIT)
    plan = bench.load_plan(KIT)[4:]
    a, b = plan["a_bin"], plan["b_bin"]
    assert np.bincount((a >= 0) * 1 + (b >= 0) * 2).tolist() == [512] * 4
    assert (b - a == info["gap_bins"]).sum() == 256
    assert (a - b == info["gap_bins"]).sum() == 256
    assert (plan["a_profile"] != 0).all() and (plan["b_profile"] != 0).all()
    for i, a, b, gate in bench.targets(KIT):
        if i < 4:
            assert [v.mean() for v in (a, b, gate)] == [float(i == j) for j in (1, 2, 3)]
        else:
            assert gate.sum() == 400
            assert min(a.min(), b.min()) > 0
            assert a[:500].mean() == b[:500].mean() == 1


@pytest.fixture(scope="module")
def short_kit(tmp_path_factory):
    # Short runs are for input validation only. They cannot meet the confidence limits.
    root = tmp_path_factory.mktemp("kit")
    for name in bench.INPUTS:
        shutil.copyfile(KIT / name, root / name)
    cfg = bench.verify(KIT)
    cfg["per_code"] = 32
    bench.save(root / "config.json", cfg)
    bench.make_plan(root, cfg)
    bench.save(root / "manifest.json", {p: bench.digest(root / p) for p in bench.INPUTS})
    bench.simulate(root, root, "nominal")
    return root


def test_external_capture_unverified(short_kit):
    r = bench.assess(short_kit, short_kit)
    assert not r["physical_validation"] and r["simulation_seed"] is None
    assert r["source"] == "external/unverified"
    assert all(r["checks"][k] for k in ("challenge", "modulation", "held_out_noise"))
    assert not r["passed"]


@pytest.mark.parametrize(
    "mode,gate", [("skew", "timing"), ("low_light", "rest"), ("leak", "leakage")]
)
def test_bad_receiver(short_kit, tmp_path, mode, gate):
    bench.simulate(short_kit, tmp_path, mode)
    r = bench.assess(short_kit, tmp_path)
    assert not r["checks"][gate]
    if mode == "skew":
        assert r["metrics"]["pair_recovery"]["rate"] < 0.1


@pytest.mark.parametrize(
    "issue", ["clip", "clock", "nan", "missing", "duplicate", "drop", "trigger"]
)
def test_invalid_timing(short_kit, tmp_path, issue):
    with (short_kit / "markers.csv").open() as f:
        rows = list(csv.reader(f))
    active = next(row for row in rows[5:] if row[1])
    if issue == "missing":
        rows.pop()
    elif issue == "duplicate":
        rows[6] = rows[5]
    else:
        col, value = {
            "clip": (4, "1"),
            "clock": (3, "0.000011"),
            "nan": (1, "nan"),
            "drop": (5, "1"),
            "trigger": (1, "0.0"),
        }[issue]
        active[col] = value
    path = tmp_path / "markers.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(ValueError):
        bench.read_marks(path, bench.load_plan(short_kit), bench.verify(short_kit))


@pytest.mark.parametrize(
    "issue", ["missing_challenge", "noiseless", "excess_gain", "clip", "nan", "flat_cal"]
)
def test_corrupt_capture(short_kit, tmp_path, issue):
    for name in ("raw.npy", "markers.csv"):
        shutil.copyfile(short_kit / name, tmp_path / name)
    raw = np.load(tmp_path / "raw.npy", mmap_mode="r+")
    if issue in ("clip", "nan", "flat_cal"):
        raw[0, 0, :] = {"clip": 5000, "nan": np.nan, "flat_cal": 59}[issue]
        raw.flush()
        with pytest.raises(ValueError):
            bench.assess(short_kit, tmp_path)
        return
    if issue == "missing_challenge":
        for i, row in enumerate(bench.load_plan(short_kit)):
            if i >= 4:
                k = row["artifact_bin"]
                raw[i, :, k : k + 400] = raw[i, :, :400]
    elif issue == "noiseless":
        raw[4:, :2, :500] = raw[4:, :2, :500].mean(axis=2, keepdims=True)
    else:
        for i, a, b, _ in bench.targets(short_kit):
            if i >= 4:
                raw[i, :2] += 300 * (np.stack([a, b]) - 1)
    raw.flush()
    r = bench.assess(short_kit, tmp_path)
    gate = {
        "missing_challenge": "challenge",
        "noiseless": "held_out_noise",
        "excess_gain": "modulation",
    }[issue]
    assert not r["checks"][gate]


def test_tamper(short_kit, tmp_path):
    for name in (*bench.INPUTS, "manifest.json"):
        shutil.copyfile(short_kit / name, tmp_path / name)
    (tmp_path / "schedule.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        bench.verify(tmp_path)
