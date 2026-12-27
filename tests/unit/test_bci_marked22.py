"""Two-location and timing regression tests for the inert optical fixture."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import slot_marker as marker

from scripts.bci_duplex import capture21 as capture

ROOT = Path("runs/bci_duplex")


def test_marker_tracks_slot_and_location():
    x = marker.pattern(64, 80, 220000).astype(float)
    assert (x.sum(-1) == 40).all()
    assert (x.sum(2) == 1).all()
    assert marker.verify(x, 220000).all()
    assert not marker.verify(x[:, :, ::-1], 220000).any()
    assert not marker.verify(np.roll(x, 1, axis=0), 220000).any()
    assert not marker.verify(x[:, ::-1], 220000).any()
    assert not marker.verify(x * 0, 220000).any()
    with pytest.raises(ValueError):
        marker.pattern(5, 2, 220000)


def test_external_analyzer_rejects_parity_preserving_reversal():
    with np.load(ROOT / "marked22_synthetic.npz", allow_pickle=False) as source:
        raw = dict(source)
    data = json.loads((ROOT / "marked22.json").read_text())
    args = (220000, data["reference_c"], data["noise_c"])
    result = capture.assess(raw, *args, marked=True)
    assert result["review_candidate"] and result["correct"] == 1024
    assert not result["physical_validation"] and not result["physical_test_ready"]
    raw["counts_e"][capture.j.HOLD] = raw["counts_e"][capture.j.HOLD, :, ::-1].copy()
    raw["crc32"] = capture.pm.frame_checksums(raw["counts_e"], raw["clipped"])
    result = capture.assess(raw, *args, marked=True)
    assert result["parity_correct"] == 1024
    assert result["wrong_site_records"] == result["faults"] == 1024
    assert not result["review_candidate"]


def test_fixed_replay_and_known_limit():
    path = ROOT / "marked22.json"
    assert (
        sha256(path.read_bytes()).hexdigest() == path.with_suffix(".sha256").read_text().split()[0]
    )
    report = json.loads(path.read_text())
    for name, digest in report["source_sha256"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == digest
    assert report["fixture_period_s"] == pytest.approx(50 * report["required_period_s"])
    assert not report["fixture_timing_ok"] and not report["physical_test_ready"]
    assert len(report["rows"]) == 30
    for r in report["rows"]:
        assert not r["physical_validation"]
        if r["mode"] in ("normal", "loss"):
            assert r["correct"] == 1024 and r["faults"] == 0
        if r["mode"] in ("blank", "double", "flat", "swap"):
            assert r["sent"] == 0
        if r["mode"] == "replay":
            assert r["marker_rejections"] + r["sent"] == 1024 and not r["faults"]
        if r["mode"] == "edge_loss":
            assert r["sent"] == r["faults"] == 1
        if r["mode"] == "before_light":
            assert r["faults"] > 400 and not r["review_candidate"]


def test_feedback_includes_complete_last_response_and_light_control():
    path = ROOT / "feedback22.json"
    data = json.loads(path.read_text())
    assert (
        sha256(path.read_bytes()).hexdigest() == path.with_suffix(".sha256").read_text().split()[0]
    )
    for name, digest in data["source_sha256"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == digest
    samples = np.loadtxt(ROOT / "feedback22.csv", delimiter=",", skiprows=1)
    assert samples[-1, 0] >= data["command_starts_s"][-1] + capture.j.CLOCK["period_s"]
    assert np.allclose(np.diff(samples[:, 0]), 50e-6)
    assert set(data["sent_ports"]) == {0, 1}
    for r in data["rows"]:
        if r["sham"]:
            assert not any(r["target_spikes_per_request"])
        else:
            assert 0 < sum(r["target_spikes_per_request"]) < 5
    assert np.sqrt(np.mean((samples[:, 1:3] - samples[:, 3:5]) ** 2)) == pytest.approx(
        data["rows"][0]["rmse_v"]
    )
