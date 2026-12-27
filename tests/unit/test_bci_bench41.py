"""Digital fixture conformance and independent completion-clock faults."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.bci_duplex.checkout41 import score as s

ROOT = Path("runs/bci_duplex/checkout41")


def inputs():
    ref = json.loads((ROOT / "reference.json").read_text())
    raw = np.fromfile(ROOT / "host.bin", dtype=s.FORMAT).reshape(s.SHAPE)
    return raw, ref


def test_archive_matches_every_frame():
    raw, ref = inputs()
    for name, digest in ref["inputs"].items():
        assert s.digest(Path(name)) == digest
    assert s.digest(ROOT / "fixture.bin") == ref["fixture_sha256"]
    report = s.score(raw, ref)
    assert report["mismatched_frames"] == 0
    assert not report["physical_validation"] and not report["physical_test_ready"]
    assert report["failed_controls"] == 0
    archived = json.loads((ROOT / "scored.json").read_text())
    assert archived["result_sha256"] == s.digest(ROOT / "host.bin")
    assert all(archived[k] == v for k, v in report.items())


def test_external_latency_scored_without_retiming():
    raw, ref = inputs()
    raw["ns"] = np.arange(s.SHAPE[1]) * 10000 + 5000
    result = s.score(raw, ref, external=True)
    assert result["clean_active"] == 152 and result["source"] == "external/unverified"
    assert not result["physical_validation"]
    raw["ns"] += 100000
    assert s.score(raw, ref, external=True)["clean_active"] == 0
    with pytest.raises(ValueError):
        s.score(raw, ref, external=True, release_floor=True)
    raw["ns"][1, 700] = 1
    with pytest.raises(ValueError):
        s.score(raw, ref, external=True)


def test_queue_stall_and_reset():
    cost = np.array([[24000, 1000, 1000, 300], [100, 100, 100, 100]])
    assert s.queue(cost).tolist() == [[24000, 25000, 26000, 30300], [100, 10100, 20100, 30100]]


def test_capture_faults_and_extra_calls():
    raw, ref = inputs()
    for key, value in (("frame", 42), ("row", 6), ("fault", 1), ("mask", 4)):
        orig = raw[key][0, 1]
        raw[key][0, 1] = value
        with pytest.raises(ValueError):
            s.verify(raw)
        raw[key][0, 1] = orig
    raw["mask"][4, 500] = 1
    result = s.score(raw, ref)
    assert result["failed_controls"] == 1 and result["mismatched_frames"] == 1
