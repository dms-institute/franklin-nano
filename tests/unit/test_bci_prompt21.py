"""Checks for the two-port external memory experiment."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import prompt_memory as pm
from scipy.stats import poisson


def test_limit_against_enumeration():
    # One bin per bit. Enumerate both ports for each of the two bits.
    n = np.arange(20)
    p = np.outer(poisson.pmf(n, 1.2), poisson.pmf(n, 0.8))
    even = (np.outer(p, p) + np.outer(p.T, p.T)) / 2
    odd = (np.outer(p.T, p) + np.outer(p, p.T)) / 2
    optimum = np.maximum(even, odd).sum() / 2
    upper = pm.parity_limit([[2]], (0.5, 0.1), 0.1)
    assert 0.5 < optimum <= upper < 1
    assert pm.parity_limit([[2]], (0.5, 0.1), 1) < upper
    assert pm.parity_limit([[1]], (0.5, 0.1), 0) == 0.5
    with pytest.raises(ValueError):
        pm.parity_limit([[2]], (0.5, 0.5), 0)


def test_frozen_receiver_and_clipped_frames():
    code = np.arange(8) % 4
    y = np.zeros((8, 2, 2, 1))
    for k in range(2):
        y[np.arange(8), k, (code >> k) & 1] = 5
    clip = np.zeros_like(y, bool)
    clip[4, 1, 1] = True
    y[5, 0] = 0
    pred, accepted = pm.decode(y, clip, code[:4])
    assert np.array_equal(pred[[4, 6, 7]], [False, True, False])
    assert accepted[4:].tolist() == [False, False, True, True]
    clip[0, 0, 0] = True
    with pytest.raises(ValueError):
        pm.decode(y, clip, code[:4])


def test_replay_evidence():
    path = Path("runs/bci_duplex/prompt21.json")
    assert (
        sha256(path.read_bytes()).hexdigest() == path.with_suffix(".sha256").read_text().split()[0]
    )
    data = json.loads(path.read_text())
    for p, h in data["source_sha256"].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h
    assert not data["physical_validation"] and not data["physical_test_ready"]
    assert data["voltage_period_s"] == pytest.approx(50e-6)
    assert len(data["rows"]) == 17
    for row in data["rows"]:
        assert row["budget"]["memory_input_per_bin"] == 0
        if row["tile"]["side"] == 1:
            assert row["parity_upper"] < 0.8
        for trial in row["trials"]:
            if not trial["qualified"]:
                assert trial["sent"] == 0
            if trial["mode"] in ("shuffle", "stale_payload"):
                assert trial["wrong_output"] == 0
            if trial["mode"] == "edge_loss":
                assert trial["clean_correct"] == 0 and trial["sent"] <= 1


def test_external_capture_checks_quiet_windows_and_alignment():
    from scripts.bci_duplex.capture21 import SEEDS, assess, c, j, prior

    code = prior.schedule(SEEDS[0])
    y = np.zeros((j.N, 2, 2, c.WIDTH))
    for k in range(2):
        y[np.arange(j.N), k, (code >> k) & 1] = 5
    sent = np.isin(code, (1, 2)).astype(int)
    sent[: c.TRAIN] = -1
    q = np.array([-1e-14, 1e-14])
    raw = dict(
        counts_e=y,
        clipped=np.zeros_like(y, bool),
        frame_id=np.repeat(np.arange(j.N)[:, None], 2, axis=1),
        start_s=np.arange(j.N)[:, None] * j.CLOCK["period_s"] + [0, c.WIDTH * c.DT + c.GAP],
        sent_port=sent,
        edges_c=(sent[:, None] == np.arange(2))[:, :, None] * q,
    )
    raw["crc32"] = pm.frame_checksums(y, raw["clipped"])
    result = assess(raw, SEEDS[0], q, 1e-16)
    assert result["review_candidate"] and not result["physical_test_ready"]
    raw["edges_c"][1, 0] = q
    assert not assess(raw, SEEDS[0], q, 1e-16)["review_candidate"]
    raw["frame_id"][555, 0] += 1
    with pytest.raises(ValueError, match="mismatched"):
        assess(raw, SEEDS[0], q, 1e-16)
    raw["counts_e"][45, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="payload"):
        assess(raw, SEEDS[0], q, 1e-16)
