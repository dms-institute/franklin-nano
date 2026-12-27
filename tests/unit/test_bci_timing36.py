"""Deadline accounting, causal operation and immutable receiver evidence."""

import json

import numpy as np
import pytest

from scripts.bci_duplex import timing36 as t


def fixture():
    root = t.r.ROOT
    ref = json.loads((root / "manifest.json").read_text())
    with np.load(root / "targets.npz", allow_pickle=False) as kit:
        return kit["signal_e"][0], kit["pickup"][0], np.zeros((2, 2, 256)), ref, kit["end_s"][0]


def test_prefix_unchanged_and_latency_counted():
    counts, monitor, blanks, ref, ends = fixture()

    def replay(n, delay):
        return t.calibrated(counts[:, :n], monitor[:, :n], blanks, ref, ends[:n], -0.016, delay)

    early = replay(500, 0.0)
    assert len(early[0]) == 1
    assert early == replay(1600, 0.0)
    assert replay(1600, 15e-6)[0][0] == pytest.approx(early[0][0] + 15e-6)
    with pytest.raises(ValueError):
        replay(1600, -1e-6)
    with pytest.raises(ValueError):
        replay(100, 0.0)


def test_preamble_fault_and_static_scale():
    counts, monitor, blanks, ref, ends = fixture()

    def play(x):
        return t.calibrated(x, monitor, blanks, ref, ends, -0.016, 0.0)

    assert play(counts) == play(counts * 1.03)
    with pytest.raises(ValueError):
        play(counts * 0.65)
    monitor[0, 80] = 1
    with pytest.raises(ValueError):
        play(counts)


def test_deadline_and_gap_are_independent():
    row = dict(truth_s=[[0.001], [0.00105]], site=0, mode="close", flat=False)
    assert t.check(row, [[0.00101], [0.00109]])["gap_only"]
    assert t.check(row, [[0.00106], [0.00111]])["late"] == 2
    assert t.check(row, [[0.00102], [0.00107]])["clean"]


def test_holdout_and_integrity():
    ref = json.loads((t.r.ROOT / "manifest.json").read_text())
    report = t.r.c.r.audit(t.r.m.ROOT / "timing36.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    assert report["kit_sha256"] == ref["kit_sha256"]
    assert {ref["rows"][i]["gain"] for i in report["held_rows"]} == {0.9, 1.1}
    assert len(report["held_rows"]) == 128
    for values in report["summary"].values():
        assert sum(x["n"] for x in values.values()) == 1024
    assert sum(x["normalized"] for x in report["draws"]) > sum(
        x["previous"] for x in report["draws"]
    )
