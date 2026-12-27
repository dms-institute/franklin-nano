from collections import Counter

import numpy as np
import pytest

from scripts.bci_duplex import repeat61 as x


def test_no_lookahead_and_no_change_to_first_pulse():
    gates = np.zeros((2, 2, 200))
    gates[:, :, 30:100] = 1
    gates[:, :, 125:175] = 1
    frames = 100 + gates * 7
    blanks = np.ones((2, 2, 2, 256))
    blanks[:, 1] += 8
    coeff = np.zeros((2, 2, 3))
    coeff[:, :, 0] = 6
    out = x.model.correct(frames, blanks, gates, coeff)
    assert np.all(out[:, :, 125:175] == 101)
    baseline = x.old.pulse_background.correct(frames, blanks, gates)
    np.testing.assert_array_equal(out[:, :, :125], baseline[:, :, :125])
    for stop in range(1, 201):
        prefix = x.model.correct(frames[:, :, :stop], blanks, gates[:, :, :stop], coeff)
        np.testing.assert_array_equal(prefix, out[:, :, :stop])


def test_fit_requires_diversity():
    with pytest.raises(ValueError, match="diversity"):
        x.model.fit({(0, 0): np.ones((6, 4))})
    with pytest.raises(ValueError, match="calibration"):
        x.model.correct(
            np.zeros((2, 2, 30)),
            np.broadcast_to(np.array([1, 2])[None, :, None, None], (2, 2, 2, 256)),
            np.zeros((2, 2, 30)),
            np.full((2, 2, 3), np.nan),
        )


def test_held_out():
    report = x.s.c.r.audit(x.r.root / "repeat61.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    assert set(report["train"]).isdisjoint(report["test"])
    assert report["training_samples_per_detector"] == 3 * 4 * 16
    pairs = []
    for method in ("prior", "repeat"):
        rows = [row for row in report["rows"] if row["method"] == method]
        x.old.check_controls(rows)
        pairs.append(
            [(row["case"], row["phase"], row["rep"], row["truth_s"], row["group"]) for row in rows]
        )
        assert {row["gain"] for row in rows} == set(report["test"])
        counts = Counter()
        for row in rows:
            if row["group"] == "flat":
                continue
            score = x.r.score(row["truth_s"], row["calls_s"])
            counts.update(score)
            assert row["score"]["joint_clean"] == int(
                x.old.actuated(row["truth_s"], "same", row["site"]) and score["clean"]
            )
        assert counts["records"] == counts["events"] == 512
        for key, val in counts.items():
            assert report["totals"][method][key] == val
    assert pairs[0] == pairs[1]


def test_full_catalog():
    baseline = x.s.c.r.audit(x.r.root / "pickup60.json")
    report = x.s.c.r.audit(x.r.root / "joint62.json")
    assert not report["physical_test_ready"] and not report["physical_validation"]
    x.old.check_controls(report["rows"])
    counts = Counter()
    for before, after in zip(baseline["rows"], report["rows"], strict=True):
        for key in ("case", "phase", "rep", "group", "mode", "gain", "site", "truth_s"):
            assert before[key] == after[key]
        if after["mode"] != "same":
            assert before["calls_s"] == after["calls_s"]
        if after["group"] == "simulated":
            score = x.r.score(after["truth_s"], after["calls_s"])
            counts.update(score)
            assert after["score"]["joint_clean"] == int(
                score["clean"] and x.old.actuated(after["truth_s"], after["mode"], after["site"])
            )
    assert counts["events"] == 1920
    for key, value in counts.items():
        assert report["totals"]["simulated"][key] == value
