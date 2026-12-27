from collections import Counter

import numpy as np
import pytest

from scripts.bci_duplex import pickup60 as x


def test_camera_correction_is_causal():
    blank = np.ones((2, 2, 2, 256))
    blank[:, 1] += 10
    gate = np.zeros((2, 2, 64))
    gate[:, :, 15] = 0.5
    gate[:, :, 16:28] = 1
    gate[:, :, 40:50] = 1
    frames = 100 + gate * np.array([[8, 9], [12, 11]])[:, :, None]
    result = x.pulse_background.correct(frames, blank, gate)
    np.testing.assert_allclose(result[:, :, 24:], 100)
    np.testing.assert_allclose(result[:, :, :24], (frames - 10 * gate)[:, :, :24])
    for stop in range(1, 64):
        prefix = x.pulse_background.correct(frames[:, :, :stop], blank, gate[:, :, :stop])
        np.testing.assert_array_equal(result[:, :, :stop], prefix)
    gate[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        x.pulse_background.correct(frames, blank, gate)


def test_no_response_cannot_pass_command():
    events = [[], []]
    assert x.r.score(events, events)["clean"]
    assert not x.actuated(events, "single", 0)
    assert x.actuated(events, "quiet", 0)
    assert not x.actuated([[0.0038]], "single", 0)
    assert not x.actuated([[np.nan], []], "single", 0)
    assert x.actuated([[0.0038], [0.00385]], "close", 0)
    assert not x.actuated([[0.0038], [0.00385]], "close", 1)
    assert not x.actuated([[0.0031], []], "same", 0)
    assert not x.actuated([[0.0043], []], "same", 0)
    assert x.actuated([[0.0038], []], "same", 0)


def test_archive_and_control_pairing():
    report = x.s.c.r.audit(x.r.root / "pickup60.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    x.check_controls(report["rows"])
    assert len(report["rows"]) == 2624
    counts = Counter()
    cases = set()
    for row in report["rows"]:
        score = x.r.score(row["truth_s"], row["calls_s"])
        if row["group"] == "flat":
            assert not score["events"] and not score["extra"] and score["clean"]
            assert "joint_clean" not in row["score"]
            continue
        cases.add(row["case"])
        passed = x.actuated(row["truth_s"], row["mode"], row["site"])
        assert row["score"]["joint_clean"] == int(passed and score["clean"])
        counts.update(row["score"])
    assert len(cases) == 41
    assert counts["events"] == 1920 and counts["records"] == 1312
    for key, value in counts.items():
        assert report["totals"]["simulated"][key] == pytest.approx(value)
    assert report["by_mode"]["simulated_same"]["hits"] > 0


def test_reject_corrupt_controls():
    pair = [
        dict(
            case=0,
            site=0,
            gain=1,
            mode="quiet",
            phase=0,
            rep=0,
            group=g,
            truth_s=[[], []],
            calls_s=[[], []],
        )
        for g in ("simulated", "flat")
    ]
    x.check_controls(pair)
    with pytest.raises(ValueError, match="duplicate"):
        x.check_controls(pair + pair)
    with pytest.raises(ValueError, match="Missing"):
        x.check_controls(pair[:1])
    pair[1]["calls_s"] = [[0.003], []]
    with pytest.raises(ValueError, match="Unexpected"):
        x.check_controls(pair)
