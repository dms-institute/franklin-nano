"""C34 receiver overlap and optical recall controls."""

import numpy as np

from scripts.bci_duplex import candidate34 as s


def test_delayed_command_location_and_no_wrap():
    _, t, _ = s.sim.tr.design()
    cases = list(s.tr.commands(t))
    assert len(cases) == 30
    for i in range(0, len(cases), 3):
        (_, site, _, base), (_, _, _, same), (_, _, _, other) = cases[i : i + 3]
        for cmd in (same, other):
            np.testing.assert_array_equal(cmd[:, :325], base[:, :325])
            assert not cmd[:, 425:].any()
        assert same[:, 350].argmax() == site
        assert other[:, 350].argmax() == 1 - site


def test_overlap_requires_later_pulse_and_causal_call():
    cmd = np.zeros((2, 500))
    cmd[0, 200:300] = cmd[0, 325:425] = 1

    def score(event, call):
        return s.score([[event], []], [[call], []], 0, "same", cmd, 1e-5)

    assert not score(0.0025, 0.00251)["overlap"]
    assert not score(0.0045, 0.00451)["overlap"]
    assert score(0.0035, 0.00353)["overlap"]
    assert score(0.0035, 0.00353)["clean"]
    assert not score(0.0035, 0.00349)["first_on_time"]
    assert not score(0.0035, 0.00356)["clean"]


def test_archived_overlap_and_recall():
    data = s.c.r.audit(s.tr.SOURCE)
    report = s.c.r.audit(s.m.ROOT / "candidate34.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    assert len(data["rows"]) == 30 and len(report["records"]) == 600
    for row in report["summary"]:
        assert row["overlap"] == (0 if row["mode"] == "single" else 40)
        assert row["trials"] == 40
        assert row["clean"] <= row["first_on_time"]
    task = report["first_site"]
    assert set(task["test_gains"]).isdisjoint(task["train_gains"])
    assert task["test_sites"] == [0, 1, 0, 1]
    for x in task["scores"].values():
        assert x["total"] == 1024
        assert x["correct"] / x["total"] == x["accuracy"]
    for key in ("flat_memory", "dark_reset"):
        assert abs(task["scores"][key]["accuracy"] - 0.5) < 0.06


def test_subtraction_does_not_hide_clipping():
    _, t, _ = s.sim.tr.design()
    light = np.full((2, 12), 1e5)
    calls, clips = s.detect(light, np.ones_like(light), 0, t, np.eye(2), 4.9, 0, [1], light)
    assert clips and calls == [[], []]


def test_correction_replays_match_raw_records():
    report = s.c.r.audit(s.m.ROOT / "candidate34.json")
    same = [x for x in report["summary"] if x["mode"] == "same"]
    dark, raw, fit, low, high = same
    assert raw["leak_e"] == fit["leak_e"] and raw["estimate_e"] == 0
    assert 0 < low["leak_e"] < fit["leak_e"] < high["leak_e"]
    assert low["estimate_e"] == fit["estimate_e"] == high["estimate_e"]
    assert fit["clean"] > raw["clean"]
    assert not any(x["clips"] for x in same)
