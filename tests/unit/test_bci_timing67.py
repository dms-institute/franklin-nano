import numpy as np
import pytest

from scripts.bci_duplex import quiet68 as q
from scripts.bci_duplex import timing67 as x


def test_noncausal_and_invalid_edges():
    trace = np.array([-2.0, -1.0, 1.0, 4.0])
    clock = np.arange(4) * 1e-5
    assert x.it.crossings(trace, clock, [clock[2]], 0) == pytest.approx([15e-6])
    assert x.it.crossings(trace[:3], clock[:3], [clock[2]], 0) == pytest.approx([15e-6])
    for calls in ([15e-6], [clock[3]], [clock[1]], [clock[2], clock[2]]):
        with pytest.raises(ValueError):
            x.it.crossings(trace, clock, calls, 0)


def test_stricter_pair_and_order():
    truth = [[1e-3], [1.03e-3]]
    calls = [[1.02e-3], [1.04e-3]]
    assert x.y.event_score(truth, calls)["clean"]
    assert x.accepted(truth, 0) and not x.accepted(calls, 0)
    assert x.accepted(truth[::-1], 1) and not x.accepted(truth, 1)
    assert not x.accepted([[], []], 0)


def test_phase_substitution_rejected():
    trial = dict(case=0, trial=0, gain=1, mode="quiet", site=0, truth_s=[[], []])
    rows = [
        dict(trial, group=g, rep=0, phase=p, calls_s=[[], []])
        for g in ("simulated", "flat")
        for p in (0.0, 0.25, 0.5, 0.75)
    ]
    assert len(x.complete(rows, [trial])) == 1
    rows[0]["phase"] = rows[4]["phase"] = 0.125
    with pytest.raises(ValueError, match="phase"):
        x.complete(rows, [trial])


def test_interval_archive():
    data = x.s.c.r.audit(x.r.root / "timing67.json")
    assert data["records"] == 1312 and data["histories"] == 328
    assert len(data["rows"]) == 320 and not data["physical_test_ready"]
    for row in data["rows"]:
        assert row["strict"] == (row["original"] and x.accepted(row["calls_s"], row["site"]))
        for est, call in zip(row["estimate_s"], row["calls_s"], strict=True):
            assert all(0 <= b - a <= 1e-5 + 1e-15 for a, b in zip(est, call, strict=True))
    for key, hist in data["passed_phases"].items():
        assert sum(hist.values()) == 328
        assert sum(int(k) * v for k, v in hist.items()) == data["totals"][key]
    assert data["totals"]["original"] - data["totals"]["strict"] == 15


def test_quiet_bounds():
    assert q.upper_bound(0, 512) == pytest.approx(1 - (0.05 / 6) ** (1 / 512))
    assert q.upper_bound(0, 512) < 0.01 < q.upper_bound(1, 512)
    assert q.upper_bound(512, 512) == 1
    with pytest.raises(ValueError):
        q.upper_bound(2, 1)
    data = x.s.c.r.audit(x.r.root / "quiet68.json")
    assert data["scored_frames"] * data["frame_period_s"] == pytest.approx(0.1)
    assert set(data["conditions"]) == set(q.MODES)
    assert not data["physical_test_ready"] and not data["physical_validation"]
    for item in data["conditions"].values():
        assert set(item["ports"]) == set("AB")
        for port in item["ports"].values():
            count = len({v["block"] for v in port["failures"]})
            assert count == port["failed_blocks"]
            assert port["upper_probability"] == pytest.approx(
                q.upper_bound(count, data["blocks_per_condition"])
            )
