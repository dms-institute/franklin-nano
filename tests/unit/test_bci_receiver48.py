import numpy as np
import pytest

from scripts.bci_duplex import receiver48 as r


def test_no_credit_for_early_late_duplicate_or_wrong_port():
    truth = [[0.001], []]
    assert r.score(truth, [[0.001025], []])["clean"]
    for x in (0.000999, 0.001026):
        assert not r.score(truth, [[x], []])["clean"]
    assert not r.score(truth, truth[::-1])["clean"]
    assert not r.score(truth, [[0.001, 0.001], []])["clean"]
    assert r.score(truth, [[0.00104], []], 50e-6)["clean"]
    with pytest.raises(ValueError):
        r.score(truth, [[np.nan], []])


def test_causal_filter():
    ref = dict(mixing=np.eye(2), slope=5.0, read=1.0, bleach=0.0)
    y = np.ones((2, 500))
    y[0, 230:] = 1.5
    ends = np.arange(500) * 1e-5

    def detect(x):
        return r.weighted(
            x, np.zeros_like(x), np.zeros((2, 2, 1)), ref, ends, np.ones(31) / 31, -0.02
        )

    before = detect(y)
    y[1, 301:] = 1.5
    after = detect(y)
    assert before[0] == after[0] and before[0][0] < ends[300]
    assert not before[1] and after[1][0] > ends[301]
    y[0, :150] = 0
    with pytest.raises(ValueError):
        detect(y)


def test_archived_receiver():
    report = r.sim.c.r.audit(r.root / "receiver48.json")
    assert not report["physical_test_ready"] and not report["physical_validation"]
    assert sum(report["weights"]) == pytest.approx(1.0)
    for group in report["groups"].values():
        for label in ("baseline", "centered", "weighted"):
            row = group[label]
            assert row["clean"] <= row["clean50"] <= row["records"]
            assert sum(row.get(k, 0) for k in ("hits", "early", "late", "missing")) == row["events"]
    for key in ("flat", "quiet0", "quiet1", "quiet2"):
        assert report["groups"][key]["weighted"]["extra"] == 0


def test_hints_cannot_change_confirmation():
    confirmed = [[0.001020], [0.001050]]
    for hints in ([[], []], [[0.001], [0.001060]], confirmed):
        tagged = list(r.route(confirmed, hints))
        assert [
            [t for p, t, k in tagged if p == j and k == "confirmed"] for j in (0, 1)
        ] == confirmed
    assert not r.compare(confirmed, confirmed, confirmed)
    result = r.compare(confirmed, [[0.00101], [0.001035]], [[0.001], [0.00104]])
    assert result["timely"] == result["premature"] == 1
    assert result["lead_ns"] == 10000
    assert r.compare([[], []], [[0.001], []], [[], []])["unconfirmed"] == 1
