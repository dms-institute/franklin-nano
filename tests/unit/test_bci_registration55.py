from collections import Counter

import numpy as np
import pytest

from scripts.bci_duplex.registration55 import dual_frame, r, s


def test_arrival_and_veto():
    ids = np.tile(np.arange(6), (2, 1))
    ends = ids.astype(float)
    ends[1] += 0.25
    raw = np.ones((2, 2, 6))
    bad = np.zeros_like(raw, bool)

    def merge(order=("AB", "AB")):
        return dual_frame.merge(raw, ids, ends, bad, order, 1.0, np.arange(6))

    x, t = merge()
    np.testing.assert_array_equal(x, 2)
    np.testing.assert_array_equal(t, ends[1])
    with pytest.raises(ValueError, match="port"):
        merge(("AB", "BA"))
    bad[1, 0, 2] = True
    with pytest.raises(ValueError, match="Clipped"):
        merge()
    bad[:] = False
    ids[0, 3] = 2
    with pytest.raises(ValueError, match="frame"):
        merge()
    ids[0, 3] = 3
    ends[1, 3] += 0.01
    with pytest.raises(ValueError, match="clock"):
        merge()
    ends[1] = ends[0] + 1
    with pytest.raises(ValueError, match="clock"):
        merge()


def test_registration_replay():
    report = s.c.r.audit(r.root / "registration55.json")
    baseline = s.c.r.audit(r.root / "factor54.json")
    source = s.c.r.audit(s.tr.SOURCE)
    assert not report["physical_test_ready"] and not report["physical_validation"]

    def key(x):
        return (x["case"], x["phase"], x["rep"])

    original = {
        key(x): x["calls_s"]
        for x in baseline["rows"]
        if x["views"] == 2 and x["transmission"] == 0.85
    }
    totals = {}
    seen = set()
    for x in report["rows"]:
        label = f"{x['offset_m'] > 0}_{x['skew_s'] > 0}"
        assert (label, key(x)) not in seen and key(x) in original
        seen.add((label, key(x)))
        if label == "False_False":
            assert x["calls_s"] == original[key(x)]
        score = r.score(source["rows"][x["case"]]["truth_s"], x["calls_s"])
        assert score == x["score"]
        totals.setdefault(label, Counter()).update(score)
    assert len(seen) == 2048 and totals == report["totals"]
