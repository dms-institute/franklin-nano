from collections import Counter

from scripts.bci_duplex.factor54 import r, s


def test_fixed_first_view_catalog_and_deadlines():
    report = s.c.r.audit(r.root / "factor54.json")
    source = s.c.r.audit(s.tr.SOURCE)
    assert not report["physical_test_ready"] and not report["physical_validation"]
    assert report["deadline_s"] == 25e-6
    counts = {}
    keys = set()
    for row in report["rows"]:
        arm = (row["views"], row["transmission"])
        key = (*arm, row["case"], row["phase"], row["rep"])
        assert key not in keys
        keys.add(key)
        assert 0 < row["peak_e"] < 5000
        ref = source["rows"][row["case"]]
        assert ref["gain"] in (0.9, 1.1) and ref["actuation_ok"]
        score = r.score(ref["truth_s"], row["calls_s"])
        assert score == row["score"]
        counts.setdefault(f"{arm[0]}_{arm[1]}", Counter()).update(score)
    assert counts == report["totals"]
    assert keys == {
        (v, t, i, k / 4, j)
        for v in (1, 2)
        for t in (0.5, 0.85)
        for i, row in enumerate(source["rows"])
        if row["gain"] in (0.9, 1.1)
        for k in range(4)
        for j in range(8)
    }
    for group in counts.values():
        assert group["events"] == 768 and group["records"] == 512
