import pytest

from scripts.bci_duplex import readiness42 as a


def test_gap_is_relative_to_actual_truth():
    truth = [[0.001], [0.001048]]
    assert a.score(truth, [[0.000975], [0.001048]])["clean"]
    assert not a.score(truth, [[0.000975], [0.001049]])["clean"]
    assert not a.score(truth, [[0.001025], [0.001023]])["clean"]
    assert a.score(truth[::-1], truth[::-1])["clean"]


def test_site_matching_and_duplicates():
    truth = [[0.001], []]
    assert a.score(truth, truth[::-1])["hits"] == 0
    duplicate = a.score(truth, [[0.001, 0.001], []])
    assert duplicate["hits"] == duplicate["unmatched"] == 1 and not duplicate["clean"]
    assert not a.score(truth, [[0.00102501], []])["clean"]
    with pytest.raises(ValueError):
        a.score(truth, [[float("nan")], []])


def test_frame_estimate_does_not_erase_latency():
    d = a.summarize([("single", [[0.001], []], [[0.00109], []], [[0.00102], []])])
    assert d["reported"]["active"]["hits"] == 0
    assert d["frame_estimate"]["active"]["hits"] == 1


def test_replay_and_long_controls():
    report = a.sim.c.r.audit(a.root / "readiness42.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    result = a.archive(
        a.sim.c.r.audit(a.sim.tr.SOURCE), a.sim.c.r.audit(a.root / "candidate39.json")
    )
    for name, data in result.items():
        assert report[name] == data
    assert result["c39"]["frame_estimate"] == result["host41"]["frame_estimate"]
    assert result["host41"]["reported"]["active"]["hits"] == 168
    assert report["spacing_m"] == 5e-6 and report["gap_s"] == 50e-6
    pairs = report["pairs"]["frame_estimate"]
    assert pairs["active"]["records"] == 1200
    assert (
        sum(report["ports"]["frame_estimate"][p]["hits"] for p in ("commanded", "other"))
        == pairs["first"]["hits"] + pairs["second"]["hits"]
    )
    for control in report["quiet_100ms"].values():
        assert control["scored_frames"] == 10000 and control["blocks"] == 400
        assert control["flagged_per_port"] == [0, 0]
    assert 0.0074 < report["zero_failure_upper95"] < 0.0075
