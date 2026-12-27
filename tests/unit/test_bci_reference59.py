from collections import Counter, defaultdict

import numpy as np
import pytest

from scripts.bci_duplex import reference59 as x


def test_reference_per_view():
    bg = np.arange(4).reshape(2, 2, 1) + 5
    blank = np.repeat(np.stack((bg, bg + 3), axis=1), 256, axis=-1)
    stray = np.arange(24.0).reshape(2, 2, 6)
    frames = stray + 17
    np.testing.assert_allclose(
        x.subtract(frames, stray, blank), np.broadcast_to(bg + 17, frames.shape)
    )
    with pytest.raises(ValueError):
        x.subtract(frames, stray[:1], blank)
    stray[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        x.subtract(frames, stray, blank)


def test_post_calibration():
    v = np.array([[100.0, -0.06, 0.0], [100.0, -0.05, -0.01]])
    m = x.errors(np.zeros_like(v), v, 1)
    assert m["samples"] == 4 and m["active_samples"] == 2
    assert m["squared_v"] == pytest.approx(0.0062)
    assert m["active_squared_v"] == pytest.approx(0.0001)


def test_all_commands_and_controls():
    report = x.s.c.r.audit(x.r.root / "reference59.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    assert report["direct_fraction"] == pytest.approx(0.8)
    assert report["storage"]["max_abs_photon_residual"] < 1e-4
    assert len(report["storage"]["paired_photons_by_record"]) == 41
    groups = defaultdict(Counter)
    keys = defaultdict(set)
    for row in report["rows"]:
        group = row["group"]
        keys[group].add((row["case"], row["phase"], row["rep"]))
        score = x.r.score(row["truth_s"], row["calls_s"])
        for key, val in score.items():
            assert row["score"][key] == val
        groups[group].update(row["score"])
    assert set(groups) == {"none", "matched", "none_flat", "matched_flat"}
    for name, scores in groups.items():
        assert len(keys[name]) == scores["records"] == 41 * 4 * 8
        assert keys[name] == keys["matched"]
        assert scores["events"] == (0 if name.endswith("_flat") else 60 * 32)
        total = report["totals"][name]
        for key, value in scores.items():
            assert total[key] == pytest.approx(value)
        assert total["rmse_v"] == pytest.approx((scores["squared_v"] / scores["samples"]) ** 0.5)
