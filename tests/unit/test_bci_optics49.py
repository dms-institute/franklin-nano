import numpy as np
import pytest

from scripts.bci_duplex import optics49 as o


def test_noise_components():
    rng = np.random.default_rng(123)
    mean = np.full((2, 10000), 300.0)
    x, y, peak, shot, read = o.split(rng, mean, 1.2, 5000)
    np.testing.assert_allclose(x - shot, read - mean, atol=1e-12)
    assert np.all(y >= x) and peak < 5000
    assert np.var(shot) == pytest.approx(300, rel=0.05)
    assert np.var(read) == pytest.approx(1.44, rel=0.05)
    with pytest.raises(ValueError, match="saturation"):
        o.split(rng, mean, 1.2, 500)
    with pytest.raises(ValueError, match="mean"):
        o.split(rng, -mean, 1.2, 5000)


def test_outer_gains_excluded():
    for g in (0.9, 1.1):
        with pytest.raises(ValueError, match="split"):
            o.train([(g, None, None, None)], 1e-5)
    with pytest.raises(ValueError, match="Empty"):
        o.train([], 1e-5)


def test_ablation():
    d = o.s.c.r.audit(o.r.root / "optics49.json")
    assert not d["physical_test_ready"] and not d["physical_validation"]
    assert d["peak_e"] < 5000
    for name in ("weights", "guard_weights"):
        assert min(d[name]) >= 0 and sum(d[name]) == pytest.approx(1)
    for group in ("integrated", "pairs"):
        rows = d["groups"][group]
        assert rows["no_noise"]["clean"] == 512
        for row in rows.values():
            assert row["clean"] <= row["clean50"] <= row["records"] == 512
            assert row["events"] == sum(row.get(x, 0) for x in ("hits", "early", "late", "missing"))
    for g in ("quiet0", "quiet1", "quiet2"):
        assert d["groups"][g]["guarded"]["clean"] == 320


def test_replication_keeps_calibration_frozen():
    first, repeat = [
        o.s.c.r.audit(o.r.root / name) for name in ("optics49.json", "optics49_490001.json")
    ]
    assert first["seed"] != repeat["seed"]
    for key in ("guard_weights", "guard_threshold_v", "weights", "threshold_v"):
        assert first[key] == repeat[key]
    for group in ("integrated", "pairs"):
        assert first["groups"][group]["no_noise"] == repeat["groups"][group]["no_noise"]
        assert first["groups"][group]["nominal"] != repeat["groups"][group]["nominal"]
