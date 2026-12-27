import numpy as np
import pytest

from scripts.bci_duplex import dual53 as d


def test_disjoint_collection():
    for cfg in d.CONFIGS.values():
        b = d.budget(0.28, *cfg)
        assert b["direct"] + b["reserved"] + b["lost"] == pytest.approx(1)
        assert b["direct"] + b["reserved"] <= b["collected"] <= 1
    with pytest.raises(ValueError):
        d.budget(0.51, 2, 0.85, 0)


def test_independent_detectors():
    signal = np.full(20000, 100.0)
    rng = np.random.default_rng(53)
    x, _ = d.acquire(rng, signal, 5, d.CONFIGS["reserved"], 3, 5000)
    mean = 2 * 1.7 * (80 + 5)
    assert x.mean() == pytest.approx(mean, abs=0.6)
    assert x.var() == pytest.approx(mean + 2 * 9, rel=0.04)
    with pytest.raises(ValueError, match="Saturated"):
        d.acquire(rng, signal, 5, d.CONFIGS["opposed"], 3, 50)
    with pytest.raises(ValueError, match="Invalid"):
        d.acquire(rng, -signal, 0, d.CONFIGS["original"], 3, 5000)


@pytest.mark.parametrize("seed", [530000, 530001])
def test_archive(seed):
    report = d.s.c.r.audit(d.r.root / f"dual53_{seed}.json")
    assert report["seed"] == seed
    assert not report["physical_test_ready"] and not report["physical_validation"]
    assert set(report["results"]) == set(d.CONFIGS)
    for name, arm in report["results"].items():
        assert 0 < arm["peak_e"] < 5000
        groups = arm["groups"]
        for group, size in (("integrated", 512), ("shifted", 1280), ("pairs", 512), ("flat", 512)):
            row = groups[group]
            assert row["clean"] <= row["clean50"] <= row["records"] == size
            assert row["events"] == sum(row.get(k, 0) for k in ("early", "late", "hits", "missing"))
        if name != "original":
            for i in range(3):
                assert groups[f"quiet{i}"]["records"] == 320


def test_reference_fields_match_original_local_reconstruction():
    import json

    manifest = d.r.root / "receiver35" / "manifest.json"
    original = d.s.mon.frozen()[1]
    calibration = json.loads(manifest.read_bytes())
    for field in ("kit_sha256", "bleach", "slope", "sample_s"):
        assert original[field] == calibration[field]
