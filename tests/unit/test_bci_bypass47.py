from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bci_duplex import bypass47 as b


def test_recovered_photons_exclude_background():
    t = SimpleNamespace(memory_fraction=0.2, background_e=50, read_noise_e=2, well_e=5000)
    signal = np.zeros((2, 2000))
    signal[1] = 400
    blanks = np.full((2, 2, 256), 60.0)
    seed = [47, 1]
    cal, on, off, peak = b.sample(seed, signal, 37, t, blanks)
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(cal, b.sim.mon.noisy(rng, blanks, 2, 5000))
    np.testing.assert_array_equal(on, b.sim.mon.noisy(rng, signal + 87, 2, 5000))
    np.testing.assert_array_equal(off[0], on[0])
    assert (off[1] - on[1]).mean() == pytest.approx(100, abs=1)
    assert peak < 5000
    with pytest.raises(ValueError, match="Saturated"):
        b.sample(seed, signal * 15, 37, t, blanks)
    t.memory_fraction = 1
    with pytest.raises(ValueError, match="split"):
        b.sample(seed, signal, 37, t, blanks)


def test_paired_results():
    report = b.sim.c.r.audit(b.root / "bypass47.json")
    prev = b.sim.c.r.audit(b.root / "readiness42.json")
    assert report["integrated"][0] == prev["c39"]
    assert report["exact_pairs"][0] == prev["pairs"]
    assert report["signal_gain"] == 1.25
    assert report["max_raw_e"] < report["well_e"]
    assert not report["physical_test_ready"] and not report["physical_validation"]
    pairs = [
        sum(arm["frame_estimate"][group]["clean"] for group in ("first", "second"))
        for arm in report["exact_pairs"]
    ]
    for key, n, out in (
        ("causal_changes", 160, report["causal_clean"]),
        ("command_pair_changes", 800, pairs),
    ):
        changes = report[key]
        assert sum(changes.values()) == n
        assert out == [changes["both"] + changes.get(case, 0) for case in ("lost", "gained")]
    for ctrl in report["quiet_100ms"].values():
        assert ctrl["blocks"] == 400
        assert ctrl["false_events"] == [[0, 0], [0, 0]]
