"""Independent clock and inverse checks for rolling optical capture."""

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import shutter as s

from scripts.bci_duplex.shutter27 import audit, m


def test_phase_sweep_matches_exhaustive_half_ticks():
    rng = np.random.default_rng(27)
    for _ in range(40):
        rows, line, period, pairs = map(int, rng.integers([1, 0, 4, 1], [9, 12, 22, 12]))
        dt = int(rng.integers(1, period // 2 + 1))
        counts = []
        for p in range(2 * period):
            a, _ = s.windows(rows, 2 * line, 2 * period, 2 * period, 2 * pairs, 2 * dt, p)
            np.testing.assert_allclose(a.sum(0), rows)
            counts.append(int((a[:, ::2] == a[:, 1::2]).all(0).sum()))
        b = s.blind_range(rows, line, period, 2 * pairs, dt)
        for key, fn in (("best", min), ("worst", max)):
            assert counts[b[key + "_phase_twice"]] == fn(counts)
        assert [b["minimum"], b["maximum"]] == [min(counts), max(counts)]


def test_gate_deadlines_and_noise():
    a, ends = s.windows(1, 0, 4, 4, 10, 4, 1)
    g = s.causal_noise_gain(10, 5, 0.25)
    for i, n in enumerate((5, 10)):
        weights = np.linalg.solve(a[ends <= 4 * n, :n].T, np.r_[np.zeros(n - 5), np.ones(5)])
        assert np.linalg.norm(weights) / np.sqrt(5) == pytest.approx(g[i])
    assert s.gate_screen(np.eye(10), np.arange(1, 11) + 1, 1, 5) == dict(
        gates=2, offline=2, by_gate_end=0
    )
    with pytest.raises(ValueError):
        s.blind_range(1, 0, 1, 10, 1)


def test_fixture_and_synthetic_controls():
    report = audit(m.ROOT / "shutter27.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    fixture, gate, fast = report["cases"]
    assert fixture["exact_blind_range"] == [14, 26]
    aligned = fixture["samples"][0]
    assert aligned["pair_rank"] == 24 and aligned["offline"] == 8
    assert gate["samples"][0]["offline"] == 16 and gate["samples"][0]["pair_rank"] == 8
    assert fast["samples"][0]["by_gate_end"] == 16
    assert all(d["pair_rank"] == 40 for d in fast["samples"])
    assert fast["samples"][1]["causal_read_noise_gain"][-1] > 1e36
