"""Causal windows and strict matching under fresh detector noise."""

import numpy as np
import pytest

from scripts.bci_duplex.confirm29 import confirm, evaluate, m, r, rx


def test_intervening_reset_and_rearm():
    x = np.array([[1, -65, -65, -65, -65, 1, 1, 1, 1, 1, 1], [-65] * 11]) * 1e-3
    ends = np.arange(1, 12, dtype=float)
    assert rx.crossings(x, ends, 5) == [[6.0], []]
    assert confirm.sustained(x, ends, 6) == [[11.0], []]
    for i in range(6, 12):
        assert confirm.sustained(x[:, :i], ends[:i], 6)[0] == ([11.0] if i == 11 else [])
    with pytest.raises(ValueError):
        confirm.sustained(x, ends[::-1], 2)


def test_matches_streaming_reference():
    rng = np.random.default_rng(2929)
    x = rng.choice([-0.065, -0.040, -0.01, 0, 0.02], (2, 3000))
    ends = np.arange(1, 3001) * 10e-6
    for length in range(2, 7):
        expected = [[], []]
        for port, trace in enumerate(x):
            active = False
            high = low = 0
            for value, time in zip(trace, ends, strict=True):
                high = high + 1 if value >= 0 else 0
                low = low + 1 if value < -0.040 else 0
                if not active and high >= length:
                    expected[port].append(time)
                    active = True
                elif active and low >= length:
                    active = False
        assert confirm.sustained(x, ends, length) == expected


def test_strict_boundary_and_close_events():
    assert confirm.deadline([[50e-6], []], [[0.0], []], 50e-6)["on_time"] == 1
    result = evaluate([[60e-6], []], [[0.0, 55e-6], []], 50e-6)
    assert result["on_time"] == 1 and result["deadline_misses"] == 1
    assert result["late"] == 1
    with pytest.raises(ValueError):
        confirm.deadline([[1.0, 1.0], []], [[], []], 1.0)


def test_fresh_noise_and_strict_counts():
    report = r.audit(m.ROOT / "confirm29.json")
    assert not report["physical_test_ready"] and not report["physical_validation"]
    base = r.audit(m.ROOT / "overlap24.json")["rows"]
    assert len(report["rows"]) == 54 * 7
    assert len({tuple(x["noise_seed"]) for x in report["rows"]}) == 54 * 4
    for row in report["rows"]:
        truth = base[row["case"]]["spikes_s"]
        assert not row["clipped"]
        for score in row["scores"].values():
            assert score == evaluate(score["calls_s"], truth, report["gate_s"])
            assert score["on_time"] + score["deadline_misses"] == sum(map(len, truth))
            assert score["on_time"] + score["unmatched_at_deadline"] == sum(
                map(len, score["calls_s"])
            )
