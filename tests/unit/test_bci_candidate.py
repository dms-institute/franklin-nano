"""Synthetic optical bank invariants and joint scoring controls."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("PIL")
for module in ("nano", "bio"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / module))

from scripts.bci_candidate import emission, locate, reversal, score, timing  # noqa: E402


def test_rest_causality_and_relaxation():
    x = np.ones((2, 120))
    x[0, 8] = 3
    y = emission(x, exchange=.25)
    np.testing.assert_allclose(y[1], 1)
    np.testing.assert_allclose(y[:, :8], 1)
    assert y[0, 9] > 1
    assert abs(y[0, -1] - 1) < 1e-9
    assert not np.allclose(y, emission(x, exchange=0))
    with pytest.raises(ValueError):
        emission(x, exchange=1.1)


def test_pair_requires_order_both_times_and_gap():
    a = np.array([[100, 105]] * 4)
    b = np.array([[100, 105], [105, 100], [98, 107], [-1, 105]])
    s = score(a, b)
    assert s["paired_successes"] == 1 and s["dropped"] == 1


def test_blind_peak_and_blank():
    t = np.zeros((2, 10000))
    t[0, 6400:6403] = [10, 20, 10]
    assert locate(t, np.array([1, 2, 1]), 1).tolist() == [6480, -1]


def test_ideal_receiver_control():
    data = timing("coupled", True, n=20, budget=1e7)
    assert data["blank"]["false_calls"] == 0
    assert data["pair"]["paired_successes"] >= 18


def test_direct_has_no_delayed_information():
    a = np.array([reversal("direct", i) for i in range(5)])
    assert abs(a.mean() - .5) < .05


def test_joint_distinguishes_neighbor_and_actuated_target():
    from scripts.bci_joint import joint
    actual = joint("coupled", "four_units", 1, n=4)
    control = joint("coupled", "sustained", 20, n=4)
    assert actual["events"] == 4 and not actual["target_crossings_ms"]
    assert 0 < actual["peak_change_mv"] < 10
    assert control["events"] == 8 and len(control["target_crossings_ms"]) == 1
