"""Synthetic controls for the Bio/Nano optical timing benchmark."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
for module in ("bio", "nano"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / module))
from scripts.bci_reservoir import states, traces, accuracy


def test_memory_reset_and_causality():
    x = np.zeros((2, 8, 2))
    x[0, 2, 0] = 1
    y = states(x)
    assert not y[1].any() and not y[0, :2].any()
    assert y[0, 3].any()
    np.testing.assert_allclose(y[:1], states(x[:1]))
    assert not np.allclose(y, states(x, feedback=0))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        states(np.full((2, 3, 1), np.nan))
    with pytest.raises(ValueError):
        traces(100, 100, .51, 1)


def test_optical_order_and_loss_of_channel_identity():
    for mix in (0, .5):
        x, y = traces(300, 1000, mix, 71, 800)
        score = accuracy(x, y, 400)
        if mix == 0:
            assert score > .95
        else:
            assert .4 < score < .6
