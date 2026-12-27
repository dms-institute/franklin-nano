"""Phase, causality, and end-to-end checks on the simulated two-site detector."""

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import exposure_matrix as em

from scripts.bci_duplex.phase28 import m, match, r, rx


def test_exposure_includes_neighbor_and_previous_frame():
    x = np.arange(22).reshape(2, 11)
    for phase in (0, 0.25, 0.5, 0.75):
        ends = np.arange(11) + phase
        np.testing.assert_allclose(rx.exposures(x, phase), x @ em.overlap(ends - 1, ends, 11, 1).T)
    with pytest.raises(ValueError):
        rx.exposures(x, 1)


def test_no_future_input_and_clip_veto():
    d = np.ones((2, 11))
    clip = np.zeros_like(d, dtype=bool)
    y = d.copy()

    def read(late):
        return rx.decode(y, clip, d, np.eye(2), 0, 1, 5, late)

    y[:, -1] += 1
    np.testing.assert_allclose(read(False), -0.065)
    np.testing.assert_allclose(read(True)[:, -1], 0.135)
    clip[1, -1] = True
    with pytest.raises(ValueError, match="Clipped"):
        read(True)
    np.testing.assert_allclose(read(False), -0.065)


def test_rolling_crossings_and_time_matching():
    y = np.array([[1.0, 1.0, -1.0, -1.0, 1.0, 1.0], [-1.0] * 6])
    times = np.arange(1, 7) * 50e-6
    assert rx.crossings(y, times, 1) == r.crossings(y, 2)
    assert rx.crossings(y, times, 4) == [[times[4]], []]
    assert match([[0.0, 0.001, 0.002], []], [[0.001], [0.002]]) == ([0.0], 2, 1)
    with pytest.raises(ValueError):
        rx.crossings(y, times[::-1], 1)


def test_full_phase_replay():
    report = r.audit(m.ROOT / "phase28.json")
    base = r.audit(m.ROOT / "overlap24.json")["rows"]
    assert not report["physical_test_ready"] and not report["physical_validation"]
    assert len(report["rows"]) == 54 * 7 and len(report["sliding"]) == 54 * 8
    for row in report["rows"] + report["sliding"]:
        ref = base[row["case"]]
        delays, false, missed = match(row["calls_s"], ref["spikes_s"])
        assert (delays, false, missed) == (row["delays_s"], row["false_calls"], row["missed"])
        assert row["within_gate"] == sum(d <= report["gate_s"] for d in delays)
        if "lag" not in row and row["phase"] == 0:
            assert row["calls_s"] == ref["drift_calls_s"]
            assert row["rmse_v"] == pytest.approx(ref["drift_rmse_v"])
