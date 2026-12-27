"""Analytical RC and independent integration checks for Candidate 24."""

import numpy as np
import pytest
from franklin_bio import membrane_bins
from franklin_nano.simulation.optical_link import rc_trace

from scripts.bci_duplex import overlap24 as o
from scripts.bci_duplex import read_calibration24 as cal


def test_rc_steps_superpose_and_balance():
    dt, tau = 1e-5, 5e-5
    x = np.zeros((2, 240))
    x[0, 1:11] = 2e-9
    x[1, 1:11] = -1e-9
    s, q = rc_trace.trace(x, dt, tau)
    assert s[0, 1] == pytest.approx(2e-9, abs=1e-20)
    assert q[0, 1:11].sum() == pytest.approx(2e-9 * tau * (-np.expm1(-10 * dt / tau)), abs=1e-25)
    np.testing.assert_allclose(q[0], -2 * q[1], atol=1e-26)
    assert np.max(abs(q.sum(1))) < 1e-26
    with pytest.raises(ValueError):
        rc_trace.trace([np.nan], dt, tau)


def test_membrane_matches_adaptive_solver():
    dt, tau = 1e-5, 5e-5
    x = np.zeros((1, 800))
    x[:, 100:500] = -2.0
    s, _ = rc_trace.trace(x, dt, tau)
    volts, _ = membrane_bins.response(s, dt, tau)

    def drive(ms):
        return np.array(
            [
                -200
                * (
                    (np.exp(-(ms - 1) / 0.05) if ms >= 1 else 0)
                    - (np.exp(-(ms - 5) / 0.05) if ms >= 5 else 0)
                )
            ]
        )

    _, ref = o.neuron.membrane_batch(
        drive, 1, duration_ms=8, sample_us=10, edge_ms=(1, 5), max_step_ms=0.01
    )
    np.testing.assert_allclose(volts, ref / 1000, atol=1e-5, rtol=0)
    with pytest.raises(ValueError):
        membrane_bins.response(s, dt, tau, substeps=0)


def test_calibration_known_pickup_and_blanks():
    spec = o.r.audit(o.m.ROOT / "preflight23.json")
    raw = cal.demo(11, 1e-16, -0.002, spec, 5e-5)
    q = raw["charge_c"]
    q[:, 0] += raw["read_power_w"] * 1e-6
    q[:, 2] += raw["read_power_w"] * 1e-6
    result = cal.assess(raw, 5e-5, 0.001)
    assert result["mean_a_w"] == pytest.approx(-0.002, abs=0.0001)
    assert not result["interval_inside_limit"]
    raw["invalid"][10, 2, 5] = True
    with pytest.raises(ValueError, match="clipped"):
        cal.assess(raw, 5e-5, 0.001)
    raw["invalid"][:] = False
    raw["read_power_w"][:] = 0
    with pytest.raises(ValueError, match="modulation"):
        cal.assess(raw, 5e-5, 0.001)


def test_joint_replay_controls_and_latched_failure():
    replay = o.r.audit(o.m.ROOT / "overlap24.json")
    assert len(replay["rows"]) == 54
    assert not replay["physical_test_ready"] and not replay["physical_validation"]
    for row in replay["rows"]:
        assert row["convergence_v"] < 1e-5
        if row["control"]:
            assert row["unrequested_spikes"] == 0 and set(row["sent"]) == {-1}
        if abs(row["read_responsivity_a_w"]) > 0.02:
            assert row["fault_slots"][0] == 0
            assert set(row["sent"][1:]) == {-1}
        elif not row["control"]:
            assert not row["fault_slots"] and row["correct"] == 5
    assert not o.r.audit(o.m.ROOT / "read_calibration24.json")["physical_test_ready"]
