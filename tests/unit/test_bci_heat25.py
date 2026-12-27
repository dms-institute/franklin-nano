"""Thermal replay and regression tests for measurement and dispatch screening."""

import numpy as np
import pytest
from franklin_nano.compatibility import transient_heat as heat
from scipy.special import erfc

from scripts.bci_duplex import overlap24 as prev
from scripts.bci_duplex import read_calibration24 as cal


def test_single_source_step_and_cooling():
    h, steady = heat.kernels(
        [[0, 0, 0]], [[2.0]], [0], radius_m=1.0, dt_s=0.25, bins=256, k=2.0, cv=2.0
    )
    assert steady[0, 0] == pytest.approx(1 / (4 * np.pi))
    w = np.zeros((1, 256))
    w[0, :20] = 1
    got = heat.replay(h, w)[0]
    step = erfc(1 / np.sqrt(np.arange(1, 257))) / (4 * np.pi)
    step[20:] -= step[:-20].copy()
    np.testing.assert_allclose(got, step, atol=1e-14)
    assert got[-1] < got[20]
    with pytest.raises(ValueError, match="Overlapping"):
        heat.kernels([[0, 0, 0], [0, 0, 1]], [[1.0, 1.0]], [0], radius_m=1.0, dt_s=1.0, bins=4)


def test_latch_and_off_clock_spikes():
    period = prev.r.PERIOD
    ports = [0, 1]
    starts = [period, 2 * period]
    assert prev.dispatch_score(
        ports, [0, -1], starts, [[0.0, period], [2 * period, 4 * period]]
    ) == (1, 3)
    with pytest.raises(ValueError):
        prev.dispatch_score(ports, [1, 0], starts, [[], []])


def test_opposite_blocks_and_wrong_clock_do_not_pass():
    spec = prev.r.audit(prev.m.ROOT / "preflight23.json")
    raw = cal.demo(324, 1e-20, 0, spec, 5e-5)
    _, basis = cal.rc_trace.trace(raw["read_power_w"], 1e-5, 5e-5)
    raw["charge_c"][:, 0] += np.tile([-0.002, 0.002], 32)[:, None] * basis
    result = cal.assess(raw, 5e-5, 0.001, headroom_c=4e-16)
    assert result["mean_interval_inside_limit"]
    assert result["blocks_outside_limit"] == 64
    assert not result["eligible_for_review"] and not result["interval_inside_limit"]
    raw = cal.demo(325, 1e-20, 0, spec, 5e-5)
    assert cal.assess(raw, 5e-5, 0.001, headroom_c=4e-16)["eligible_for_review"]
    raw["period_s"] = np.asarray(0.0005)
    assert not cal.assess(raw, 5e-5, 0.001, headroom_c=4e-16)["eligible_for_review"]


def test_replay_energy_and_heat_evidence():
    d = prev.r.audit(prev.m.ROOT / "heat25.json")
    source = prev.r.audit(prev.m.ROOT / "overlap24.json")
    assert d["units"] == 512 and len(d["rows"]) == len(source["rows"]) == 54
    assert not d["physical_test_ready"] and d["routing_power_w"] is None
    assert 0 < d["peak_sampled_rise_k"] <= d["steady_all_centers_envelope_k"]
    for a, b in zip(d["rows"], source["rows"], strict=True):
        assert a["commands"] == sum(site >= 0 for site in b["sent"])
        assert 0 < a["intercepted_j"] < a["incident_j"]
        assert a["read_intercepted_j"] == pytest.approx(d["rows"][0]["read_intercepted_j"])
        assert a["command_intercepted_j"] == pytest.approx(
            a["commands"] * d["rows"][0]["command_intercepted_j"] / 5, abs=1e-19
        )
        assert 0 < a["minimum_reporter_survival"] < 1
        assert b["drift_clipped"] == 0
