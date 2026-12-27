"""Independent tests of the signed read pickup calibration."""

import numpy as np
import pytest

from scripts.bci_duplex import precision26 as p


def test_gate_noise_propagation():
    assert p.bin_noise(1.0, 5, 1) == pytest.approx(1 / np.sqrt(5))
    assert p.bin_noise(1.0, 5, 16) == pytest.approx(1 / np.sqrt(80))
    assert p.bin_noise(1.0, 5, 1024, 1) == pytest.approx(1 / np.sqrt(5))
    with pytest.raises(ValueError):
        p.bin_noise(1.0, 5, 0)
    d = p.design()
    rng = np.random.default_rng(11)
    x = rng.normal(0, p.bin_noise(d["gate_sd"], 5, 1), (10000, 4, 5)).sum(-1)
    differential = x[:, 0] - x[:, 1] - x[:, 2] + x[:, 3]
    assert differential.std() / d["gate_sd"] == pytest.approx(2, rel=0.03)


def test_unwanted_offset_and_shared_margin():
    d = p.design()
    raw = p.synthetic(d, 11, 0.6 * d["limit"], 1e-21, 0.6 * d["margin"] / d["bins"])
    result = p.screen(raw, d)
    assert result["interval_inside_limit"] and result["residual_within_headroom"]
    assert result["peak_combined_charge_c"] / d["margin"] == pytest.approx(1.2, abs=0.002)
    assert not result["shared_margin_ok"] and not result["eligible_for_review"]
    high = p.screen(p.synthetic(d, 12, 0.0, 1e-21, 1.1 * d["margin"] / d["bins"]), d)
    assert high["mean_interval_inside_limit"] and not high["residual_within_headroom"]
    assert not high["eligible_for_review"]


def test_repeated_reversal_and_lost_frames():
    d = p.design()
    raw = p.raw_rehearsal(d, 262000, 8, "reversal")
    result = p.repeated(raw, d)
    assert result["combined"]["mean_interval_inside_limit"]
    assert not result["averaged_screen"]
    assert all(not x["mean_interval_inside_limit"] for x in result["chronological_halves"])
    raw["invalid"][4, 3, 0, 0] = True
    with pytest.raises(ValueError, match="clipped"):
        p.repeated(raw, d)
    raw["invalid"][:] = False
    raw["repeat_id"][1] = 0
    with pytest.raises(ValueError, match="unordered"):
        p.repeated(raw, d)


def test_reports_and_fixed_noise_trials():
    result = p.audit(p.m.ROOT / "precision26.json")
    assert not result["physical_validation"] and not result["physical_test_ready"]
    assert len(result["rows"]) == 30
    cases = {(r["case"], r["repeats"]): r["passed"] for r in result["rows"]}
    assert cases["half", 1] == 0 and cases["half", 16] == 16
    assert cases["persistent_noise", 16] == 0
    assert all(
        cases[name, repeats] == 0
        for name in ("offset", "alternating", "overload")
        for repeats in p.REPEATS
    )
    assert not result["raw_results"][2]["averaged_screen"]
    assert all(not a["physical_test_ready"] for a in result["raw_results"])


def test_startup_is_not_modulation_and_repeat_order_matters():
    d = p.design()
    item = p.synthetic(d, 7, 0, 1e-21)
    item["read_power_w"][2] = d["peak"]
    with pytest.raises(ValueError, match="modulation"):
        p.screen(item, d)
    raw = p.raw_rehearsal(d, 42, 4, "nominal")
    power = raw["read_power_w"].copy()
    raw["read_power_w"] = power
    power[2, 0, :2] = power[2, 0, :2][::-1]
    with pytest.raises(ValueError, match="pattern"):
        p.repeated(raw, d)


@pytest.mark.parametrize("fault", ["gain", "offset"])
def test_canceling_overloads_cannot_clear_calibration(fault):
    d = p.design()
    raw = p.raw_rehearsal(d, 17, 8, "balanced_reversal" if fault == "gain" else "nominal")
    _, basis = p.cal.rc_trace.trace(raw["read_power_w"][0], d["dt"], d["tau"])
    # Reduce random noise so the group screens isolate cancellation.
    q = raw["charge_c"]
    q *= 1e-4
    signs = np.array([1, -1, -1, 1] * 2)[:, None, None]
    if fault == "gain":
        q[:, :, 0] += signs * 2 * d["limit"] * basis * (1 - 1e-4)
    else:
        q[:, :, 0] += signs * 2 * d["margin"] / d["bins"]
    result = p.repeated(raw, d)
    assert result["group_averages_passed"]
    assert result["blocked_repeat_ids"] == list(range(8))
    assert not result["averaged_screen"]


def test_nominal_and_balanced_raw_replay():
    nominal, _, _, alternating = p.audit(p.m.ROOT / "precision26.json")["raw_results"]
    assert nominal["averaged_screen"] and not nominal["all_repeats_passed"]
    assert alternating["group_averages_passed"] and not alternating["averaged_screen"]
    assert len(alternating["blocked_repeat_ids"]) == 64
