"""Unit tests for optical thermal, photobleaching, and tissue-diffusion checks."""

from __future__ import annotations

import math

import pytest
from franklin_nano.compatibility import medium, thermal


def test_steady_state_and_pulsed_temp_rise_scaling():
    dt1 = thermal.steady_state_temp_rise_k(power_w=1e-6, radius_m=2e-6)
    dt2 = thermal.steady_state_temp_rise_k(power_w=2e-6, radius_m=2e-6)
    dt_half = thermal.steady_state_temp_rise_k(power_w=1e-6, radius_m=4e-6)
    assert dt1 > 0
    assert dt2 == pytest.approx(2 * dt1)
    assert dt_half == pytest.approx(0.5 * dt1)

    p1 = thermal.pulsed_temp_rise_k(energy_j=1e-11, radius_m=2e-6)
    p2 = thermal.pulsed_temp_rise_k(energy_j=1e-11, radius_m=4e-6)
    assert p1 > 0
    assert p2 == pytest.approx(p1 / 8.0)

    finding_ok = thermal.check_thermal_budget(power_w=1e-6, radius_m=2e-6, pulse_energy_j=1e-11)
    assert finding_ok.passed is True

    finding_hot = thermal.check_thermal_budget(power_w=1.0, radius_m=2e-6, pulse_energy_j=1e-11)
    assert finding_hot.passed is False

    with pytest.raises(ValueError):
        thermal.steady_state_temp_rise_k(power_w=-1.0, radius_m=1e-6)
    with pytest.raises(ValueError):
        thermal.pulsed_temp_rise_k(energy_j=1e-12, radius_m=0.0)


def test_bleaching_survival_time_and_lifetime_check():
    t75 = thermal.bleaching_survival_time_s(
        bleach_yield=1e-6, absorption_rate_s=1e3, min_survival=0.75
    )
    assert t75 == pytest.approx(-math.log(0.75) / 1e-3)
    assert thermal.bleaching_survival_time_s(bleach_yield=0.0, absorption_rate_s=1e3) == math.inf

    ok = thermal.check_operating_lifetime(
        bleach_yield=1e-6, absorption_rate_s=1e3, required_duration_s=100.0
    )
    assert ok.passed is True
    bad = thermal.check_operating_lifetime(
        bleach_yield=1e-6, absorption_rate_s=1e3, required_duration_s=1000.0
    )
    assert bad.passed is False

    with pytest.raises(ValueError):
        thermal.bleaching_survival_time_s(bleach_yield=1e-6, absorption_rate_s=1e3, min_survival=1)


def test_tissue_diffusion_attenuation_and_depth_limit():
    mu_eff = medium.tissue_effective_attenuation_per_m(mu_a_per_m=300.0, mu_s_prime_per_m=1500.0)
    assert mu_eff == pytest.approx(math.sqrt(3.0 * 300.0 * 1800.0))

    depth_mm = medium.max_depth_for_transmission_mm(
        mu_a_per_m=300.0, mu_s_prime_per_m=1500.0, min_transmission=0.85
    )
    assert depth_mm > 0
    f_at = medium.check_tissue_depth(
        mu_a_per_m=300.0, mu_s_prime_per_m=1500.0, path_length_mm=depth_mm, max_loss=0.15
    )
    assert f_at.measured == pytest.approx(0.15, abs=1e-9)
    assert f_at.passed is True

    f_deep = medium.check_tissue_depth(
        mu_a_per_m=300.0, mu_s_prime_per_m=1500.0, path_length_mm=depth_mm * 2, max_loss=0.15
    )
    assert f_deep.passed is False

    with pytest.raises(ValueError):
        medium.tissue_effective_attenuation_per_m(mu_a_per_m=-1.0, mu_s_prime_per_m=100.0)
    with pytest.raises(ValueError):
        medium.max_depth_for_transmission_mm(
            mu_a_per_m=10.0, mu_s_prime_per_m=100.0, min_transmission=1.0
        )


def test_pulse_duration_and_invalid_limits():
    args = dict(power_w=0.0, radius_m=2e-6, pulse_energy_j=3e-11)
    assert not thermal.check_thermal_budget(**args).passed
    assert thermal.check_thermal_budget(**args, pulse_duration_s=0.004).passed
    for limit in (float("inf"), float("nan"), 0):
        with pytest.raises(ValueError):
            thermal.check_thermal_budget(**args, max_pulse_k=limit)
    with pytest.raises(ValueError):
        thermal.bleaching_survival_time_s(bleach_yield=1.1, absorption_rate_s=1)


def test_loss_limit_is_inclusive_only_to_roundoff():
    args = dict(mu_a_per_m=300.0, mu_s_prime_per_m=1500.0)
    distance = medium.max_depth_for_transmission_mm(**args, min_transmission=0.85)
    assert not medium.check_tissue_depth(
        **args, path_length_mm=distance * (1 + 1e-10), max_loss=0.15
    ).passed
    assert not medium.check_tissue_depth(**args, path_length_mm=1e-15, max_loss=0).passed
