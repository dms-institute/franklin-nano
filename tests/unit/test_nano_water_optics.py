"""Physical limits, input units and provenance of optical bench estimates."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / "nano"))
from franklin_nano.compatibility.medium import (  # noqa: E402
    check_oh_quenching,
    check_water_path,
    water_absorption_per_m,
    water_penetration_depth_m,
    water_transmission,
)


def test_tabulated_units_and_log_interpolation():
    assert water_absorption_per_m(400) == 0.00663
    assert water_absorption_per_m(1300) == pytest.approx(10**2.031)
    assert water_absorption_per_m(487.5) == pytest.approx(math.sqrt(0.0136 * 0.015))
    assert water_absorption_per_m(970) > water_absorption_per_m(1050)


def test_optical_depth_and_consistent_path_units():
    depth_m = water_penetration_depth_m(1100)
    assert water_transmission(wavelength_nm=1100, path_length_m=depth_m) == pytest.approx(1 / math.e)
    finding = check_water_path(wavelength_nm=1100, path_length_mm=1000 * depth_m)
    assert not finding.passed
    assert finding.measured == pytest.approx(1 - 1 / math.e)
    assert check_water_path(wavelength_nm=450, path_length_mm=0, max_loss=0).passed
    assert not check_water_path(wavelength_nm=450, path_length_mm=1e-14, max_loss=0).passed


def test_composing_independent_paths():
    one = water_transmission(wavelength_nm=535, path_length_m=0.1)
    two = water_transmission(wavelength_nm=535, path_length_m=0.2)
    assert one * one == pytest.approx(two)
    assert 0 < one < 1


@pytest.mark.parametrize("wavelength", [399, 1301, math.nan, math.inf])
def test_no_extrapolation(wavelength):
    with pytest.raises(ValueError):
        water_penetration_depth_m(wavelength)


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf])
def test_invalid_path_or_loss(bad):
    with pytest.raises(ValueError):
        check_water_path(wavelength_nm=450, path_length_mm=bad)
    with pytest.raises(ValueError):
        check_water_path(wavelength_nm=450, path_length_mm=1, max_loss=bad)


def test_quenching_screen_reports_exposure_separately_from_optical_loss():
    assert not check_oh_quenching(wavelength_nm=1100).passed
    isolated = check_oh_quenching(wavelength_nm=1100, encapsulated=True)
    assert isolated.passed and "unmeasured" in isolated.detail
    with pytest.raises(ValueError):
        check_oh_quenching(wavelength_nm=1100, encapsulated="false")
