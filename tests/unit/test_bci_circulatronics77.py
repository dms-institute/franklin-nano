"""Unit tests for Candidate 77 Circulatronics / SWED published benchmark comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from franklin_nano.simulation.optical_link import circulatronics as circ

ROOT = Path("runs/bci_duplex")


def test_circulatronics77_archive_and_honesty_flags() -> None:
    report = json.loads((ROOT / "circulatronics77.json").read_text(encoding="utf-8"))
    assert report["physical_validation"] is False
    assert report["physical_test_ready"] is False
    assert report["franklin_physical_validation"] is False
    assert report["circulatronics_replaces_franklin_spec"] is False

    swed = report["swed_profile"]
    assert swed["doi"] == "10.1038/s41587-025-02809-3"
    assert swed["nir_wavelength_m"] == 792.0e-9
    assert swed["irradiance_w_m2"] == 15.0e3
    assert swed["preclinical_in_vivo_stimulation"] is True
    assert swed["sensing_demonstrated"] is False
    assert swed["pprc_memory_demonstrated"] is False
    assert swed["non_inflammatory_targeting_demonstrated"] is False
    assert swed["human_clinical_validation"] is False

    gr = report["gap_ratios"]
    assert gr["device_diameter_swed_over_franklin_copy"] == pytest.approx(50.0)
    assert gr["device_area_swed_over_franklin_copy"] == pytest.approx(2500.0)
    assert gr["spatial_precision_swed_over_franklin_spacing"] == pytest.approx(6.0)
    assert gr["pulse_width_swed_over_franklin_pair_gap"] == pytest.approx(200.0)
    assert gr["pulse_width_swed_over_franklin_frame"] == pytest.approx(1000.0)


def test_circulatronics_derived_optical_budget() -> None:
    p = circ.CirculatronicsProfile()
    assert abs(p.duty_cycle - 0.20) < 1e-12
    assert abs(p.average_irradiance_w_m2 - 3000.0) < 1e-9
    # pi * (5 um)^2 * 15 mW/mm^2 = ~1178.1 nW incident peak power per 10 um device
    assert 1170.0e-9 < p.incident_peak_power_per_device_w < 1185.0e-9
