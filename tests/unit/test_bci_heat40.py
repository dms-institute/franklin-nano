"""Analytic limits and independent heat-kernel integration for the inert sheet."""

import numpy as np
import pytest
from scipy.integrate import quad

from scripts.bci_duplex import heat40 as h


def test_steady_limit():
    sigma = 2e-6
    k = h.thermal.WATER_CONDUCTIVITY_W_M_K
    assert h.sheet.response(0, 0, sigma) == 0
    # Radial integration of the static 1/(4 pi k r) point solution.
    expected = 1 / (4 * np.sqrt(2 * np.pi) * k * sigma)
    assert h.sheet.response(np.inf, 0, sigma) == pytest.approx(expected, rel=1e-10)


def test_transient_against_time_integral():
    k = h.thermal.WATER_CONDUCTIVITY_W_M_K
    capacity = h.thermal.WATER_VOLUMETRIC_HEAT_CAPACITY_J_M3_K
    alpha = k / capacity
    sigma = 1.3e-6
    d = 3e-6

    def impulse(t):
        variance = sigma**2 + 2 * alpha * t
        return np.exp(-(d**2) / (2 * variance)) / (
            2 * np.pi * variance * capacity * np.sqrt(4 * np.pi * alpha * t)
        )

    for elapsed in (1e-6, 1e-5, 0.001):
        integral, _ = quad(impulse, 0, elapsed, epsrel=1e-10)
        assert h.sheet.response(elapsed, d, sigma) == pytest.approx(integral, rel=2e-6)


def test_causality_and_rejection():
    p = np.zeros((1, 50))
    p[0, 20:25] = 1e-6
    rise = h.sheet.trace(p, 1e-5, [[0]], 1e-6)[0]
    np.testing.assert_allclose(rise[:20], 0, atol=1e-13)
    assert rise[24] > rise[25] > rise[-1] > 0
    with pytest.raises(ValueError):
        h.sheet.trace(-p, 1e-5, [[0]], 1e-6)
    with pytest.raises(ValueError):
        h.budget(np.ones((2, 10)), 1.0, 1.0, 3.0, [1.0, 1.0])


def test_record_and_energy_accounting():
    report = h.c.r.audit(h.r.m.ROOT / "heat40.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    assert not report["thermal_validation"] and len(report["records"]) == 41
    for x in report["ledger"].values():
        assert x["intended_j"] + x["other_j"] + x["outside_j"] == pytest.approx(
            x["incident_j"], abs=1e-20
        )
    assert report["read_at_peak_k"] + report["command_at_peak_k"] == pytest.approx(
        max(report["probe_peaks_k"])
    )
    assert report["peak_difference_k"] > 0
    assert report["records"][0]["prior_heat_k"] == pytest.approx(0.0, abs=1e-10)
    assert report["refinement_error_k"] < 1e-5
