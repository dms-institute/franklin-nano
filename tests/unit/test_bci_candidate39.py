"""Numerical reference and circular replay integrity checks."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.bci_duplex import candidate39 as sim

tr = sim.tr


def test_fixed_conductance_against_adaptive_integrator():
    # Independent adaptive integration in mV and ms for constant drive.
    a, b = tr.neuron._rates(-65.0)

    def rhs(_, x):
        v, m, h, n = x
        a, b = tr.neuron._rates(v)
        current = 0.1 * 1.5 * (0 - v)
        ionic = 120 * m**3 * h * (v - 50) + 36 * n**4 * (v + 77) + 0.3 * (v + 54.387)
        return np.r_[current - ionic, a * (1 - x[1:]) - b * x[1:]]

    ref = solve_ivp(
        rhs,
        (0, 6),
        np.r_[-65.0, a / (a + b)],
        t_eval=np.linspace(0, 6, 1201),
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    v = tr.solver.integrate(np.full((1, 2401), 1.5), 5e-6, 0.0)
    np.testing.assert_allclose(v[0], ref.y[0] * 0.001, rtol=0.0, atol=1e-7)
    with pytest.raises(ValueError):
        tr.solver.integrate(np.zeros((2, 4)), 5e-6, 0.0)


def test_no_future_drive():
    g = np.zeros((2, 401))
    g[0, 300:] = 1.0
    v = tr.solver.integrate(g, 5e-6, 0.0)
    np.testing.assert_array_equal(v[0, :150], v[1, :150])
    assert v[0, -1] > v[1, -1]


def test_disk_catalog():
    geometry = sim.c.r.audit(tr.MODEL)
    _, t, _ = sim.r.sim.tr.design()
    beam = np.array(geometry["disk_beam"])
    cases = list(tr.cases(t, beam))
    assert len(cases) == 41
    for gain, site, mode, cmd in cases:
        if mode == "quiet":
            assert not cmd.any()
        else:
            np.testing.assert_allclose(
                cmd[:, 201], np.roll(beam, site) * gain * sim.c.COMMAND_IRRADIANCE_W_M2
            )


def test_joint_trace_and_replay():
    data = sim.c.r.audit(tr.SOURCE)
    result = sim.c.r.audit(sim.r.m.ROOT / "candidate39.json")
    assert not result["physical_validation"] and not result["physical_test_ready"]
    assert len(data["rows"]) == 41 and len(result["records"]) == 328
    assert data["max_crossing_delta_s"] < 1e-7 and data["max_mean_delta_v"] < 1e-5
    assert sum(row["overlap"] for row in data["rows"]) == 20
    assert result["actuation_passed"] == 41
    assert sum(x["n"] for x in result["summary"].values()) == 328
    for row in result["records"]:
        ref = data["rows"][row["index"]]
        flat = row["group"] == "flat"
        expected = dict(ref, flat=flat, truth_s=[[], []] if flat else ref["truth_s"])
        assert sim.mon.t.check(expected, row["calls_s"])["clean"] == row["clean"]
    assert result["memory"]["max_abs_photon_residual"] < 1e-5
    assert not result["all_clean"]
