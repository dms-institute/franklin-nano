"""Independent checks for the all-lifetime delayed optical bound."""

from dataclasses import replace
from decimal import Decimal, localcontext

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import afterglow, delayed_readout
from franklin_nano.simulation.optical_link import storage_envelope as env

from scripts.bci_duplex import envelope20 as study


def test_survival_rounds_outward():
    with localcontext() as ctx:
        ctx.prec = 65
        for x in [0, 1, env.S // 1000, env.S - 1, *[i * env.S // 2 for i in range(257)]]:
            lo, hi = env._survival(x)
            exact = (-Decimal(x) / env.S).exp() * env.S
            assert 0 <= lo <= exact <= hi <= env.S
    with pytest.raises(ValueError):
        env._survival(129 * env.S)


def test_rectangles_cover_independent_population_model():
    # Evaluate the full two-state recurrence on both pulse shapes and both
    # initial states. Round the optical domains outward for the box check.
    rng = np.random.default_rng(200001)
    width = 8
    for shaped in (False, True):
        for _ in range(60):
            h = 10 ** rng.uniform(-3, 1.3)
            pump = rng.uniform(0.001, 0.719)
            efficiency = rng.uniform(0.01, 0.9)
            base = np.full(width, pump / width)
            if shaped:
                base = pump * rng.dirichlet(np.ones(width))
            event = base * rng.uniform(1, 1.518, (3, width))
            bank = afterglow.Afterglow(env.CENTERS, 1 / h, 1.0, 1.0)
            actual = delayed_readout.delayed_ceiling(
                bank, event * env.CENTERS, base * env.CENTERS, 1 / width, 0.0, 1.25, efficiency
            )
            u = env.S // 10000
            ia, ih, ie = (int(v * 10000) for v in (pump, h, efficiency))
            # In the shaped proof the last decay can be anywhere in the
            # first slot, so the dose after that time can range down to zero.
            limit = env.box_upper(
                0 if shaped else ia * u,
                (ia + 1) * u,
                ih * u,
                (ih + 1) * u,
                (ie + 1) * u,
                5 * env.S // 4,
                shaped=shaped,
            )
            assert actual.max() <= limit / env.S + 1e-9


def test_all_certificates_close_without_discarded_boxes():
    for _, shaped, eff, gate, target in study.CASES:
        result = env.certify(efficiency_ppm=eff, gate_us=gate, target_ppm=target, shaped=shaped)
        assert result["certified"] and result["unresolved"] == 0
        assert result["upper_ppm"] <= target
        assert result["boxes"] == 2 * result["accepted_leaves"] - 1
    failed = env.certify(efficiency_ppm=74000, gate_us=1000, target_ppm=700000, max_boxes=1)
    assert not failed["certified"] and failed["upper_ppm"] is None
    assert failed["unresolved"] > 0
    for value in (-1, 1000001, 0.5):
        with pytest.raises(ValueError):
            env.certify(efficiency_ppm=value, gate_us=1000, target_ppm=700000)


def test_input_limits_are_checked_before_certification():
    b, base = study.m.design()
    t = replace(base, side=1, memory_fraction=0.6, spacing_m=11e-6)
    z = study.m.optics(b, t)
    wave = np.array([[1.0, 1.518]])
    study.verify_domain(t, z, wave, study.j.CLOCK)
    for invalid in (wave * 1.001, wave * 0.999, wave * np.nan):
        with pytest.raises(ValueError):
            study.verify_domain(t, z, invalid, study.j.CLOCK)
    for update in (dict(emitted_per_bin=19), dict(detection_fraction=1.0)):
        with pytest.raises(ValueError):
            study.verify_domain(t, {**z, **update}, wave, study.j.CLOCK)
    with pytest.raises(ValueError):
        study.verify_domain(base, z, wave, study.j.CLOCK)


def test_material_rows_are_not_calibration():
    domain, prior, comparisons = study.replay()
    assert abs(prior["mean_upper"] - 0.6505188209265995) < 1e-10
    assert domain["efficiency"] < 0.074
    for comp in comparisons:
        assert comp["calibration"] == comp["coupling_at_536_nm"] == "missing"
        assert 0 < comp["ideal_release_fraction"] < 0.002
        assert 0.5 < comp["comparison_mean_upper"] < 0.56
