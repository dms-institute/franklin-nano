"""Falsification checks for delayed-only optical memory."""

from itertools import product

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import afterglow, delayed_readout, gated

from scripts.bci_duplex import memory19 as experiment


def test_balanced_affine_readout_cannot_use_test_statistics():
    train = np.array([[1, 0], [2, 1], [0, 1], [1, 2]])
    y = np.array([0, 0, 1, 1])
    fit = delayed_readout.LinearReadout.fit(train, y)
    assert np.array_equal(fit.predict(train), y)
    assert np.array_equal(fit.predict(np.vstack((train, [1e10, -1e10])))[:-1], y)
    for labels in (y[:3], [0, 0, 0, 1], [0, 0, 1, 2]):
        with pytest.raises(ValueError):
            delayed_readout.LinearReadout.fit(train, labels)
    with pytest.raises(ValueError):
        fit.predict(np.ones((10, 3)))
    with pytest.raises(ValueError):
        fit.predict(train * np.nan)


def test_ceiling_dominates_exact_two_center_decision_for_every_initial_state():
    bank = afterglow.Afterglow(1, 0.004, 0.45, 0.7)
    event = np.array([0.9, 0.75])
    rest = np.array([0.05, 0.08])
    dt, gap, gate, collection = 0.0005, 0.0001, 0.001, 0.6
    args = (bank, event[None, :], rest, dt, gap, gate, collection)
    limit = delayed_readout.delayed_ceiling(*args)[0, 0]
    assert 0.5 < limit < 1
    # Enumerate the exact joint observation laws without the affinity formula.
    for initial in product([0.0, 1.0], repeat=2):
        laws = []
        for a, b in ((event, rest), (rest, event)):
            p = gated.advance(bank, initial, np.stack([a, b]), dt) * np.exp(-gap / bank.lifetime_s)
            p = gated.advance(bank, p, np.stack([event, rest]), dt)
            x, y = bank.delayed(p, gap, gate, collection)
            laws.append(np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y]))
        assert np.maximum(*laws).sum() / 2 <= limit + 1e-12
    assert delayed_readout.delayed_ceiling(*args, reset=True)[0, 0] == 0.5
    assert delayed_readout.delayed_ceiling(*args[:-1], 0)[0, 0] == 0.5
    assert delayed_readout.delayed_ceiling(bank, rest[None, :], rest, *args[3:])[0, 0] == 0.5
    with pytest.raises(ValueError):
        delayed_readout.delayed_ceiling(*args[:-1], 1.2)


def test_fixed_gate_decision_ignores_held_out_labels():
    code = experiment.schedule(190000)
    x = np.column_stack(
        [100 + 20 * ((code & 1) + (code >> 1)), 140 - 20 * ((code & 1) + (code >> 1))]
    )
    a = experiment.late_gate(x, code[experiment.TRAIN], 190003)
    changed = code.copy()
    changed[experiment.j.HOLD] ^= 1
    b = experiment.late_gate(x, changed[experiment.TRAIN], 190003)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])
    assert np.array_equal(a[0], np.isin(code, [1, 2]))
    assert experiment.late_gate(np.ones_like(x), code[experiment.TRAIN], 190003) is None


def test_repeat_on_archived_joint_capture():
    result = experiment.original()
    assert result["original"]["source"] == "simulation"
    assert result["original"]["physical_validation"] is False
    assert result["linear_both"] < 650
    assert result["gate_correct"] > 950
    assert result["accepted_correct"] + result["accepted_wrong"] <= result["attempts"]


def test_prompt_validity_discards_both_addresses():
    from scripts.bci_duplex import scale19

    rng = np.random.default_rng(19)
    shape = (experiment.j.N, 2, 2)
    x = rng.normal(0, 1, shape) + [100, 20]
    x[-1, 1, :] = 10
    original = scale19.contrast_only(x)
    swapped = x.copy()
    swapped[::2, 0] = x[::2, 0, ::-1]
    swapped[1::3, 1] = x[1::3, 1, ::-1]
    np.testing.assert_array_equal(scale19.contrast_only(swapped), original)
    assert original[:-1].all() and not original[-1]
    with pytest.raises(ValueError):
        scale19.contrast_only(np.ones(shape))


def test_scaling_includes_return_power_and_charge():
    from scripts.bci_duplex import scale19

    b, base = experiment.m.design()
    t, z, q = scale19.geometry(b, base, 16, True)
    ref, z0, q0 = scale19.geometry(b, base, 20, True)
    assert z["units"] == 256 and z["size_m"] == pytest.approx(3.5e-6)
    assert z["read_power_intercepted_w"] / z0["read_power_intercepted_w"] == pytest.approx(0.64)
    assert t["leakage_e"] / ref["leakage_e"] == pytest.approx(q[1] / q0[1])
    assert 0 < q[1] < q0[1]
    assert t["memory_fraction"] == ref["memory_fraction"] == 0.6


def test_conditional_monitor_risk():
    from scripts.bci_duplex import scale19

    b, base = experiment.m.design()
    t, z, q = scale19.geometry(b, base, 16, True)
    one = scale19.nominal_trip(t, z, q, 1)
    many = scale19.nominal_trip(t, z, q, 1000)
    assert 0 < one["any_failure"] < many["any_failure"] < 1
    assert many["any_failure"] == pytest.approx(1 - (1 - one["any_failure"]) ** 1000)
    assert scale19.nominal_trip(t, {**z, "command_neighbor_ratio": 0.25}, q)["any_failure"] > 0.99
    assert scale19.nominal_trip(t, z, q * 0.001)["any_failure"] == 1
    with pytest.raises(ValueError):
        scale19.nominal_trip(t, z, q, 0)
