"""Regression checks for synchronized inert receiver recordings."""

import numpy as np
import pytest

from scripts.bci_duplex import rehearse18 as sim
from scripts.bci_duplex.joint18 import c, iso, m
from scripts.bci_duplex.rehearse18 import j


@pytest.fixture(scope="module")
def example():
    tile, budget = j.design()
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    raw = sim.capture(tile, budget, waves, sim.SEEDS[0])
    return raw, tile, iso.plan()[0]["edge_target_c"]


def test_round_trip_and_binding(example, tmp_path):
    raw, _, _ = example
    stats = sim.export(tmp_path, raw, sim.SEEDS[0])
    assert stats["screen"] and not stats["physical_validation"]
    assert stats["correct"] > 980 and stats["wrong"] == 0 and stats["attempts"] == 1024
    capture, ref = tmp_path / "capture.npz", tmp_path / "reference.npz"
    with pytest.raises(ValueError):
        j.analyse(capture, ref)
    with np.load(capture, allow_pickle=False) as data:
        saved = dict(data)
    for key in ("reference_sha256", "plan_sha256", "fixture_id", "source", "acquisition_id"):
        np.savez(capture, **{**saved, key: np.asarray("mistake")})
        with pytest.raises(ValueError):
            j.analyse(capture, ref, synthetic=True)


def test_refusal_and_post_trip_evidence(example):
    raw, tile, q = example
    changed = {k: v.copy() for k, v in raw.items()}
    sent = np.flatnonzero(raw["dispatch"] != -1)
    i = sent[0]
    changed["pre_e"][i] = 0.0
    result = j.assess(changed, tile, q)
    assert not result["screen"] and result["first_alarm_row"] == i
    assert result["after_alarm"] == len(sent) - 1 and result["forbidden"] == len(sent)
    changed["dispatch"][sent] = -1
    result = j.assess(changed, tile, q)
    assert result["uncommanded"] == len(sent)
    assert result["after_alarm"] == len(sent) - 1
    changed["current_a"][0] = raw["current_a"][i]
    assert j.assess(changed, tile, q)["first_alarm_row"] == 0


def test_gate_and_timing_integrity(example):
    raw, tile, q = example
    for key in ("row_id", "slot_s", "code", "dropped", "clipped", "dispatch", "late_e"):
        data = raw[key].copy()
        data.flat[0] = 99 if key != "late_e" else np.nan
        with pytest.raises(ValueError):
            j.assess({**raw, key: data}, tile, q)
    changed = raw["slot_s"].copy()
    changed[c.CAL, -1] += c.DT
    with pytest.raises(ValueError):
        j.assess({**raw, "slot_s": changed}, tile, q)
    for key in ("gate", "current_a", "local_e", "post_e", "pilot_e"):
        data = np.roll(raw[key], 1, axis=0)
        assert not j.assess({**raw, key: data}, tile, q)["screen"]


def test_training_is_causal(example):
    raw, tile, _ = example
    direct, late, gate = raw["direct_e"], raw["late_e"], raw["gate"]
    d, eligible, _, _ = j.decode(direct, late, gate, tile)
    assert not eligible[: c.CAL].any()
    for x in (direct, late, gate):
        copy = x.copy()
        copy[-1] = 0
        args = [copy if y is x else y for y in (direct, late, gate)]
        decisions, mask, _, _ = j.decode(*args, tile)
        np.testing.assert_array_equal(d[:-1], decisions[:-1])
        np.testing.assert_array_equal(eligible[:-1], mask[:-1])


def test_smaller_spot_has_lower_intercepted_power():
    original, wide = j.design(spacing=5e-6)
    coupled, narrow = sim.compact(0.9e-6, True)
    separate, independent = sim.compact(0.9e-6, False)
    assert independent == narrow
    np.testing.assert_allclose(
        sim.edge_target(wide), iso.plan()[0]["edge_target_c"], rtol=1e-10, atol=0
    )
    ratio = sim.edge_target(narrow)[1] / sim.edge_target(wide)[1]
    assert 0.32 < ratio < 0.33
    assert coupled["leakage_e"] / original["leakage_e"] == pytest.approx(ratio)
    assert separate["leakage_e"] == original["leakage_e"]
    assert narrow["command_neighbor_ratio"] < 0.001 < wide["command_neighbor_ratio"]
    assert narrow["direct_per_bin"] + narrow["memory_input_per_bin"] == pytest.approx(
        narrow["emitted_per_bin"]
    )
