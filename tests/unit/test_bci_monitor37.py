"""Inert monitor timing, evidence and failure cases."""

import numpy as np
import pytest

from scripts.bci_duplex import monitor37 as m


def test_prompt_only_and_prefix():
    actual, seen = m.scenarios(800)["transient"]
    bg = np.full((2, 2, 256), 50.0)
    bg[1] += 80
    pickup = np.full_like(actual, 0.4)
    signal = np.full_like(actual, 900.0)
    signal[:, 377:390] = 1200.0
    raw = signal * actual + 82.0
    corrected = m.correct(raw, pickup, bg, seen * m.LEVEL)
    np.testing.assert_allclose(corrected, signal + 82.0)
    early = m.correct(raw[:, :380], pickup[:, :380], bg, seen[:, :380] * m.LEVEL)
    np.testing.assert_allclose(early, corrected[:, :380])
    np.testing.assert_allclose(m.correct(raw, pickup, bg, np.full_like(raw, m.LEVEL)), raw)


def test_monitor_preflight():
    times = np.arange(20)[None, :] * 1e-5
    src = np.full((1, 2, 20), m.LEVEL)
    raw = dict(
        source_e=src,
        source_end_s=np.repeat(times[:, None, :], 2, axis=1),
        end_s=times,
        source_fault=np.zeros_like(src, bool),
        counts_e=src.copy(),
    )
    assert m.verify_monitor(raw) is src
    for key, value in (
        ("source_fault", True),
        ("source_end_s", 0.1),
        ("source_e", np.nan),
        ("source_e", 0.0),
        ("source_e", m.WELL),
    ):
        changed = raw[key].copy()
        changed[0, 1, 10] = value
        with pytest.raises(ValueError):
            m.verify_monitor({**raw, key: changed})


def test_lag_does_not_change_camera_input():
    cases = m.scenarios(1600)
    actual, seen = cases["transient"]
    shared, delayed = cases["lag40us"]
    assert shared is actual
    np.testing.assert_array_equal(seen[:, :-4], delayed[:, 4:])
    assert not np.array_equal(*cases["unseen"])


def test_provenance_and_sensitivity():
    result = m.r.c.r.audit(m.r.m.ROOT / "monitor37.json")
    assert not result["physical_validation"] and not result["physical_test_ready"]
    baseline = m.r.c.r.audit(m.BASE)
    assert result["held_rows"] == baseline["held_rows"]
    summary = result["summary"]
    for groups in summary.values():
        assert sum(x["n"] for x in groups.values()) == 1024

    def clean(key):
        return sum(x["clean"] for k, x in summary[key].items() if k != "flat")

    assert clean("step") > clean("step_no_monitor")
    assert clean("step") > clean("unseen")
