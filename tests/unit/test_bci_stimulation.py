"""Regression controls for simulated optical stimulation."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("PIL")
root = Path(__file__).resolve().parents[2]
for module in ("bio", "nano"):
    sys.path.insert(0, str(root / "modules" / module))

from scripts.bci_stimulation import TRIALS, case, screen  # noqa: E402


@pytest.fixture(scope="module")
def results():
    report = screen()
    assert report["physical_validation"] is False
    json.dumps(report, allow_nan=False)
    return {row["name"]: row for row in report["cases"]}


def test_matched_and_mismatched_shams(results):
    for name in ("dark", "light_only", "mismatched_sham"):
        assert not results[name]["target"]["upstrokes_ms"]
    assert results["light_only"]["target"]["corrected_calls"] == 0
    assert results["mismatched_sham"]["target"]["corrected_calls"] > .95 * TRIALS
    assert results["mismatched_sham"]["target_only_calls"] < .05 * TRIALS


def test_optical_fixture_and_transient_are_subthreshold(results):
    for name in ("bench_defaults", "capacitive", "weak"):
        target = results[name]["target"]
        assert 0 < target["peak_abs_change_mv"] < 10
        assert not target["upstrokes_ms"]


def test_feedback_detects_masked_response(results):
    target = results["isolated"]["target"]
    assert len(target["upstrokes_ms"]) == 1
    assert target["raw_calls"] < .05 * TRIALS
    assert target["corrected_calls"] > .95 * TRIALS
    assert not results["isolated"]["neighbor"]["upstrokes_ms"]
    assert results["isolated"]["target_only_calls"] > .95 * TRIALS


def test_selectivity_is_measured_independently(results):
    assert not results["low_spill"]["neighbor"]["upstrokes_ms"]
    assert results["partial_spill"]["neighbor"]["upstrokes_ms"]
    assert results["partial_spill"]["target_only_calls"] < .05 * TRIALS
    assert results["strong_spill"]["neighbor"]["upstrokes_ms"]


def test_invalid_spill():
    with pytest.raises(ValueError):
        case("invalid", "sustained", 0, 1.1, 0, seed=1)
