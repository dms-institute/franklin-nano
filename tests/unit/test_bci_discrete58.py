import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import copy_capture

from scripts.bci_duplex import discrete58 as x


def test_single_copy_matches_planar_integral():
    b, t, _ = x.s.r.sim.tr.design()
    radius = 100e-9
    drift = 120e-9
    expected = x.s.g.pp.patch_optics(
        b.scope, t, radius, order=6, step_m=25e-9, drift_m=drift, gaussian_read=True
    )[1]
    actual = copy_capture.capture(b.scope, t, np.zeros((1, 2)), radius, drift)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    with pytest.raises(ValueError):
        copy_capture.capture(b.scope, t, np.zeros((1, 2)), radius, drift, step=0)


def test_replay_consistency():
    root = x.r.root
    report = x.s.c.r.audit(root / "discrete58.json")
    assert not report["physical_test_ready"] and not report["physical_validation"]
    assert report["max_capture_error"] < 5e-4
    totals = Counter()
    for row in report["rows"]:
        score = x.r.score(row["truth_s"], row["calls_s"])
        assert score == row["score"]
        totals.update(score)
    assert totals == report["totals"]
    assert totals["events"] == 768 and totals["hits"] == 731
    assert totals["early"] + totals["late"] == 37
    assert totals["extra"] == 0
    assert report["voltage_rmse_v"] == pytest.approx(
        np.sqrt(np.mean([row["voltage_rmse_v"] ** 2 for row in report["rows"]]))
    )
    with Path(root / "discrete58.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert len(samples) * 32 == report["voltage_samples"]
    assert {float(row["site_x_m"]) for row in samples} == {0.0, 5e-6}
    for row in report["rows"]:
        if row["phase"] == row["rep"] == 0:
            errors = [
                float(s["decoded_v"]) - float(s["mean_exposure_v"])
                for s in samples
                if int(s["case"]) == row["case"]
            ]
            assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(row["voltage_rmse_v"])
