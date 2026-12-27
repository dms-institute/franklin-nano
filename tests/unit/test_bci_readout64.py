from collections import Counter

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import copy_capture

from scripts.bci_duplex import readout64 as x


def test_local_projection_matches_single_copy():
    b, t, _ = x.s.r.sim.tr.design()
    xy = np.zeros((1, 2))
    radius = 100e-9
    # Small disk, uniform emission versus the legacy Gaussian within the disk.
    result = x.lc.collection(b.scope, t, xy, radius, 0.0)
    previous = copy_capture.capture(b.scope, t, xy, radius, 0.0)
    np.testing.assert_allclose(result[:, 0, 0], previous, atol=1e-6)
    np.testing.assert_allclose(result[:, 0, 0], result[::-1, 1, 0], atol=1e-12)


def test_brightness_history():
    levels = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 1.0]])
    out = x.lc.emission(levels, 0.3)
    np.testing.assert_allclose(out[:, 2], np.exp(-0.9))
    assert out[0, 0] == 0 and out[1, 0] > out[1, 1]
    with pytest.raises(ValueError):
        x.lc.emission(-levels, 0.3)


def test_local_receiver():
    report = x.s.c.r.audit(x.r.root / "readout64.json")
    data = x.s.c.r.audit(x.r.root / "local63.json")
    assert not report["physical_test_ready"] and not report["physical_validation"]
    x.old.check_controls(report["rows"])
    assert report["max_grid_error"] < 0.001
    assert report["storage"]["max_abs_photon_residual"] < 1e-4
    totals = Counter()
    for row in report["rows"]:
        if row["group"] == "flat":
            continue
        record = data["rows"][row["case"]]
        assert row["truth_s"] == record["truth_s"]
        assert row["truth_s"] != record["previous_s"] or row["mode"] == "quiet"
        score = x.r.score(row["truth_s"], row["calls_s"])
        assert row["score"]["joint_clean"] == int(record["actuated"] and score["clean"])
        totals.update(score)
    assert totals["records"] == 1312 and totals["events"] == 1920
    for key, value in totals.items():
        assert report["totals"]["simulated"][key] == value
