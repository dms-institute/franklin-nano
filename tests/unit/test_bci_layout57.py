import csv
import json
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import copy_layout as layout

from scripts.bci_duplex import preflight44 as p


def test_counts():
    assert layout.partition(512000, 4000, 256) == (250, 2048, 16)
    assert layout.partition(800000, 4000, 256) == (250, 3200, 16)
    with pytest.raises(ValueError):
        layout.partition(512000, 4000, 0)
    with pytest.raises(ValueError):
        layout.lattice(249)


def test_overlap_and_edge():
    assert layout.clearance([[0, 0], [1, 0]], 1, 4)["margin_m"] == -0.5
    assert layout.clearance([[0, 0], [4, 0]], 1, 4)["margin_m"] == -1
    with pytest.raises(ValueError):
        layout.clearance([[0, 0], [np.nan, 0]], 1, 4)


def test_layout_archive():
    root = p.MODEL.parent
    report = json.loads((root / "layout57.json").read_bytes())
    for name, digest in report["source_sha256"].items():
        assert p.digest(Path(name)) == digest
    with (root / "layout57.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 500
    for site, offset in zip("AB", (0, 5e-6), strict=True):
        group = [row for row in rows if row["site"] == site]
        assert len(group) == len({row["copy"] for row in group}) == 250
        assert sum(int(row["reporters"]) for row in group) == 512000
        assert sum(int(row["channels"]) for row in group) == 4000
        xy = np.array([(float(row["x_m"]) - offset, float(row["y_m"])) for row in group])
        np.testing.assert_allclose(xy, layout.lattice(250) * report["pitch_m"], atol=1e-20)
        assert layout.clearance(xy, 100e-9, 2.19e-6)["margin_m"] > 24e-9
    assert report["original_square"]["edge_m"] < 0
    assert report["unadjusted"]["shifts_over_25us"] == 60
    fixed = report["matched_center"]
    assert fixed["events_after"] == fixed["events_before"] == 60
    assert fixed["traces_with_changed_count"] == 0
    assert fixed["max_equal_count_shift_s"] < 2.5e-6
    assert not report["physical_test_ready"] and not report["physical_validation"]
