"""Unit tests for Candidate 30 matched single-unit checkout and EDL load audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.materials import library as mat_lib
from franklin_nano.simulation.optical_link import interface_load as load

from scripts.bci_duplex import stack30


def test_interface_load_validation_and_scaling():
    model = mat_lib.citrate_gold()
    cond = {"temperature_k": model.conditions["temperature_k"]}
    small = load.interface(model.medium, cond, 2e-15, 2e-7, 3000.0)
    big = load.interface(model.medium, cond, 8e-15, 2e-7, 3000.0)
    assert small["series_capacitance_f"] > 0
    assert big["series_capacitance_f"] == pytest.approx(4 * small["series_capacitance_f"], rel=1e-6)

    q = load.edges(np.array([1e-11, 2e-11]), -0.5, 1e8, 5e-13, 1e-5, 400, 5)
    assert q.shape == (2, 2)
    assert q[1, 0] == pytest.approx(2 * q[0, 0], rel=1e-9)
    assert q[0, 0] < 0 < q[0, 1]

    with pytest.raises(ValueError):
        load.interface(model.medium, cond, 0.0, 2e-7, 3000.0)
    with pytest.raises(ValueError):
        load.edges(np.array([-1.0]), -0.5, 1e8, 5e-13, 1e-5, 10, 5)


def test_fixture30_manifest_and_stack30_report():
    manifest = stack30.verify(stack30.ROOT)
    report_path = Path("runs/bci_duplex/stack30.json")
    report = json.loads(report_path.read_text())
    assert report["candidate"] == "30"
    assert report["physical_test_ready"] is False
    assert report["manifest_sha256"] == manifest
    for src, expected in report["source_sha256"].items():
        with Path(src).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        assert actual == expected, f"Stale hash for {src}"

    # Verify the three load cases preserve honest physical findings.
    by_name = {row["name"]: row for row in report["loads"]}
    assert by_name["assumed"]["active"] == [True, False]
    assert by_name["actuator"]["active"] == [False, False]
    assert by_name["entire_surface_split"]["active"] == [False, False]
    assert by_name["actuator"]["required_area_multiplier"] > 1000.0

    # Verify matched single-unit rehearsals: 3 nominal pass, 2 fault controls fail.
    assert [row["fixture_screen"] for row in report["rehearsals"]] == [
        True,
        True,
        True,
        False,
        False,
    ]


def test_fixture30_analyse_rejects_wrong_manifest(tmp_path):
    dummy = stack30.ROOT / "dummy.csv"
    bad_raw = tmp_path / "wrong_manifest.npz"
    np.savez(bad_raw, manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="Wrong single-unit fixture"):
        stack30.analyse(stack30.ROOT, bad_raw, dummy)
