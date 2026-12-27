"""Unit tests for Candidate 32 membrane-embedded light-gated channel patch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.channel_actuator import LightGatedChannel


def test_light_gated_channel_kinetics_and_current():
    ch = LightGatedChannel()
    dt = 10e-6
    irr = np.zeros((2, 200))
    irr[0, 10:110] = 250_000.0  # 1 ms command on site 0 only
    op = ch.open_fraction(irr, dt)
    assert op.shape == irr.shape
    assert np.all((op >= 0.0) & (op <= 1.0))
    assert op[0, 109] > op[0, 10] > 0.0
    assert op[0, 199] < op[0, 109]  # decays after light off
    assert np.all(op[1] == 0.0)

    j_rest = ch.current_uA_cm2(op[0, 109], -0.065, 4000, 1e-9)
    j_dep = ch.current_uA_cm2(op[0, 109], 0.0, 4000, 1e-9)
    assert j_rest > 0.0
    assert j_dep == pytest.approx(0.0)

    with pytest.raises(ValueError):
        LightGatedChannel(single_conductance_s=0.0)
    with pytest.raises(ValueError):
        ch.open_fraction(np.full((1, 5), -1.0), dt)


def test_candidate32_report_integrity_and_checks():
    path = Path("runs/bci_duplex/candidate32.json")
    report = json.loads(path.read_text())
    assert report["candidate"] == "32"
    assert report["physical_validation"] is False
    assert report["physical_test_ready"] is False
    assert report["assumed_material"] is True
    assert report["all_simulation_checks_passed"] is True
    for src, expected in report["source_sha256"].items():
        with Path(src).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        assert actual == expected, f"Stale hash for {src}"
    assert report["packing"]["thickness_nm"] == 5.0
    assert report["packing"]["under_30pct_packing"] is True
    assert report["actuation"]["all_selective"] is True
    assert report["actuation"]["all_dual_ordered"] is True
    assert report["optics"]["pprc"]["adaptive_mean"] >= 0.90
    assert report["optics"]["timing"]["control_false_calls"] == 0
