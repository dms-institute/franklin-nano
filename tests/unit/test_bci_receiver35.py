"""Receiver checkout contracts, including failures before decoding."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.bci_duplex import receiver35 as r


@pytest.fixture
def small():
    ref = json.loads((r.ROOT / "manifest.json").read_text())
    with np.load(r.ROOT / "targets.npz", allow_pickle=False) as raw:
        kit = {k: v[:4].copy() for k, v in raw.items()}
    ref.update(rows=ref["rows"][:4], kit_sha256=r.digest(kit))
    return kit, ref, r.rehearsal(kit, ref)


def test_archived_rehearsal():
    ref = json.loads((r.ROOT / "manifest.json").read_text())
    report = json.loads((r.ROOT / "rehearsal.json").read_text())
    assert report["manifest_sha256"] == r.m.pc.digest(r.ROOT / "manifest.json")
    for path, expected in ref["source_sha256"].items():
        assert r.m.pc.digest(Path(path)) == expected
    with np.load(r.ROOT / "targets.npz", allow_pickle=False) as raw:
        assert r.digest(raw) == ref["kit_sha256"] == report["kit_sha256"]
    assert report["source"] == "simulation"
    assert not report["all_clean"] and not report["physical_validation"]
    assert report["summary"]["flat"]["clean"] == 160
    assert len(report["records"]) == 320


def test_external_contract_never_validates_hardware(small):
    kit, ref, raw = small
    with pytest.raises(ValueError, match="evidence"):
        r.assess(raw, kit, ref)
    raw.update(source=np.array("external"), receiver_id=np.array("test stub"))
    result = r.assess(raw, kit, ref)
    assert result["source"] == "external/unverified"
    assert not result["physical_validation"] and not result["physical_test_ready"]
    raw["counts_e"] = raw["counts_e"][:, ::-1]
    assert not r.assess(raw, kit, ref)["all_clean"]


@pytest.mark.parametrize(
    "key",
    [
        "row_id",
        "end_s",
        "monitor",
        "reference_e",
        "dropped",
        "clipped",
        "counts_e",
        "blank_fault",
        "blank_e",
        "kit_sha256",
    ],
)
def test_faults_rejected(small, key):
    kit, ref, raw = small
    if key == "kit_sha256":
        raw[key] = np.array("wrong")
    elif key in ("monitor", "reference_e"):
        raw[key] = raw[key][:, ::-1]
    elif key == "counts_e":
        raw[key].flat[0] = ref["well_e"]
    elif key == "blank_e":
        raw[key].flat[0] = np.nan
    else:
        raw[key].flat[0] = 1
    with pytest.raises(ValueError):
        r.assess(raw, kit, ref, external=False)
