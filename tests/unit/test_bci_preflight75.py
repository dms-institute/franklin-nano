import csv
from datetime import date
from pathlib import Path

import pytest

from scripts.bci_duplex import floorplan73 as f
from scripts.bci_duplex import preflight75 as p


def packet(root):
    f._write_verified_bom(root / "bom.csv")
    f._write_verified_fixture(root / "fixture.csv")
    for name in p.TABLES.values():
        with (root / name).open() as stream:
            for row in csv.DictReader(stream):
                for key in ("compatibility_record", "certificate", "raw_reference"):
                    if key in row:
                        (root / row[key]).write_text("test only " + row[key])
    return {k: dict(path=v, sha256=p.rp.file_sha256(root / v)) for k, v in p.TABLES.items()}


def test_current_packet():
    result = p.review(Path("docs/bci-packet69"), date(2026, 12, 26))
    assert result["verified_roles"] == result["verified_channels"] == 0
    assert result["decision"] == "hold" and not result["physical_test_ready"]


def test_dates(tmp_path):
    docs = packet(tmp_path)
    for day in (date(2026, 12, 1), date(2027, 12, 1)):
        errors, hashes = p.evidence(tmp_path, docs, day, set())
        assert not errors and len(hashes) == 23
    for day in (date(2026, 11, 30), date(2027, 12, 2)):
        assert len(p.evidence(tmp_path, docs, day, set())[0]) == 11


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("CLK-MASTER-01", "clock2", "shared fixture clock"),
        ("2026-12-01", "invalid", "calibration invalid"),
        ("cal_input_A.csv", "../outside", "external evidence"),
        ("cal_input_A.csv", "bom.csv", "circular reference"),
    ],
)
def test_mismatch(tmp_path, old, new, expected):
    docs = packet(tmp_path)
    path = tmp_path / "fixture.csv"
    path.write_text(path.read_text().replace(old, new, 1))
    errors, _ = p.evidence(tmp_path, docs, date(2026, 12, 26), set())
    assert any("bind the audited" in e for e in errors)
    assert any(expected in e for e in errors)


def test_archived_and_missing(tmp_path):
    docs = packet(tmp_path)
    (tmp_path / "cal_input_A.csv").unlink()
    banned = {p.rp.file_sha256(tmp_path / "COMPAT-ST-001")}
    errors, _ = p.evidence(tmp_path, docs, date(2026, 12, 26), banned)
    assert len(errors) == 9
