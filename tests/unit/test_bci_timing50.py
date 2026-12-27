import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from scripts.bci_duplex import preflight44, timing50

ROOT = Path("docs/bci-bench50")


def pair():
    return json.loads((ROOT / "example.json").read_text())


def test_timing():
    events = pair()
    report = timing50.score(events)
    assert report["timing_within_bounds"] == {"25": False, "50": True}
    assert report["maximum_gap_error_us"] == 6
    assert not report["physical_test_ready"] and not report["physical_validation"]
    events[0]["call_us"] = 23
    assert timing50.score(events)["timing_within_bounds"]["25"]
    events[0]["call_us"] = 1
    assert not timing50.score(events)["timing_within_bounds"]["50"]


def test_order_and_gap():
    events = pair()
    events[1].update(reference_us=2, call_us=26)
    assert not timing50.score(events)["timing_within_bounds"]["50"]
    events[1].update(reference_us=50, call_us=96)
    assert not timing50.score(events)["timing_within_bounds"]["50"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("port", "A"),
        ("clock_id", "other"),
        ("reference_us", float("nan")),
        ("call_bound_us", -1),
        ("call_us", True),
    ],
)
def test_invalid(key, value):
    events = pair()
    events[1][key] = value
    with pytest.raises(ValueError):
        timing50.score(events)


def test_draft_records():
    archives = preflight44.archived_digests()
    for path in [*ROOT.iterdir(), preflight44.MODEL.parent / "optics49_490001.json"]:
        assert preflight44.digest(path) in archives
    for path in ROOT.glob("*.csv"):
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        assert rows and all(
            None not in row and row["status"] in {"unverified", "excluded"} for row in rows
        )
    inventory = json.loads((preflight44.MODEL.parent / "inventory45.json").read_text())
    a, b = ElementTree.parse(ROOT / "layout.svg").findall(".//{*}circle")
    diameter = inventory["diameter_m"] * 50e6
    assert float(a.get("r")) * 2 == pytest.approx(diameter)
    assert a.get("r") == b.get("r")
    assert float(b.get("cx")) - float(a.get("cx")) == pytest.approx(inventory["spacing_m"] * 50e6)
