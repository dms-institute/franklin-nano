import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from franklin_nano import layout as m

SAMPLE = Path(__file__).resolve().parents[2] / "examples/layouts/array.json"


def test_round_trip(tmp_path):
    path = tmp_path / "layout.json"
    m.save(m.load(SAMPLE), path)
    assert path.read_bytes() == SAMPLE.read_bytes()
    path.write_text('{"version":1,"version":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        m.load(path)


@pytest.mark.parametrize(
    "key,value",
    [("width", float("nan")), ("version", 2), ("unit", "um"), ("height", True)],
)
def test_reject_invalid(key, value):
    with pytest.raises(ValueError):
        m.validate(dict(m.load(SAMPLE), **{key: value}))


def test_ids_and_escaping():
    d = m.load(SAMPLE)
    rect = d["layers"][1]["rectangles"][0]
    rect["id"] = "left"
    with pytest.raises(ValueError):
        m.validate(d)
    rect["id"] = '<tag & "quoted">'
    root = ET.fromstring(m.svg(d))
    assert root.attrib["viewBox"] == "0 0 200 116.0"
    assert root.find(".//*[@data-feature='bar']") is None
    assert rect["id"] in [e.get("data-feature") for e in root.iter()]
    assert "40 nm" in root.itertext()


def test_rules():
    d = m.load(SAMPLE)
    assert not m.violations(d, width=16, spacing=35)
    _left, mid, right = d["layers"][0]["rectangles"]
    mid["x"] = 50
    right["x"] = 171
    errors = m.violations(d, width=17, spacing=1)
    assert {(e["rule"], e["measured_nm"]) for e in errors} == {
        ("boundary", -1),
        ("spacing", 0),
        ("width", 16),
    }
    right["x"] = 170
    mid.update(x=53, y=89, height=10)
    assert not m.violations(d, width=10, spacing=5)


def test_cli(tmp_path, capsys):
    args = [str(SAMPLE), "--min-width", "16", "--min-spacing", "35", "--svg"]
    assert m.main([*args, str(tmp_path / "preview.svg")]) == 0
    assert json.loads(capsys.readouterr().out) == []
    args[2] = "17"
    assert m.main([*args, str(tmp_path / "preview.svg")]) == 1
    assert json.loads(capsys.readouterr().out)[0]["ids"] == ["bar"]
    with pytest.raises(SystemExit) as error:
        m.main([*args, str(SAMPLE)])
    assert error.value.code == 2


def test_study():
    from franklin_nano.tolerance import study

    design = m.load(SAMPLE)

    def run(sigma, width=10):
        return study(
            design, seed=15, samples=32, sigma_nm=sigma, width=width, spacing=10
        )

    assert run(0)["simulated_pass_fraction"] == 1
    assert run(0, 17)["simulated_pass_fraction"] == 0
    record = run(9)
    assert record == run(9)
    assert record["input_sha256"] != run(0)["input_sha256"]
    assert 0 < len(record["failures"]) < 32 and not record["measured"]
    assert design == m.load(SAMPLE)
