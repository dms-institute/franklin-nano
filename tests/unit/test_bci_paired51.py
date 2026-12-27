import json
from pathlib import Path

import pytest

from scripts.bci_duplex.paired51 import review


def sample():
    return json.loads(Path("docs/bci-bench50/synthetic51.json").read_text())


def test_extra_quiet_and_pickup():
    result = review(sample())
    assert result["clean_pairs_25us"] == 5
    assert result["pairs"]["AB_A"]["timing"] is None
    assert result["quiet_calls"]["B"] == {"A": 1, "B": 0}
    assert not result["monitor"]["BA_B"]["addressed_excludes_zero"]
    assert result["monitor"]["AB_B"]["intervals_v"]["B"] == pytest.approx([0.46, 0.54])
    assert result["monitor"]["AB_B"]["intervals_v"]["A"] == pytest.approx([-0.04, 0.04])
    assert not result["physical_test_ready"] and not result["physical_validation"]


def test_missing_call_and_uncertain_deadline():
    data = sample()
    data["records"][3]["calls_us"]["A"] = []
    data["records"][6]["calls_us"]["B"] = [1024]
    result = review(data)
    assert result["clean_pairs_25us"] == 3
    assert result["pairs"]["BA_off"]["timing"]["timing_within_bounds"] == {"25": False, "50": True}


@pytest.mark.parametrize(
    "field,bad",
    [
        ("clock_id", "changed"),
        ("article_ids", {}),
        ("clipped", True),
        ("dropped", True),
        ("duration_us", 16000),
        ("dummy_v", {"A": 0}),
        ("article_v", {"A": 0, "B": float("nan")}),
        ("command", "A"),
    ],
)
def test_invalid(field, bad):
    data = sample()
    data["records"][0][field] = bad
    with pytest.raises(ValueError):
        review(data)


def test_incomplete():
    data = sample()
    data["records"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        review(data)


def test_clean_rehearsal_and_neighbor(tmp_path, monkeypatch, capsys):
    from scripts.bci_duplex.paired51 import main

    data = sample()
    data["records"][2]["calls_us"]["A"] = []
    data["records"][4]["calls_us"]["A"].pop()
    for row in data["records"][-2:]:
        row["article_v"][row["command"]] += 0.5
    path = tmp_path / "example.json"
    monkeypatch.setattr("sys.argv", ["paired51", str(path)])
    path.write_text(json.dumps(data))
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "hold"
    data["records"][4]["article_v"]["B"] = 0.1
    path.write_text(json.dumps(data))
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["monitor"]["AB_A"]["neighbor_excludes_zero"]
