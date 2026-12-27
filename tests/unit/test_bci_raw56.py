import json

import numpy as np
import pytest

from scripts.bci_duplex import raw56 as x


@pytest.fixture(scope="module")
def cal():
    return x.calibration()


def capture():
    with np.load(x.ROOT / "synthetic.npz", allow_pickle=False) as a:
        return json.loads(x.EXAMPLE.read_bytes()), dict(a)


def test_archive_and_wrong_metadata(tmp_path):
    result = x.analyse(x.EXAMPLE, x.ROOT / "synthetic.npz")
    assert json.loads(json.dumps(result)) == json.loads((x.ROOT / "review.json").read_bytes())
    assert not result["screen_passed"] and result["clean_pairs_25us"] == 0
    assert ["quiet_B", "A"] in result["disagreements"]
    assert result["derived_calls_us"]["AB_A"]["A"] == pytest.approx([1087.5])
    path = tmp_path / "other.json"
    path.write_bytes(x.EXAMPLE.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Wrong paired"):
        x.analyse(path, x.ROOT / "synthetic.npz")


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("invalid", (1, 0, 400), True),
        ("blank_invalid", (0, 0, 0, 1), True),
        ("counts_e", (1, 0, 30), 5000),
        ("ports", 1, "BA"),
        ("clocks", 1, "other"),
        ("cameras", 0, "other"),
        ("ends_s", (1, 120), 1.0),
        ("ids", (1, 500), 499),
        ("pickup", (0, 1, 1), 1.0),
    ],
)
def test_reject_invalid_camera(cal, field, index, value):
    data, raw = capture()
    raw["quiet_off_" + field][index] = value
    with pytest.raises(ValueError):
        x.review(data, raw, cal)


def test_gain_cancellation(cal):
    data, raw = capture()
    a = raw["quiet_off_counts_e"]
    a[0] += 300
    a[1] -= 300
    with pytest.raises(ValueError, match="Single-camera"):
        x.review(data, raw, cal)


def test_matched_control_and_forged_call(cal):
    data, raw = capture()
    for row in data["records"]:
        key = row["order"] + "_" + row["command"]
        if row["order"] != "quiet":
            for field in ("counts_e", "pickup"):
                a = raw[key + "_" + field]
                a[..., :-7] = a[..., 7:].copy()
        if row["order"] == "BA" and row["command"] != "off":
            row["article_v"][row["command"]] += 0.5
        row["calls_us"] = {
            p: [] if v is None else [v + 17.5] for p, v in row["references_us"].items()
        }
    result = x.review(data, raw, cal)
    assert result["screen_passed"] and result["clean_pairs_25us"] == 6
    assert not result["physical_test_ready"] and not result["physical_validation"]
    data["records"][0]["calls_us"]["A"] = [2.0]
    assert not x.review(data, raw, cal)["screen_passed"]
