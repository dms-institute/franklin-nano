import json

import numpy as np
import pytest

from scripts.bci_duplex import capture43 as c


def capture(tmp_path, delay=5000, alter=None):
    kit = c.audit.kit
    raw = np.fromfile(kit / "host.bin", dtype=c.host.FORMAT).reshape(c.host.SHAPE)
    raw["ns"] = np.arange(c.host.SHAPE[1]) * 10000 + delay
    if alter:
        alter(raw)
    result = tmp_path / "digital.bin"
    raw.tofile(result)
    manifest = tmp_path / "meta.json"
    manifest.write_text(
        json.dumps(
            dict(
                receiver_id="synthetic test",
                clock="elapsed_ns",
                fixture_sha256=c.host.digest(kit / "fixture.bin"),
                result_sha256=c.host.digest(result),
            )
        )
    )
    return result, manifest


def test_external_clock_is_preserved(tmp_path):
    report = c.inspect_capture(*capture(tmp_path))
    saved = json.loads((c.audit.root / "readiness42.json").read_text())
    assert report["timing42"] == saved["c39"]
    late = c.inspect_capture(*capture(tmp_path, 100000))
    assert late["timing42"]["reported"]["active"]["hits"] == 0
    assert late["timing42"]["frame_estimate"] == saved["c39"]["frame_estimate"]
    assert not late["physical_test_ready"] and not late["physical_validation"]


@pytest.mark.parametrize("mask", [0, 2])
def test_missing_or_wrong_port(tmp_path, mask):
    def alter(raw):
        raw["mask"][0, 390] = mask

    report = c.inspect_capture(*capture(tmp_path, alter=alter))
    assert report["legacy41"]["mismatched_frames"] == 1
    assert report["failed_rows"][0]["row"] == 0
    assert report["failed_rows"][0]["estimate"]["hits"] == 0


def test_bad_clock_and_provenance(tmp_path):
    def alter(raw):
        raw["ns"][0, 390] = 1

    paths = capture(tmp_path, alter=alter)
    with pytest.raises(ValueError, match="Noncausal"):
        c.inspect_capture(*paths)
    paths[1].write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        c.inspect_capture(*paths)
    paths[0].write_bytes(b"")
    with pytest.raises(ValueError, match="length"):
        c.inspect_capture(*paths)


def test_cli_keeps_failing_review_and_preserves_existing_output(tmp_path, monkeypatch):
    result, manifest = capture(tmp_path)
    out = tmp_path / "review.json"
    monkeypatch.setattr(
        "sys.argv", ["capture43", str(result), "--external", str(manifest), "--out", str(out)]
    )
    assert c.main() == 1
    assert json.loads(out.read_text())["timing42"]["reported"]["active"]["hits"] == 125
    with pytest.raises(FileExistsError):
        c.main()
