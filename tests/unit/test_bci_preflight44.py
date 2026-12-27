import json

import pytest

from scripts.bci_duplex import preflight44 as p


def packet(tmp_path):
    m = p.template()
    m["revision"] = "dummy"
    m["groups"] = [dict(group_id=x, article_ids=[x + "1"]) for x in "AB"]
    for role, d in m["documents"].items():
        f = tmp_path / role
        f.write_text("Synthetic unit test " + role)
        d.update(
            path=role,
            sha256=p.digest(f),
            revision="dummy",
            article_ids=["A1", "B1"],
            functions=["sensing", "stimulation"],
        )
    return m


def check(tmp_path, m):
    path = tmp_path / "test.json"
    path.write_text(json.dumps(m))
    return p.review(path)


def test_no_automatic_clearance(tmp_path):
    assert not check(tmp_path, p.template())["document_links_consistent"]
    result = check(tmp_path, packet(tmp_path))
    assert result["document_links_consistent"]
    assert not result["physical_test_ready"] and not result["physical_validation"]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("revision", "other"),
        ("article_ids", ["A1"]),
        ("functions", ["sensing"]),
        ("sha256", "wrong"),
        ("path", "../escape"),
    ],
)
def test_inconsistent_record(tmp_path, field, bad):
    m = packet(tmp_path)
    m["documents"]["article_record"][field] = bad
    assert not check(tmp_path, m)["document_links_consistent"]


def test_same_copy_cannot_be_two_groups(tmp_path):
    m = packet(tmp_path)
    m["groups"][1]["article_ids"] = ["A1"]
    assert not check(tmp_path, m)["document_links_consistent"]


@pytest.mark.parametrize(
    "source",
    [
        "candidate39.json",
        "inventory45.json",
        "checkout41/scored.json",
        "raw56/synthetic.npz",
        "raw56/review.json",
        "article44.template.json",
        "layout57.csv",
    ],
)
def test_renamed_archive_cannot_replace_physical_evidence(tmp_path, source):
    m = packet(tmp_path)
    copy = tmp_path / "relabelled.dat"
    copy.write_bytes((p.MODEL.parent / source).read_bytes())
    m["documents"]["fixture_calibration"].update(path=copy.name, sha256=p.digest(copy))
    report = check(tmp_path, m)
    assert report["decision"] == "hold"
    assert any("Archived" in error for error in report["errors"])


def test_camera_dossier(tmp_path):
    from scripts.bci_duplex import raw56

    m = packet(tmp_path)
    path = tmp_path / "test.json"
    check(tmp_path, m)
    d = dict(
        article_ids=dict(A="A1", B="B1"),
        port_groups=dict(A="A", B="B"),
        manifest_sha256=p.digest(path),
        revision=m["revision"],
        fixture_calibration_sha256=m["documents"]["fixture_calibration"]["sha256"],
    )
    assert not raw56.check_manifest(d, path)["physical_test_ready"]
    for key in ("revision", "manifest_sha256", "fixture_calibration_sha256"):
        with pytest.raises(ValueError, match=key):
            raw56.check_manifest(dict(d, **{key: "other"}), path)
    with pytest.raises(ValueError, match="Port"):
        raw56.check_manifest(dict(d, port_groups=dict(A="B", B="A")), path)
    with pytest.raises(ValueError, match="Archived"):
        raw56.analyse(raw56.EXAMPLE, raw56.ROOT / "synthetic.npz", path)
    (tmp_path / "fixture_calibration").write_text("changed")
    with pytest.raises(ValueError, match="Incomplete"):
        raw56.check_manifest(d, path)
