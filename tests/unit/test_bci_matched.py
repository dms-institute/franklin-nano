"""Physical evidence must not be inferred from successful inert rehearsals."""

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.bci_duplex import fixture16 as kit
from scripts.bci_duplex import matched as m


@pytest.fixture(scope="module")
def fixture():
    return kit.fixture()


def test_geometry_transfer(fixture):
    b, t, budget, spec = fixture
    ref = json.loads(m.BASE.read_text())
    assert budget["units"] == 1
    assert budget["read_wavelength_m"] == pytest.approx(522e-9, abs=1e-14)
    assert t.actuator_fraction == ref["tile"]["actuator_fraction"]
    assert t.memory_fraction == ref["tile"]["memory_fraction"]
    assert budget["emitted_per_bin"] * 400 == pytest.approx(ref["budget"]["emitted_per_bin"])
    assert spec["optical_window_s"] == pytest.approx(0.0032)
    assert spec["article_read_s"] == pytest.approx(3.84)
    assert spec["max_dummy_sd_c"] < 1e-16
    assert not spec["physical_validation"]
    env = m.environment(b, t)
    assert env["simultaneous_steady_k"] > 0
    assert "522 nm" in env["water"][0]["detail"]


def test_optical_chain_requires_calibration(fixture):
    b, t, _, _ = fixture
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    one = m.link(b, t, waves, 160310, n=64, require_cal=True)
    assert not one["calibration"] and one["quiet"] == 64 and not one["qualified"]
    tile = replace(t, side=20, background_e=t.background_e / 16)
    row = m.link(b, tile, waves, 162000, n=128, require_cal=True, reference_bins=131072)
    assert row["calibration"] and row["correct"] > 0
    assert row["storage_photons"] + row["prompt_photons"] == pytest.approx(row["mean_emitted"])
    assert row["storage_photons"] == pytest.approx(0.2 * row["mean_emitted"])
    for mode, item in row["routes"].items():
        assert item["correct"] + item["quiet"] + item["wrong_goal"] == 128
        if mode in ("common", "lost"):
            assert item["quiet"] == 128
    assert row["routes"]["late"]["wrong_goal"] == 1
    assert not row["fault_free_all_modes"]


def test_manifest_recomputed(tmp_path):
    folder = tmp_path / "kit"
    kit.prepare(folder)
    kit.verify(folder)
    (folder / "schedule.csv").write_text("tampered")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["schedule.csv"] = m.pc.digest(folder / "schedule.csv")
    kit.save(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Changed fixture"):
        kit.verify(folder)


def test_capture_checks(fixture, tmp_path):
    b, t, budget, spec = fixture
    records = json.loads(json.dumps(b.records))
    records["trials"]["value"] = 5
    b = m.Bench(json.dumps(records))
    spec = dict(spec, rows=80)
    raw, rows = kit.simulate(b, t, budget, spec, 163000)
    path = tmp_path / "dummy.csv"
    m.write_dummy(path, rows)
    with pytest.raises(ValueError, match="Rehearsal"):
        kit.score(raw, path, b, t, spec, synthetic=False)
    assert not kit.score(raw, path, b, t, spec, synthetic=True)["physical_validation"]
    for name, value in (
        ("row_id", 9),
        ("sync_error_s", 1.0),
        ("detected_e", t.well_e),
        ("voltage_v", 1.0),
        ("clipped", 1),
        ("dropped", 1),
        ("off_current_a", float("nan")),
    ):
        bad = raw[name].copy()
        bad.flat[0] = value
        with pytest.raises(ValueError):
            kit.table({**raw, name: bad}, b, t, spec, synthetic=True)
    raw["detected_e"] = raw["detected_e"][:, :-1]
    with pytest.raises(ValueError, match="Invalid detected_e"):
        kit.table(raw, b, t, spec, synthetic=True)


def test_delayed_information_bound(fixture):
    from scripts.bci_duplex import photon_limit

    b, t, _, _ = fixture
    assert photon_limit.ceiling([0, 0], [0, 0], 2) == 0.5
    assert photon_limit.ceiling([1, 0], [0, 1], 2) == 1
    with pytest.raises(ValueError):
        photon_limit.ceiling([1, 0], [0, 2], 2)
    # Direct enumeration of optimal binary discrimination for two independent bits.
    p, q = np.array([0.2, 0.7]), np.array([0.4, 0.1])
    events = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    def density(v):
        return np.prod(np.where(events, v, 1 - v), axis=1)

    exact = np.maximum(density(p), density(q)).sum() / 2
    assert exact <= photon_limit.ceiling(p, q, 1)
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    baseline = photon_limit.screen(b, t, waves)
    ideal = photon_limit.screen(b, t, waves, collection=1.0)
    assert baseline["profile_pairs"] == 7056
    assert 0.5 < baseline["mean_accuracy_ceiling"] < ideal["mean_accuracy_ceiling"] < 0.75
    assert photon_limit.screen(b, t, waves, reset=True)["mean_accuracy_ceiling"] == pytest.approx(
        0.5, abs=1e-6
    )


def test_joint_trace_replay(fixture, tmp_path, monkeypatch):
    from scripts.bci_duplex import joint16 as j

    b, t, budget, spec = fixture
    records = json.loads(json.dumps(b.records))
    records["trials"]["value"] = 10
    b = m.Bench(json.dumps(records))
    spec = dict(spec, rows=160)
    monkeypatch.setattr(kit, "fixture", lambda: (b, t, budget, spec))
    folder = tmp_path / "kit"
    kit.prepare(folder)
    raw, rows = kit.simulate(b, t, budget, spec, 168000)
    dummy = tmp_path / "dummy.csv"
    m.write_dummy(dummy, rows)
    raw.update(j.simulate_tail(b, t, budget, spec, 168001, 1.0, empty=True))
    raw["article_id"] = np.asarray("test-only-unverified")
    raw["manifest_sha256"] = np.asarray(kit.verify(folder))
    path = tmp_path / "input.npz"
    np.savez(path, **raw)
    report = j.analyse(folder, path, dummy)
    assert not report["joint_screen"] and not report["physical_validation"]
    assert report["source"] == "external/unverified"
    assert report["raw_sha256"] == m.pc.digest(path)
    raw["delay_s"][0] = 0
    with pytest.raises(ValueError, match="delayed"):
        j.delayed(raw, b, t, spec)
    raw["manifest_sha256"] = np.asarray("changed")
    np.savez(path, **raw)
    with pytest.raises(ValueError, match="Wrong acquisition"):
        j.analyse(folder, path, dummy)


def test_no_glow_from_common_light(fixture):
    from scripts.bci_duplex import joint16 as j

    b, t, _, spec = fixture
    rows = np.array(list(m.pc.schedule(b)))
    x = 10 + rows[:, 3] * 7 + rows[:, 4] * 12
    raw = {"delay_s": np.full(len(x), j.GAP), "delayed_e": np.tile(x[:, None], (1, j.BINS))}
    checks = j.delayed(raw, b, t, spec)
    assert not any(c["resolved"] for c in checks)
    raw["delayed_e"] += ((1 + rows[:, 0] % 2) * rows[:, 1] * rows[:, 3])[:, None]
    assert all(c["resolved"] for c in j.delayed(raw, b, t, spec))


def test_four_capture_pool():
    from scripts.bci_duplex import repeat16

    readings = np.arange(24, dtype=float).reshape(4, 6) + 100
    records = []
    for i, x in enumerate(readings):
        stats = dict(mean_e=x.mean(), sem_e=x.std(ddof=1) / np.sqrt(len(x)))
        records.append(
            dict(
                source="external/unverified",
                article_id="ref",
                raw_sha256=i,
                dummy_sha256=i,
                trace_digest=i,
                manifest_sha256="kit",
                late=[stats, stats],
                fixture_screen=True,
            )
        )
    result = repeat16.pool(records, 6)
    assert result["pooled"][0]["sem_e"] == pytest.approx(
        readings.std(ddof=1) / np.sqrt(readings.size)
    )
    assert result["joint_screen"] and not result["physical_validation"]
    for patch in (
        dict(article_id="other"),
        dict(trace_digest=1),
        dict(dummy_sha256=1),
        dict(raw_sha256=1),
        dict(source="simulation"),
        dict(manifest_sha256="other"),
    ):
        with pytest.raises(ValueError):
            repeat16.pool([dict(records[0], **patch), *records[1:]], 6)
    with pytest.raises(ValueError):
        repeat16.pool(records[:3], 6)
    records[0]["fixture_screen"] = False
    assert not repeat16.pool(records, 6)["joint_screen"]
