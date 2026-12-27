"""Continuous optical carry, late routing faults and electrical edge observability."""

from dataclasses import replace

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import afterglow, stream

from scripts.bci_duplex import checkout17 as check
from scripts.bci_duplex import continuous17 as c


def acquire(writes, *, initial=(0, 0), idle=0, reset=False, well=5000):
    bank = afterglow.Afterglow(1000, 0.01, 0.9, 1.0)
    return stream.acquire(
        bank,
        writes,
        1e-4,
        0.0,
        10,
        idle,
        1.0,
        (1.0, 0.0),
        dict(well_e=well, background_e=0.0, read_noise_e=0.0),
        np.random.default_rng(1),
        initial=initial,
        reset=reset,
    )


def test_dark_records_retain_only_surviving_centers():
    writes = np.zeros((128, 2, 2, 5))
    r = acquire(writes, initial=(1000, 0))
    assert r.starting[0].tolist() == [1000, 0]
    np.testing.assert_array_equal(r.starting[1:], r.remaining[:-1])
    np.testing.assert_array_equal(r.counts, r.detected)
    np.testing.assert_array_equal(r.after_write, r.detected + r.remaining)
    assert r.detected[:, 0].sum() <= 1000
    assert not r.detected[:, 1].any()
    assert not acquire(writes, initial=(1000, 0), reset=True).detected.any()
    assert not acquire(writes, initial=(1000, 0), idle=1.0).starting[1:].any()


def test_stream_saturation_and_input_validation():
    x = np.full((16, 2, 2, 2), 1e7)
    r = acquire(x, well=1)
    assert r.clipped.all()
    assert r.counts.max() <= 10
    assert np.all(r.remaining + r.detected <= r.after_write)
    for invalid in (-x, x[:, 0], x * np.nan):
        with pytest.raises(ValueError):
            acquire(invalid)
    with pytest.raises(ValueError):
        acquire(x, initial=(1001, 0))


def test_write_distribution_matches_closed_form():
    x = np.full((2048, 2, 2, 3), 80.0)
    r = acquire(x, idle=1.0)
    model = afterglow.Afterglow(1000, 0.01, 0.9, 1.0)
    expected = model.occupation(np.full((1, 6), 80.0), 1e-4)[0]
    assert r.after_write.mean() / 1000 == pytest.approx(expected, abs=0.002)


def test_final_decoder_only_protects_upstream_faults():
    cfg, _, _ = c.m.temporal.load()
    d = np.arange(512) % 2
    enabled = np.ones(512, bool)

    def run(mode, **kw):
        return c.dispatch(cfg, d, enabled, d, 17, mode, **kw)

    assert run("stable")["ok"] == 512
    assert run("late", local=False)["wrong"] == 1
    assert run("late")["wrong"] == 0
    assert run("late")["trips"] == 1
    assert run("relabel")["wrong"] == 0
    assert run("after")["wrong"] == 1
    assert run("duplicate")["ok"] == 512
    assert run("lost")["quiet"] == 512


def test_timing_and_measurement():
    with pytest.raises(ValueError):
        check.schedule(0.003)
    schedule = check.schedule(check.IDLE)
    assert schedule["period_s"] == pytest.approx(0.00764)
    assert 0 < schedule["unallocated_s"] < 0.001
    edges = np.array(
        [[[-10, 10], [0, 0]], [[-10, 0], [0, 0]], [[0, 0], [-10, 10]], [[0, 0], [0, 0]]]
    )
    stats = check.score(edges, [-10, 10], 1.0, np.zeros(4, int), np.ones(4, bool))
    assert all(stats[k] == 1 for k in ("correct", "wrong", "unresolved", "quiet"))
    with pytest.raises(ValueError):
        check.measure(edges * np.nan, [-10, 10], 1.0)


def test_timed_replay_and_controls():
    b, t = c.m.design()
    waves = c.m.temporal.waveforms(np.loadtxt(c.m.PROFILES, delimiter=",", skiprows=1))
    r = check.trial(b, t, waves, 171000, n=128)
    assert r["split"] == 0.2
    assert r["routes"]["stable"]["correct"] > 115
    assert r["routes"]["late"]["wrong"] == 0
    assert r["routes"]["bridge"]["wrong"] == 1
    assert r["routes"]["spill"]["unresolved"] == 1
    assert r["routes"]["edge_loss"]["unresolved"] == 1
    assert r["routes"]["open"]["correct"] == 0
    assert r["routes"]["after"]["wrong"] == 1
    assert r["routes"]["stable"]["unrequested"] == 0
    assert r["write_j"] * c.CAL == pytest.approx(r["calibration_write_j"], abs=1e-20)
    assert check.trial(b, replace(t, side=1), waves, 171000, n=128)["armed"] == 0
    assert check.trial(b, t, waves, 171000, n=128, fault="blank")["armed"] == 0


def test_two_load_isolation_rejects_corruption_and_crosstalk(tmp_path):
    from scripts.bci_duplex import isolation17 as iso

    folder = tmp_path / "kit"
    iso.prepare(folder)
    manifest = iso.verify(folder)
    spec, _, rows = iso.plan()
    for mode in ("nominal", "swap", "open", "bridge", "edge_loss", "spill", "noisy", "stuck"):
        raw = iso.fixture_data(spec, rows, manifest, 172100, mode)
        r = iso.score(raw, spec, rows, manifest, synthetic=True)
        assert r["screen"] == (mode == "nominal")
        assert r["physical_validation"] is False
    raw = iso.fixture_data(spec, rows, manifest, 172100, "nominal")
    path = tmp_path / "test.npz"
    np.savez(path, **raw)
    with pytest.raises(ValueError, match="evidence class"):
        iso.analyse(folder, path)
    raw["fixture_id"] = np.asarray("test-only")
    np.savez(path, **raw)
    assert iso.analyse(folder, path)["source"] == "external/unverified"
    for key in (
        "sync_error_s",
        "clipped",
        "dropped",
        "reference_port",
        "row_id",
        "reference_c",
        "current_a",
    ):
        bad = raw[key].astype(float)
        bad.flat[0] = np.nan if key == "current_a" else 10
        with pytest.raises(ValueError):
            iso.score({**raw, key: bad}, spec, rows, manifest)
    (folder / "fixture.json").write_text("{}")
    with pytest.raises(ValueError, match="Modified plan"):
        iso.analyse(folder, path)
