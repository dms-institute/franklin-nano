"""Energy bookkeeping, input isolation and port fault tests for Candidates 11–13."""

from dataclasses import replace

import numpy as np
import pytest
from franklin_nano.simulation.optical_link import gated

from scripts.bci_duplex import guarded, parallel_read, peak_check, temporal


@pytest.fixture(scope="module")
def setup():
    return temporal.load()


def test_two_writes_match_one_contiguous_record():
    m = guarded.BANK
    x = np.array([[0.0, 200.0, 50.0, 10.0], [1e6, 1e5, 0.0, 0.0]])
    p = m.occupation(x[:, :2], 1e-5)
    q = gated.advance(m, p, x[:, 2:], 1e-5)
    np.testing.assert_allclose(q, m.occupation(x, 1e-5))
    with pytest.raises(ValueError):
        gated.advance(m, [-1.0, 1.0], x, 1e-5)


def test_release_is_single_use():
    m = replace(guarded.BANK, centers=50, radiative_yield=1.0)
    t = dict(background_e=0.0, read_noise_e=0.0, well_e=100)
    for split in ((1.0, 0.0), (0.75, 0.25)):
        counts, clip = gated.delayed_counts(
            m, np.tile([1.0, 0.0], (16, 1)), 0.1, 4, 0.0, 1.0, split, t, np.random.default_rng(1)
        )
        assert np.all(counts.sum(1) == 50) and not clip.any()
    with pytest.raises(ValueError):
        gated.delayed_counts(
            m, [[0.0, 0.0]], 1.0, 1, 0.0, 1.0, (1.0, 0.3), t, np.random.default_rng(2)
        )


def test_mixing_conserves_flux_and_loses_edge_spill():
    a = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    out = gated.mix_line(a, 0.9, 0.1)
    np.testing.assert_allclose(out, [[0.9, 0.05, 0, 0], [0.05, 0.9, 0.05, 0]])
    with pytest.raises(ValueError):
        gated.mix_line(a, 0.95, 0.1)


def test_history_is_needed(setup):
    cfg, waves, _ = setup
    r = temporal.screen(cfg, waves, 20100, n=512)
    assert r["outcomes"]["nominal"]["optical"]["rate"] > 0.95
    for key in ("reset", "long_delay"):
        assert 0.4 < r["outcomes"][key]["optical"]["rate"] < 0.6
    with pytest.raises(ValueError):
        temporal.calibrate(np.ones((4, 2)), np.arange(4))


def test_temporal_energy_and_disjoint_branches(setup):
    cfg, waves, _ = setup
    a = guarded.integrate(cfg, waves, 99, 256)
    assert a["valid"].all() and not a["clipped"].any()
    assert np.array_equal(a["direct"][:, 0] + 2 * a["direct"][:, 1], a["code"])
    rest = 4 * temporal.WIDTH * cfg["budget"]["emitted_per_bin"] * guarded.POWER
    assert rest < a["incident"] < 1.3 * rest
    for fault in ("silent", "pair"):
        assert not guarded.integrate(cfg, waves, 99, 128, fault=fault)["valid"].any()
    with pytest.raises(ValueError):
        guarded.integrate(cfg, waves, 99, 128, split=1.0)


def test_no_activity_shortcut(setup):
    cfg, waves, _ = setup
    a = parallel_read.direct(cfg, waves, 1234, 32, 0.8, n=64, flat=True, start_bin=0)
    assert a["all_flags"]["count"] == 0
    assert a["active_flags"]["rate"] < 0.01


def test_clocked_peak_limit(setup):
    cfg, _, files = setup
    profiles = np.loadtxt(files[1], delimiter=",", skiprows=1)
    for power in (4, 16):
        r = peak_check.screen(cfg, profiles, 123, power, n=64)
        assert r["total_peak_w"] * r["duration_s"] == pytest.approx(r["read_energy_j"], abs=1e-17)
        assert r["per_site_rest_photons_per_bin"] == pytest.approx(
            cfg["budget"]["direct_per_bin"] * power / 16
        )
    with pytest.raises(ValueError):
        peak_check.screen(cfg, profiles, 123, 17)


def test_output_port_rejects_wrong_id_and_marks_unobserved_failure(setup):
    cfg, _, _ = setup
    cmd = np.arange(512) % 2
    for mode in ("stable", "reversed", "blocked", "both", "downstream"):
        result = guarded.route(cfg, cmd, np.ones(512, bool), 12, mode)
        if mode == "downstream":
            assert np.all(result[np.arange(512), 1 - cmd])
        elif mode in ("reversed", "blocked"):
            assert not result.any()
        else:
            assert np.array_equal(result, cmd[:, None] == np.arange(2))
    with pytest.raises(ValueError):
        guarded.endpoints(np.zeros((16, 2)), cfg["tile"])


def test_independent_reference(setup):
    cfg, _, _ = setup
    gain = np.array([1.02, 0.98])
    obs = np.full((32, 2), 1000.0) * gain
    corrected, estimate = guarded.correct(obs, gain, cfg["tile"], np.random.default_rng(12))
    np.testing.assert_allclose(estimate, gain, rtol=0.01)
    np.testing.assert_allclose(corrected, 1000, rtol=0.01)
    with pytest.raises(ValueError):
        guarded.correct(obs, gain, cfg["tile"], np.random.default_rng(1), samples=0)


def test_calibration_is_separate_and_debits_light(setup):
    cfg, _, files = setup
    profiles = np.loadtxt(files[1], delimiter=",", skiprows=1)
    kwargs = dict(n=64, drift=0.02, start=-20, duration=40)
    raw = peak_check.screen(cfg, profiles, 128, 16, **kwargs)
    calibrated = peak_check.screen(cfg, profiles, 128, 16, reference_bins=2048, **kwargs)
    assert raw["reference_intercepted_j"] == 0
    assert calibrated["reference_intercepted_j"] == pytest.approx(
        2048 * 1e-5 * calibrated["total_peak_w"]
    )
    assert calibrated["max_relative_gain_error"] < 0.005
    assert calibrated["all_with_timing"]["count"] > raw["all_with_timing"]["count"]


def test_fractional_arrivals_and_gain_after_reference(setup):
    cfg, waves, files = setup
    shape = np.array([0, 2, 3])
    a = parallel_read.interpolate(waves, shape, [0, 2.75, 20])
    np.testing.assert_allclose(
        a, [waves[4, 0], 0.25 * waves[6, 2] + 0.75 * waves[6, 3], waves[7, 20]]
    )
    with pytest.raises(ValueError):
        parallel_read.interpolate(waves, shape, [0, 1, 21])
    profiles = np.loadtxt(files[1], delimiter=",", skiprows=1)
    args = dict(n=64, drift=0.02, start=-20, duration=40, reference_bins=2048, continuous=True)
    ref = peak_check.screen(cfg, profiles, 128, 16, **args)
    shifted = peak_check.screen(cfg, profiles, 128, 16, residual=0.02, **args)
    assert ref["all_with_timing"]["count"] > shifted["all_with_timing"]["count"]
    assert shifted["max_relative_gain_error"] > 0.018
    assert ref["reference_intercepted_j"] == shifted["reference_intercepted_j"]


def test_quiet_tracking_has_no_lookahead_unless_buffered(setup):
    cfg, _, files = setup
    profiles = np.loadtxt(files[1], delimiter=",", skiprows=1)
    args = dict(
        n=128,
        drift=0.02,
        start=-20,
        duration=40,
        reference_bins=2048,
        continuous=True,
        residual=0.02,
    )

    def run(**extra):
        return peak_check.screen(cfg, profiles, 128, 16, **args, **extra)

    raw = run()
    causal = run(track=True)
    buffered = run(track=True, buffered=True)
    assert causal["first_block_correct"] == raw["first_block_correct"]
    assert causal["all_with_timing"]["count"] > raw["all_with_timing"]["count"]
    assert buffered["first_block_correct"] > causal["first_block_correct"]
    assert raw["read_energy_j"] == buffered["read_energy_j"]
    with pytest.raises(ValueError):
        run(buffered=True)
