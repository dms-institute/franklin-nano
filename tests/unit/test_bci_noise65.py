from collections import Counter

import numpy as np
import pytest

from scripts.bci_duplex import noise65 as x
from scripts.bci_duplex import readout64 as y


def sample(steps):
    return x.noise.counts(
        np.random.default_rng(2026),
        x.s.c.ca.LightGatedChannel(),
        np.ones((4, 1)),
        np.array([[0, 2e5, 2e5, 0, 0]]),
        np.zeros(4),
        16,
        0.001,
        steps,
    )


def test_same_jumps_at_both_resolutions():
    fine = sample(16)
    np.testing.assert_array_equal(fine[::4], sample(4))
    assert fine[:17].max() == 0
    assert 0 < fine[48] <= 64
    assert (np.diff(fine[48:]) <= 0).all()
    assert fine.min() >= 0 and fine.max() <= 64


def test_population_matches_exact_mean_and_variance():
    rng = np.random.default_rng(325)
    channel = x.s.c.ca.LightGatedChannel()
    beams = np.array([[1e5, 0.0]])
    n = 64
    final = np.array(
        [
            x.noise.counts(rng, channel, np.ones((1, 1)), beams, np.zeros(1), n, 0.0005, 1)[-1]
            for _ in range(2000)
        ]
    )
    p = channel.open_fraction(beams, 0.0005)[0, -1]
    variance = n * p * (1 - p)
    assert abs(final.mean() - n * p) < 5 * np.sqrt(variance / len(final))
    assert final.var() == pytest.approx(variance, rel=0.12)


def test_invalid_counts_and_extra_spikes():
    with pytest.raises(ValueError):
        sample(0)
    truth = [[0.001, 0.002], []]
    score = y.event_score(truth, [[0.001], []])
    assert score["records"] == score["multi_spike_records"] == 1
    assert score["unscored_events"] == score["events"] == 2 and not score["clean"]
    assert not x.old.actuated(truth, "single", 0)


def test_replay_and_true_trial_denominators():
    root = x.r.root
    a = x.s.c.r.audit(root / "noise65.json")
    b = x.s.c.r.audit(root / "switch66.json")
    assert not any(d[k] for d in (a, b) for k in ("physical_validation", "physical_test_ready"))
    assert a["records"] == b["channel_trials"] == 328
    assert a["max_step_error_s"] < 1e-6
    with np.load(root / "noise65.npz", allow_pickle=False) as archive:
        g = archive["open_count"]
        assert g.shape == (328, 2, 12801) and 0 <= g.min() <= g.max() <= 4000
        assert not g[:, :, 0].any()
        assert np.isfinite(archive["voltage_v"]).all()
    trials = {(row["case"], row["trial"]): row for row in a["rows"]}
    assert len(trials) == 328
    assert a["actuated"] == sum(
        x.old.actuated(row["truth_s"], row["mode"], row["site"]) for row in trials.values()
    )
    assert a["actuated"] < a["records"]
    x.old.check_controls(b["rows"])
    phases = Counter()
    counts = Counter()
    for row in b["rows"]:
        if row["group"] == "flat":
            continue
        key = row["case"], row["rep"]
        trial = trials[key]
        phases[key] += 1
        assert row["truth_s"] == trial["truth_s"]
        score = y.event_score(row["truth_s"], row["calls_s"])
        assert row["score"]["joint_clean"] == int(score["clean"] and trial["actuated"])
        counts.update(score)
    assert set(phases) == set(trials) and set(phases.values()) == {4}
    assert counts["events"] == 4 * a["events"]
    for k, v in counts.items():
        assert b["totals"]["simulated"][k] == v
    assert b["totals"]["simulated"]["actuated"] == 4 * a["actuated"]
