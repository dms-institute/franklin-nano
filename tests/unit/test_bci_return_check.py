"""Independent dummy-load observations and causal failure controls."""

import numpy as np
import pytest

from scripts.bci_duplex import return_check, temporal


@pytest.fixture(scope="module")
def cfg():
    return temporal.load()[0]


def test_return_integrity(cfg):
    t = cfg["tile"]
    x = t["background_e"] + t["leakage_e"] * np.array(
        [[1, 0.2], [0.2, 1], [1, 1], [0, 0], [1, np.nan], [1, 0.2]]
    )
    x[-1, 0] = t["well_e"]
    ok = return_check.confirmed(x, np.zeros(6, int), t)
    np.testing.assert_array_equal(ok, [True, False, False, False, False, False])
    with pytest.raises(ValueError):
        return_check.confirmed(x, np.full(6, 2), t)


def test_feedback_cannot_undo_first_error(cfg):
    t = cfg["tile"]
    x = t["background_e"] + t["leakage_e"] * np.tile([1.0, 0.2], (6, 1))
    y = x.copy()
    y[[0, 1, 3]] = y[[0, 1, 3], ::-1]
    x[1] = np.nan
    sent, trip = return_check.interlock(x, y, np.zeros(6, int), t, np.arange(6) > 0)
    np.testing.assert_array_equal(sent, [False, False, True, True, False, False])
    np.testing.assert_array_equal(trip, [False, False, False, True, False, False])


def test_return_faults(cfg):
    for mode in ("crossed", "lost", "duplicated"):
        assert return_check.screen(cfg, 123, mode, 512)["quiet"]["count"] == 512
    assert return_check.screen(cfg, 123, "stable", 512)["correct"]["count"] == 512
    assert return_check.screen(cfg, 123, "common", 512)["wrong_goal"]["count"] == 512
    late = return_check.screen(cfg, 123, "late", 512)
    assert late["first_alarm"] == 256
    assert late["wrong_goal"]["count"] == 1
    assert late["unmonitored_wrong"] == 256


def test_fixed_identity_independent_of_wiring(cfg):
    def run(mode, repeats=1):
        return return_check.screen(cfg, 123, mode, 512, tagged=True, repeats=repeats)

    assert run("common")["quiet"]["count"] == 512
    assert run("relabeled")["wrong_goal"]["count"] == 512
    assert run("late")["wrong_goal"]["count"] == 1
    assert run("stable")["correct"]["count"] == 512
    assert run("duplicated")["quiet"]["count"] == 512
    weak = run("weak", 32)
    assert weak["pilot_bins"] == 64 * 512
    assert weak["correct"]["count"] > 500
    assert weak["feedback_bins"] == 64 * weak["correct"]["count"]
    with pytest.raises(ValueError):
        run("stable", 0)
