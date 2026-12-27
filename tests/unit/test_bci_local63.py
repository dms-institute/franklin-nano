import numpy as np
import pytest

from scripts.bci_duplex import local63 as x


def test_segment_solver():
    channel = x.s.c.ca.LightGatedChannel()
    lights = np.array([[0.0, 0.0, 2e5, 2e5, 0.0, 0.0], [1e5, 1e5, 0.0, 0.0, 0.0, 0.0]])
    field = np.array([[0.2, 0.8], [0.5, 0.5], [0.95, 0.05]])
    read = np.array([100.0, 500.0, 10.0])
    for f in (field, np.broadcast_to(field.mean(0), field.shape)):
        signal = f @ lights + read[:, None]
        direct = channel.open_fraction(np.repeat(signal, 64, axis=1), 1e-5 / 64)
        pooled = x.cr.pooled(channel, f, lights, read, 1e-5, 64)
        np.testing.assert_allclose(pooled, direct.mean(0), rtol=1e-11, atol=1e-14)
        assert np.all((pooled >= 0) & (pooled <= 1))


def test_uniform_matches_mean_field():
    channel = x.s.c.ca.LightGatedChannel()
    incident = np.array([[2.5e5] * 100, [0.0] * 100])
    field = np.array([[0.1, 0.9], [0.9, 0.1]])
    mean = field.mean(0, keepdims=True)
    pooled = x.cr.pooled(channel, field, incident, 0.0, 1e-5, 1)
    reference = x.cr.pooled(channel, mean, incident, 0.0, 1e-5, 1)
    np.testing.assert_allclose(reference, channel.open_fraction(mean @ incident, 1e-5)[0])
    assert pooled[-1] < reference[-1]


def test_optical_inversion():
    field = np.array([[[1.0, 0.1], [0.8, 0.2]], [[0.2, 0.8], [0.1, 1.0]]])
    incident = np.array([[0.0, 4.0], [3.0, 1.0]])
    np.testing.assert_allclose(x.cr.sources(field, field.mean(1) @ incident), incident, atol=1e-14)
    with pytest.raises(ValueError):
        x.cr.sources(np.ones_like(field), incident)
    with pytest.raises(ValueError):
        x.cr.sources(field, -incident)


def test_local_report():
    report = x.s.c.r.audit(x.r.root / "local63.json")
    assert not report["physical_validation"] and not report["physical_test_ready"]
    assert len(report["rows"]) == 41 and report["max_step_error_s"] < 1e-6
    shifts = []
    for row in report["rows"]:
        assert row["actuated"] == x.old.actuated(row["truth_s"], row["mode"], row["site"])
        assert np.shape(row["voltage_v"]) == (2, 1600)
        for a, b in zip(row["truth_s"], row["previous_s"], strict=True):
            if len(a) == len(b):
                shifts.extend(abs(t - u) for t, u in zip(a, b, strict=True))
    assert report["matched_events"] == len(shifts)
    assert report["shifts_over_25us"] == sum(d > 25e-6 for d in shifts)
