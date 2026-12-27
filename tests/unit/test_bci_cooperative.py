"""Conservation and controls for the synthetic cooperative bank."""

from dataclasses import replace

import numpy as np
import pytest
from franklin_nano.simulation.optical_link.duplex import Tile
from franklin_nano.simulation.optical_link.optical_memory import OpticalBank

from scripts.bci_duplex.cooperative import responses
from scripts.bci_duplex.learning import episode

BANK = OpticalBank(3200, 100e-6, 0.0, 0.6, 1e5, 0.6)
BUDGET = dict(memory_input_per_bin=2865.0, detection_fraction=0.076, image_fractions=[0.957])


@pytest.mark.parametrize(
    "settings",
    [
        dict(pair_rate_s_inv=-1),
        dict(pair_yield=1.1),
        dict(pair_yield=np.nan),
        dict(pair_rate_s_inv=np.inf),
    ],
)
def test_invalid_pair_parameters(settings):
    with pytest.raises(ValueError):
        replace(BANK, **settings)


def test_pair_debits_two_excitations():
    light = np.full((2, 12, 2), 500.0)
    light[1, :, 0] *= 0.2
    result = replace(BANK, radiative_yield=1.0, pair_yield=1.0).propagate(light, 1e-5)
    pairs = result["paired"].sum(1)
    assert np.all(pairs > 0)
    assert np.all(result["lost"] >= pairs)
    np.testing.assert_allclose(
        light.sum((1, 2)),
        result["stored"].sum(1) + result["emitted"].sum((1, 2)) + pairs + result["lost"],
    )
    dark = replace(BANK, radiative_yield=1.0, pair_yield=0.0).propagate(light, 1e-5)
    np.testing.assert_allclose(dark["lost"] - result["lost"], pairs)
    np.testing.assert_allclose(dark["stored"], result["stored"])


def test_pair_channel_requires_temporal_overlap():
    signal, error = responses(BANK, BUDGET)
    assert error < 1e-8
    assert not signal[:3, 32:].any()
    assert signal[3, 32:].sum() > 0
    reset, _ = responses(BANK, BUDGET, reset=True)
    assert not reset[:, 32:].any()
    fine, _ = responses(BANK, BUDGET, substeps=32)
    assert np.linalg.norm(signal - fine) < 0.001 * np.linalg.norm(fine)
    context, _ = responses(BANK, BUDGET, history=True)
    np.testing.assert_allclose(context[0], signal)
    assert context[3, 0].sum() > 0


def test_linear_readout_and_reset_control():
    tile = Tile(side=10, reporters_per_unit=2000)

    def accuracy(reset):
        signal, _ = responses(BANK, BUDGET, reset=reset)
        return np.mean([episode(signal, tile, i, integrate=True)[0] for i in range(4)])

    assert accuracy(False) > 0.85
    assert 0.43 < accuracy(True) < 0.57
