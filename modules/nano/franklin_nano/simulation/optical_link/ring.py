"""Clocked external optoelectronic reservoir with a fixed cyclic feedback path."""

from dataclasses import dataclass, field

import numpy as np

from .interferometer import Interferometer


@dataclass(frozen=True)
class OpticalRing:
    """Each node sees a masked input and one previously measured neighbor.

    Feedback is held electronically between clock ticks. There is no access
    to the optical transfer before noisy detection. Nodes can be time
    multiplexed with a double buffer, without same-tick propagation.
    """

    nodes: int = 32
    mask_seed: int = 91001
    feedback: float = 0.86
    device: Interferometer = field(default_factory=Interferometer)

    def __post_init__(self):
        if type(self.nodes) is not int or self.nodes < 2 or not np.isfinite(self.feedback):
            raise ValueError("Invalid ring size or feedback")
        if type(self.mask_seed) is not int or self.mask_seed < 0:
            raise ValueError("Invalid mask seed")

    def observe(self, inputs, rng, *, retention=1.0, gain=1.0, bias_v=0.0):
        """Return final detector features only and peak drive for a batch of episodes."""
        x = np.asarray(inputs, dtype=float)
        if (
            x.ndim != 2
            or not x.size
            or not np.isfinite(x).all()
            or np.max(abs(x)) > 1
            or not 0 <= retention <= 1
            or gain <= 0
            or not np.isfinite([gain, bias_v]).all()
        ):
            raise ValueError("Expected bounded input records and finite transfer settings")
        design = np.random.default_rng(self.mask_seed)
        bias = design.uniform(-0.5, 0.5, self.nodes)
        weight = design.uniform(-0.55, 0.55, self.nodes)
        state = np.zeros((len(x), self.nodes))
        peak = 0.0
        m = self.device
        for tick in x.T:
            drive = (
                bias
                + tick[:, None] * weight
                + self.feedback * retention * np.roll(state, 1, axis=1)
            )
            measured, v = m.sequence(
                (m.half_wave_v * drive).reshape(-1, 1), rng, reset=True, gain=gain, bias_v=bias_v
            )
            peak = max(peak, v)
            state = measured.reshape(state.shape) - 0.5
        return state, peak
