"""External Mach-Zehnder readout with a single delayed feedback sample."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, h


@dataclass(frozen=True)
class Interferometer:
    # PMC10018726, Fig 6. Measured values applied as a static transfer proxy.
    half_wave_v: float = 8.6
    loss_db: float = 15.0
    extinction_db: float = 19.0
    wavelength_m: float = 1550e-9
    # Independent receiver hypotheses. No amplifier or lossless gain assumed.
    laser_w: float = 1e-9
    gate_s: float = 1e-5
    efficiency: float = 0.7
    read_noise_e: float = 5.0
    background_e: float = 20.0
    well_e: int = 5000

    def __post_init__(self):
        positive = (
            self.half_wave_v,
            self.extinction_db,
            self.wavelength_m,
            self.gate_s,
            self.laser_w,
            self.efficiency,
        )
        rest = (self.loss_db, self.read_noise_e, self.background_e)
        if (
            not np.isfinite(positive + rest).all()
            or min(positive) <= 0
            or min(rest) < 0
            or self.efficiency > 1
            or type(self.well_e) is not int
            or self.well_e <= 0
        ):
            raise ValueError("Invalid interferometer or receiver")

    @property
    def peak_e(self):
        return (
            self.laser_w
            * self.gate_s
            * self.wavelength_m
            / (h * c)
            * 10 ** (-self.loss_db / 10)
            * self.efficiency
        )

    @property
    def floor(self):
        return 10 ** (-self.extinction_db / 10)

    def transmission(self, voltage):
        """Relative to peak transmission. Zero bias is a null."""
        return (
            self.floor
            + (1 - self.floor) * np.sin(np.pi * np.asarray(voltage) / (2 * self.half_wave_v)) ** 2
        )

    def sequence(self, drive, rng, *, feedback=1.0, bias_v=0.0, gain=1.0, reset=False):
        """Run physical-voltage inputs, returning normalized detector observations.

        Each row starts empty. The same measured charge feeds both the linear
        readout and the next step. No input clipping or binary state decisions.
        """
        v = np.asarray(drive, dtype=float)
        if (
            v.ndim != 2
            or not v.size
            or not np.isfinite(v).all()
            or not np.isfinite([feedback, bias_v, gain]).all()
        ):
            raise ValueError("Expected finite records and transfer parameters")
        out = np.empty_like(v)
        state = np.zeros(len(v))
        peak = 0.0
        for j in range(v.shape[1]):
            volts = v[:, j] * gain + bias_v
            if not reset:
                volts = volts + feedback * self.half_wave_v * state
            peak = max(peak, float(abs(volts).max()))
            adc = rng.poisson(self.peak_e * self.transmission(volts) + self.background_e)
            if np.any(adc >= self.well_e):
                raise ValueError("Interferometer detector clipped")
            state = (
                (adc + rng.normal(0, self.read_noise_e, len(v)) - self.background_e) / self.peak_e
                - self.floor
            ) / (1 - self.floor)
            out[:, j] = state
        return out, peak
