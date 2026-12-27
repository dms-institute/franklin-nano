"""Conditional equal-electrode loads for an inert optical particle."""

import numpy as np

from ...core.system import Geometry, NanoSystem
from ..continuum import transport
from . import rc_trace


def interface(medium, conditions, area_m2, length_m, frequency_hz):
    """Extract series capacitance from Nano's continuum impedance at a given frequency."""
    if (
        not np.isfinite([area_m2, length_m, frequency_hz]).all()
        or min(area_m2, length_m, frequency_hz) <= 0
    ):
        raise ValueError("Invalid interface geometry or frequency")
    side = np.sqrt(area_m2)
    system = NanoSystem(
        "equivalent planar interfaces",
        Geometry((length_m, side, side)),
        medium,
        [],
        conditions=conditions,
    )
    _, screening = transport.ionic_conductivity(system)
    impedance, _ = transport.impedance_spectrum(system, np.array([frequency_hz]))
    capacitance = -1 / (2 * np.pi * frequency_hz * impedance[0].imag)
    if not np.isfinite(capacitance) or capacitance <= 0:
        raise ValueError("Invalid capacitive reactance")
    return dict(
        electrode_area_m2=area_m2,
        screening_length_m=screening,
        series_capacitance_f=float(capacitance),
    )


def edges(power_w, responsivity, resistance, capacitance, dt, pulse_bins, gate_bins):
    """Evaluate both finite windows for each particle before summation."""
    power = np.asarray(power_w, float)
    if (
        power.ndim != 1
        or not power.size
        or not np.isfinite(power).all()
        or (power < 0).any()
        or not np.isfinite([responsivity, resistance, capacitance, dt]).all()
        or min(resistance, capacitance, dt) <= 0
        or type(pulse_bins) is not int
        or type(gate_bins) is not int
        or not 0 < gate_bins <= pulse_bins
    ):
        raise ValueError("Invalid pulse or load")
    waveform = np.arange(pulse_bins + gate_bins) < pulse_bins
    _, charge = rc_trace.trace(
        power[:, None] * responsivity * waveform, dt, resistance * capacitance
    )
    return np.column_stack((charge[:, :gate_bins].sum(1), charge[:, pulse_bins:].sum(1)))
