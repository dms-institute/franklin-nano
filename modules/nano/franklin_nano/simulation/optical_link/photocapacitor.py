"""Idealized stimulation waveforms with an assumed coupled current density."""

from math import exp


def light_gate_current(time_ms, *, peak_current, sustained):
    """Drive from 2 to 6 ms with ideal capacitive or sustained coupling.

    The 0.05 ms decay is an illustrative time constant. The peak is the
    initial membrane-coupled current density in µA/cm². No optical power,
    particle geometry, or coupling efficiency is inferred from it.
    """
    on_ms, off_ms, decay_ms = 2.0, 6.0, 0.05
    if time_ms < on_ms:
        return 0.0
    if sustained:
        return peak_current if time_ms < off_ms else 0.0

    # The falling edge contributes the opposite transient. The total signed
    # charge from both edges integrates to zero over the full response.
    rising = exp(-(time_ms - on_ms) / decay_ms)
    falling = exp(-(time_ms - off_ms) / decay_ms) if time_ms >= off_ms else 0.0
    return peak_current * (rising - falling)
