"""Electrical traces and their independent ground truth, in SI at the interface."""

from dataclasses import dataclass, replace

import numpy as np
from franklin_bio.neuron import membrane_batch, upstroke_times
from franklin_nano.simulation.optical_link.duplex import contrast
from franklin_nano.simulation.optical_link.timing import Reader
from scipy.ndimage import uniform_filter1d

DT = 10e-6
BLOCK = 0.1
SAMPLES = round(BLOCK / DT)
DELAY = 50e-6
ON, OFF = 0.002, 0.006
PROBES = (20.0, 18.0, 19.0, 21.0, 22.0, 17.5, 18.5, 21.5, 22.5)
GAINS = (0.9, 0.95, 1.0, 1.05, 1.1)


@dataclass
class Catalog:
    time_s: np.ndarray
    voltage_v: np.ndarray
    names: list
    crossings_s: np.ndarray
    command_gap_s: float = DELAY
    pair_clock: dict | None = None

    def index(self, name):
        return self.names.index(name)

    def spikes(self, name):
        return self.crossings_s[self.index(name)]

    def observations(self, bench, tile, budget):
        """Run transduction at Bio cadence, then integrate each centered exposure."""
        step = self.time_s[1]
        if not np.isclose(tile.exposure_s, DT):
            raise ValueError("This screen requires 10 µs samples")
        width = round(DT / step)
        if width % 2 == 0 or not np.isclose(width * step, DT):
            raise ValueError("Integrate an odd number of Bio samples per detector bin")
        d = contrast(self.voltage_v, bench.device, replace(tile, exposure_s=step))
        y = uniform_filter1d(d, width, axis=-1, mode="nearest")
        k = self.index(("probe", PROBES[0]))
        before, after = 45, 150
        samples = self.crossings_s[k] + np.arange(-before, after) * DT
        template = np.interp(samples, self.time_s, y[k])
        reader = Reader(
            template, before, tuple(budget["direct_e"]), DT, tile.background_e, tile.read_noise_e
        )
        return y, reader


def build(
    bench,
    tile,
    *,
    step_us=2.0,
    gains=GAINS,
    probes=PROBES,
    paired=True,
    command_gap_s=DELAY,
    capacity_scale=1.0,
    pair_clock=None,
):
    """Use one physical response law for both optical commands and their spill.

    Electrical calibration probes are independent of the actuator. Their
    amplitude labels identify the existing Bio reference waveforms only.
    """
    if not 0 <= command_gap_s < OFF - ON or capacity_scale <= 0:
        raise ValueError("Check model time scales")
    diameter = bench.values["particle_diameter_m"]
    device = replace(
        bench.device, actuator_capacitance_f=bench.device.actuator_capacitance_f * capacity_scale
    )
    main, spill = tile.beam() * tile.actuator_fraction * tile.units
    # Coefficients multiply Bio calibration waveform or either optical command.
    vectors = {("blank",): (0.0, 0.0, 0.0)}
    for probe in probes:
        vectors["probe", probe] = (probe, 0.0, 0.0)
    for gain in gains:
        vectors["target", gain] = (0.0, main * gain, 0.0)
        vectors["neighbor", gain] = (0.0, spill * gain, 0.0)
        if paired:
            vectors["first", gain] = (0.0, main * gain, spill * gain)
            vectors["second", gain] = (0.0, spill * gain, main * gain)
    # An optional pair-specific clock also shifts spill on the other site.
    # Negative offsets are permitted when the slower site must be driven first.
    if pair_clock is not None:
        if (
            not paired
            or set(pair_clock) != {(a, b) for a in gains for b in gains}
            or any(not abs(d) < 0.001 for d in pair_clock.values())
        ):
            raise ValueError("Incomplete or out-of-range dual clock")
        for a, b in pair_clock:
            vectors["first", a, b] = (0.0, main * a, spill * a)
            vectors["second", a, b] = (0.0, spill * b, main * b)
    pulse, s1, s2 = np.array(list(vectors.values())).T
    gap = command_gap_s * 1000

    deltas = np.array([1000 * pair_clock[key[1:]] if len(key) == 3 else gap for key in vectors])
    unique, index = np.unique(deltas, return_inverse=True)

    def current(t):
        def edge(delta):
            return device.current_density(t, diameter_m=diameter, on_ms=2 + delta, off_ms=6 + delta)

        return (
            pulse * (2 <= t < 3)
            + s1 * edge(0.0)
            + s2 * np.array([edge(delta) for delta in unique])[index]
        )

    edges = sorted({2.0, 3.0, 6.0, *(2.0 + unique), *(6.0 + unique)})
    ms, mv = membrane_batch(
        current, len(vectors), duration_ms=32.0, sample_us=step_us, edge_ms=edges, max_step_ms=0.125
    )
    crossings = [upstroke_times(ms, v) for v in mv]
    if any(len(a) > 1 for a in crossings):
        raise ValueError("Multiple events outside this one-event screen")
    first = np.array([a[0] if len(a) else np.nan for a in crossings])
    if not np.isfinite(first[1 : 1 + len(probes)]).all():
        raise ValueError("A reference probe failed to produce a single event")
    return Catalog(ms * 1e-3, mv * 1e-3, list(vectors), first * 1e-3, command_gap_s, pair_clock)


def actuation_report(catalog, gains=GAINS):
    """Deterministic cases, not independent statistical replicates."""
    rows = []
    for g in gains:
        row = {"relative_gain": g}
        for role in ("target", "neighbor", "first", "second"):
            name = (role, g)
            if name not in catalog.names:
                continue
            t = catalog.spikes(name)
            row[role + "_s"] = float(t) if np.isfinite(t) else None
            v = catalog.voltage_v[catalog.index(name)]
            row[role + "_range_v"] = [float(v.min()), float(v.max())]
        rows.append(row)
    return rows
