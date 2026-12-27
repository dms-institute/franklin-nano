"""Matched randomized records and a blind decoder for the duplex optical bench."""

import numpy as np
from franklin_nano.simulation.optical_link.timing import capture, grade

from .library import BLOCK, DELAY, DT, GAINS, OFF, ON, PROBES, SAMPLES

CHANNELS = ("blank", "single", "pair", "actuated", "dual", "matched")
AXIS = DT * np.arange(SAMPLES)


def schedule(library, name, n, seed, *, testing, gap_s=DELAY, first_site=None):
    """Generate all electrical conditions before drawing detector noise."""
    if name not in CHANNELS or n < 1 or not 0 < gap_s < 0.001:
        raise ValueError("Invalid trial")
    condition = CHANNELS.index(name)
    rng = np.random.default_rng([seed, condition, 1])
    probes = PROBES[5:] if testing else PROBES[1:5]
    codes = np.zeros((n, 2), dtype=int)
    delay = np.zeros_like(codes, dtype=float)
    shifts = rng.uniform(0.001, BLOCK - 0.033, size=n)
    # Balance left and right even for small trials. Time is continuous.
    swap = rng.permutation(np.arange(n) % 2).astype(bool)
    if first_site is not None:
        chosen = np.asarray(first_site)
        if chosen.shape != (n,) or not np.isin(chosen, [0, 1]).all():
            raise ValueError("Expected one binary site per record")
        swap = chosen.astype(bool)
    if name in ("pair", "single"):
        for site in range(2 if name == "pair" else 1):
            pick = rng.choice(probes, n)
            codes[:, site] = [library.index(("probe", k)) for k in pick]
            delay[:, site] = 0.004 + site * gap_s - library.crossings_s[codes[:, site]]
    elif name in ("actuated", "dual", "matched"):
        roles = ("target", "neighbor") if name == "actuated" else ("first", "second")
        for site, role in enumerate(roles):
            g = rng.choice(GAINS, n) if name != "matched" else np.ones(n)
            codes[:, site] = [library.index((role, k)) for k in g]
    if name == "dual" and library.pair_clock is not None:
        for row in codes:
            a, b = (library.names[k][1] for k in row)
            row[:] = [library.index((role, a, b)) for role in ("first", "second")]
    codes[swap] = codes[swap, ::-1]
    delay[swap] = delay[swap, ::-1]
    origins = shifts[:, None] + delay
    truth = origins + library.crossings_s[codes]
    return codes, origins, shifts, swap, truth


def run_condition(
    library,
    optical,
    reader,
    bench,
    tile,
    budget,
    name,
    command,
    n,
    seed,
    *,
    testing=True,
    gap_s=DELAY,
    live_fraction=1.0,
    reference_scale=1.0,
    batch=12,
    keep_example=False,
    observe=None,
    observe_counts=None,
    correction=1.0,
    first_site=None,
):
    """Pair and single are independent probes. Only the last three use the actuator."""
    if name in ("actuated", "dual", "matched") and not command:
        raise ValueError("Actuator trials require the light command")
    codes, origins, shifts, swap, truth = schedule(
        library, name, n, seed, testing=testing, gap_s=gap_s, first_site=first_site
    )
    rng = np.random.default_rng([seed, CHANNELS.index(name), 2, int(command)])
    artifacts = np.random.default_rng([seed, CHANNELS.index(name), 3])
    predicted = np.full_like(truth, np.nan)
    clipped = np.zeros(n, dtype=bool)
    same, cross = budget["direct_e"]
    overlap = np.array([[same, cross], [cross, same]])
    survival = np.exp(
        -bench.values["reporter_bleach_yield"] * budget["absorptions_per_reporter_s"] * AXIS
    )
    extra = bench.device.excitation_rate(
        bench.device.pulse_irradiance_w_m2,
        bench.values["reporter_pulse_cross_section_m2"],
        bench.values["pulse_wavelength_m"],
    )
    relative_extra = extra / budget["absorptions_per_reporter_s"]
    example = {}
    for i in range(0, n, batch):
        stop = min(i + batch, n)
        sl = slice(i, stop)
        shape = (stop - i, 2, SAMPLES)
        # Every channel has its own event time, strength, and finite exposure.
        curves = np.zeros(shape)
        for row, offsets, keys in zip(curves, origins[sl], codes[sl], strict=True):
            for site, k in enumerate(keys):
                if k:
                    row[site] = np.interp(
                        AXIS - offsets[site], library.time_s, optical[k], left=0.0, right=0.0
                    )
        illumination = np.zeros(shape)
        if command:
            # Two independently projected gates for dual actuation. The passive
            # probe comparison sees one contemporaneous command artifact.
            gate = AXIS[None, :] - shifts[sl, None]
            primary = ((gate >= ON) & (gate < OFF)).astype(float)
            secondary = np.zeros_like(primary)
            if name in ("dual", "matched"):
                gap = library.command_gap_s
                if name == "dual" and library.pair_clock is not None:
                    gap = np.array(
                        [library.pair_clock[library.names[k][1:]] for k in codes[sl, 0]]
                    )[:, None]
                secondary = ((gate >= ON + gap) & (gate < OFF + gap)).astype(float)
            spill = budget["command_neighbor_ratio"]
            illumination[:, 0] = primary + spill * secondary
            illumination[:, 1] = secondary + spill * primary
            flip = swap[sl]
            illumination[flip] = illumination[flip, ::-1]
        # This is a weak additional optical pump, not a second voltage curve.
        source = (1 + curves) * survival * live_fraction * (1 + relative_extra * illumination)
        signal = overlap @ source
        leakage = tile.leakage_e * illumination * artifacts.uniform(0.8, 1.2, (stop - i, 2, 1))
        data, clipped[sl] = capture(
            signal, leakage, tile, rng, reference_scale=reference_scale, correction=correction
        )
        predicted[sl] = reader.decode(data)
        if observe_counts is not None:
            # Reuse the same measured samples. No latent signal or labels.
            observe_counts(data, shifts[sl])
        if observe is not None:
            # Expose only the source, background and experimental clock.
            # Never pass the membrane crossing times or waveform identifiers.
            observe(source, leakage, shifts[sl])
        if keep_example and not i:
            example = dict(
                corrected_counts_e=data[0].copy(),
                truth_s=truth[0].copy(),
                prediction_s=predicted[0].copy(),
                expected_signal_e=signal[0].copy(),
                expected_leakage_e=leakage[0].copy(),
                shifted_start_s=origins[0].copy(),
                time_s=AXIS.copy(),
                waveform_id=codes[0].copy(),
            )
    stats = grade(truth, predicted, clipped)
    if stats["silent_site_blocks"]:
        stats["false_per_silent_site_s"] = stats["silent_false_calls"] / (
            stats["silent_site_blocks"] * BLOCK
        )
    if name in ("dual", "matched"):
        sign = np.where(swap, -1.0, 1.0)
        true_gap = sign * (truth[:, 1] - truth[:, 0])
        stats["electrical_gap_s_p05_p50_p95"] = np.quantile(true_gap, [0.05, 0.5, 0.95]).tolist()
        stats["electrical_order_reversals"] = int((true_gap <= 0).sum())
        stats["electrical_gap_within_25us"] = int((abs(true_gap - DELAY) <= 25e-6).sum())
    if name == "actuated":
        target = truth[np.arange(n), swap.astype(int)]
        stats["latency_s_from_on_p05_p50_p95"] = np.quantile(
            target - shifts - ON, [0.05, 0.5, 0.95]
        ).tolist()
        stats["latency_s_from_off_p05_p50_p95"] = np.quantile(
            target - shifts - OFF, [0.05, 0.5, 0.95]
        ).tolist()
    records = dict(
        truth_s=truth,
        prediction_s=predicted,
        clipped=clipped,
        codes=codes,
        origins_s=origins,
        command_origin_s=shifts,
        first_site=swap.astype(int),
    )
    return stats, records, example
