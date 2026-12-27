"""Candidate 12. Simultaneous event flags and timing with a fixed total budget."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import gated, timing

from . import storage, temporal

DT = storage.DT
WIDTH = storage.WRITE


def interpolate(waves, shape_id, index):
    """Sub-bin linear interpolation of the held-out responses only."""
    x = np.asarray(index, float)
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 20)):
        raise ValueError("Arrival outside the timing window")
    left = np.floor(x).astype(int)
    frac = (x - left)[..., None]
    return (
        waves[4:][shape_id, left] * (1 - frac)
        + waves[4:][shape_id, np.minimum(left + 1, 20)] * frac
    )


def direct(
    cfg,
    waves,
    seed,
    sites,
    share,
    *,
    n=1024,
    drift=0.0,
    spill_multiplier=1.0,
    flat=False,
    start_bin=-20,
    peak_factor=1,
    reference_bins=0,
    continuous=False,
    residual=0.0,
    track=False,
    buffered=False,
):
    """A common 800 us shutter for all ports. Independent labels, shape and jitter per site."""
    if type(sites) is not int or sites < 2 or not 0 < share <= 1 or not 0 <= drift < 1 or n < 1:
        raise ValueError("Check number of ports, photon allocation and gain")
    b, t = cfg["budget"], cfg["tile"]
    own, spill = b["image_fractions"]
    # Move light from the main image into the neighbors. Never create flux.
    moved = spill * (spill_multiplier - 1)
    if peak_factor not in (1, 2, 4) or waves.shape[-1] != WIDTH // peak_factor:
        raise ValueError("Check illuminated duration against peak read factor")
    per_site = b["emitted_per_bin"] * share * 2 * peak_factor / sites
    rng = np.random.default_rng(seed)
    response = per_site * b["detection_fraction"]
    bg = t["background_e"]
    ref = waves[:4].mean(axis=0) - 1
    expected = response * own * ref
    # Use a common variance across templates so shifts have comparable residuals.
    weights = 1 / (
        bg + response * (own + spill) + t["read_noise_e"] ** 2 + np.maximum(expected.mean(0), 0)
    )
    # For each shifted shape, compare its residual to the resting hypothesis.
    linear = 2 * weights * expected
    penalty = (weights * expected**2).sum(1)
    baseline = bg + gated.mix_line(np.full((1, sites), response), own, spill)[0]
    gain = 1 + drift * np.where(np.arange(sites) % 2 == 0, 1.0, -1.0)
    if type(reference_bins) is not int or reference_bins < 0:
        raise ValueError("Invalid calibration duration")
    calibration = np.ones(sites)
    if reference_bins:
        # Use the all-rest array, independently measured after the gain shift.
        ref_rng = np.random.default_rng([seed, 91])
        ref_counts = ref_rng.poisson(baseline, (reference_bins, sites))
        if np.max(ref_counts) >= t["well_e"]:
            raise ValueError("Clipped reference")
        calibration = (
            gain
            * (ref_counts + ref_rng.normal(0, t["read_noise_e"], ref_counts.shape)).mean(0)
            / baseline
        )
        if not np.isfinite(calibration).all() or np.any(calibration <= 0):
            raise ValueError("Missing gain calibration")
    if not 0 <= residual < 1:
        raise ValueError("Invalid post-calibration gain shift")
    gain *= 1 + residual * np.where(np.arange(sites) % 2 == 0, 1.0, -1.0)
    if buffered and not track:
        raise ValueError("Buffered correction requires gain tracking")
    quiet_sum = np.zeros(sites)
    quiet_bins = np.zeros(sites)
    all_scores = []
    for start in range(0, n, 32):
        k = min(32, n - start)
        shape = (k, sites)
        y = rng.integers(0, 2, shape).astype(bool)
        if continuous:
            index = rng.uniform(0, 20, shape)
            profile = interpolate(waves, rng.integers(0, 4, shape), index)
        else:
            index = rng.integers(0, 21, shape)
            profile = waves[4:][rng.integers(0, 4, shape), index]
        flux = response * (1 + (profile - 1) * (y[:, :, None] & (not flat)))
        signal = bg + gated.mix_line(flux, own - moved, spill + moved)
        adc = rng.poisson(signal)
        clip = (adc >= t["well_e"]).any((1, 2))
        observed = (
            np.minimum(adc, t["well_e"]) + rng.normal(0, t["read_noise_e"], adc.shape)
        ) * gain[:, None]
        normalized = observed / calibration[:, None]
        fit = (normalized - baseline[:, None]) @ linear.T - penalty
        peak = fit.argmax(2)
        flags = fit.max(2) > 0
        # The causal mode applies each estimate to the next block only.
        if track:
            quiet = ~flags & ~clip[:, None]
            quiet_sum = 0.75 * quiet_sum + (quiet * observed.sum(2)).sum(0)
            quiet_bins = 0.75 * quiet_bins + quiet.sum(0) * observed.shape[2]
            np.divide(quiet_sum, quiet_bins * baseline, out=calibration, where=quiet_bins >= 200)
            if buffered:
                # An explicit batch delay permits one more fit using the updated gain.
                corrected = observed / calibration[:, None]
                fit = (corrected - baseline[:, None]) @ linear.T - penalty
                peak = fit.argmax(2)
                flags = fit.max(2) > 0
        all_scores.append((y, flags, index, peak, clip))
    y, flags, index, peak, clip = (np.concatenate(v) for v in zip(*all_scores, strict=True))
    success = (y == flags) & ~clip[:, None]
    accurate = success & (~y | (abs(peak - index) * DT <= 25e-6))

    def rate(mask):
        return timing.interval(int(mask.sum()), mask.size)

    return dict(
        seed=seed,
        sites=sites,
        share=share,
        drift=drift,
        continuous=continuous,
        residual=residual,
        track=track,
        buffered=buffered,
        first_block_correct=int(accurate[:32].all(1).sum()),
        spill_multiplier=spill_multiplier,
        flat=flat,
        start_bin=start_bin,
        peak_factor=peak_factor,
        per_site_rest_photons_per_bin=per_site,
        reference_bins=reference_bins,
        max_relative_gain_error=float(np.max(abs(gain / calibration - 1))),
        reference_intercepted_j=2
        * reference_bins
        * DT
        * b["read_power_intercepted_w"]
        * peak_factor,
        read_energy_j=2 * WIDTH * DT * b["read_power_intercepted_w"],
        active_flags=rate(success[y]),
        silent_errors=rate(flags[~y]),
        all_flags=rate(success.all(1)),
        all_with_timing=rate(accurate.all(1)),
        timed_given_active=rate(accurate[y]),
        clipped=int(clip.sum()),
    )


def run():
    cfg, waves, files = temporal.load()
    profiles = np.loadtxt(files[1], delimiter=",", skiprows=1)
    results = {}
    designs = [
        ("pair", 2, 0.8, {}),
        ("eight", 8, 0.8, {}),
        ("array", 32, 0.8, {}),
        ("tap_equivalent", 32, 0.2, {}),
        ("gain", 32, 0.8, dict(drift=0.02)),
        ("spill", 32, 0.8, dict(spill_multiplier=8)),
        ("null", 32, 0.8, dict(flat=True)),
        ("late_start", 2, 0.8, dict(start_bin=0)),
        ("short", 32, 0.8, dict(peak_factor=2)),
        ("shortest", 32, 0.8, dict(peak_factor=4, start_bin=-10)),
    ]
    for i, (key, sites, share, settings) in enumerate(designs):
        offset = settings.get("start_bin", -20)
        width = WIDTH // settings.get("peak_factor", 1)
        bins = offset + np.arange(width)[None, :] - np.arange(-10, 11)[:, None]
        slots = 1 + profiles[np.searchsorted(profiles[:, 0], bins), 2:].transpose(2, 0, 1)
        row = direct(cfg, slots, 122000 + i, sites, share, **settings)
        results[key] = row
        print(key, row["all_flags"]["count"], row["timed_given_active"]["rate"], flush=True)
    temporal.save(
        "parallel_read",
        dict(candidate="12", cases=results, write_s=WIDTH * DT, dt_s=DT),
        [*files, Path(__file__), *[Path(m.__file__) for m in (storage, temporal, gated, timing)]],
    )


if __name__ == "__main__":
    run()
