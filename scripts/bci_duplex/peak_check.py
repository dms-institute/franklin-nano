"""Check clocked timing recovery under an explicit peak-power and gate-duration trade."""

from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import gated, timing

from . import parallel_read, storage, temporal


def screen(
    cfg,
    profiles,
    seed,
    peak,
    *,
    n=1024,
    drift=0.0,
    start=-10,
    duration=20,
    reference_bins=0,
    continuous=False,
    residual=0.0,
    track=False,
    buffered=False,
):
    """Replay 32 simultaneous ports in a fixed gate at up to the reference per-site level."""
    if not 0 < peak <= 16:
        raise ValueError("Exceeded the reference per-site illumination")
    if duration not in (20, 40, 80):
        raise ValueError("Unsupported read duration")
    factor = 80 // duration
    bins = start + np.arange(duration)[None, :] - np.arange(-10, 11)[:, None]
    rows = np.searchsorted(profiles[:, 0], bins)
    if not np.array_equal(profiles[rows, 0], bins):
        raise ValueError("Incomplete shutter profile")
    waves = 1 + profiles[rows, 2:].transpose(2, 0, 1)
    b = cfg["budget"].copy()
    # direct() already accounts for a higher peak on shortening the gate.
    for key in ("emitted_per_bin", "read_power_intercepted_w"):
        b[key] *= peak / factor
    r = parallel_read.direct(
        dict(cfg, budget=b),
        waves,
        seed,
        32,
        0.8,
        n=n,
        drift=drift,
        start_bin=start,
        peak_factor=factor,
        reference_bins=reference_bins,
        continuous=continuous,
        residual=residual,
        track=track,
        buffered=buffered,
    )
    r["duration_s"] = duration * storage.DT
    r["total_peak_w"] = 2 * cfg["budget"]["read_power_intercepted_w"] * peak
    r["total_peak_relative_to_pair"] = peak
    r["all_timing_pass"] = r["all_with_timing"]["lower"] >= 0.95
    return r


if __name__ == "__main__":
    cfg, _, files = temporal.load()
    profiles = np.loadtxt(files[1], delimiter=",", skiprows=1)
    cases = []
    for i, (peak, drift) in enumerate([(4, 0.0), (8, 0.0), (12, 0.0), (16, 0.0), (16, 0.02)]):
        r = screen(cfg, profiles, 123000 + i, peak, drift=drift)
        print(
            peak,
            drift,
            r["all_flags"]["count"],
            r["all_with_timing"]["count"],
            r["timed_given_active"]["rate"],
            flush=True,
        )
        cases.append(r)
    validation = []
    for seed in (124000, 124100, 124200):
        for duration in (40, 80):
            r = screen(
                cfg,
                profiles,
                seed + duration,
                16,
                drift=0.02,
                start=-20,
                duration=duration,
                reference_bins=2048,
            )
            print(
                seed,
                duration,
                r["all_with_timing"]["count"],
                r["all_with_timing"]["lower"],
                flush=True,
            )
            validation.append(r)
    robustness = []
    for seed in (125000, 125100, 125200):
        for residual in (0.0, 0.0025, 0.005, 0.01, 0.02):
            r = screen(
                cfg,
                profiles,
                seed,
                16,
                drift=0.02,
                start=-20,
                duration=40,
                reference_bins=2048,
                continuous=True,
                residual=residual,
            )
            robustness.append(r)
            print(
                seed, residual, r["all_with_timing"]["count"], r["all_flags"]["count"], flush=True
            )
    tracking = []
    for seed in (127000, 127100, 127200):
        for residual in (0.0, 0.01, 0.02):
            for track, buffered in ((False, False), (True, False), (True, True)):
                r = screen(
                    cfg,
                    profiles,
                    seed,
                    16,
                    drift=0.02,
                    start=-20,
                    duration=40,
                    reference_bins=2048,
                    continuous=True,
                    residual=residual,
                    track=track,
                    buffered=buffered,
                )
                tracking.append(r)
                print(
                    seed,
                    residual,
                    track,
                    buffered,
                    r["all_with_timing"]["count"],
                    r["first_block_correct"],
                    flush=True,
                )
    temporal.save(
        "peak_check",
        dict(
            candidate="12-peak",
            cases=cases,
            validation=validation,
            robustness=robustness,
            tracking=tracking,
        ),
        [
            *files,
            Path(__file__),
            *[Path(m.__file__) for m in (parallel_read, storage, temporal, gated, timing)],
        ],
    )
