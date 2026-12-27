"""Screen a local passive switch and account for receiver energy at equal inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.photoswitch import PhotoSwitch, late_ceiling
from scipy.constants import c, h

from . import library
from .photonic import MZM
from .shared import OUTPUT, classify


def compare_energy(row):
    """Alternative load models, excluding static circuit and conversion losses."""
    v2 = row["mean_square_drive_v2"]
    return dict(
        read_intercepted_j=row["read_j_per_two_site_block"],
        carrier_j=row["carrier_j"],
        hypothetical_capacitive_j={str(cap): v2 * cap for cap in (1e-15, 1e-13, 1e-12)},
        hypothetical_50ohm_j=v2 * MZM.gate_s / 50,
        detector_and_driver_measured_j=None,
        digital_measured_j=None,
    )


def passive_trial(photons, detect, tile, switch, seed, *, reset=False):
    """Separate delayed task. Reference and switch each receive half the pulse."""
    rng = np.random.default_rng(seed)
    codes = np.concatenate([rng.permutation(np.arange(1024) % 4) for _ in range(5)])
    y = (codes == 1) | (codes == 2)
    pairs = np.column_stack([codes // 2, codes % 2]) * photons
    emit = switch.collect(pairs * 0.5, rng, detection=detect, reset=reset)
    direct = rng.poisson(pairs * 0.5 * detect)
    # Two 60 us gates per channel with six bins of background each.
    x = np.column_stack((direct.sum(1), emit.sum(1)))
    x += rng.poisson(12 * tile["background_e"], x.shape)
    if (x >= tile["well_e"]).any():
        raise ValueError("Readout clipped")
    x += rng.normal(0, tile["read_noise_e"], x.shape)
    hits = classify(x, y[:1024], 1024) == y[1024:]
    return float(hits.mean())


def screen(seed=63001):
    sources = {k: OUTPUT.with_name(k + ".json").read_bytes() for k in ("photonic", "reuse_heldout")}
    prev, held = [json.loads(v) for v in sources.values()]
    budget = prev["budget"]
    photons = 6 * budget["memory_input_per_bin"] / 2
    detect = budget["detection_fraction"] * budget["image_fractions"][0]
    q = 6.9e-6
    # Treat the whole two-site resting emission as if collected, wavelength
    # converted without loss and brought to a single diffraction-limited spot.
    area = (592e-9) ** 2 / (np.pi * prev["scope_na"] ** 2)
    irradiance = 2 * budget["emitted_per_bin"] * h * c / (536e-9 * library.DT * area)
    r = dict(
        seed=seed,
        physical_validation=False,
        input_sha256={k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
        gold=dict(
            diameter_m=80e-9,
            control_m=592e-9,
            signal_m=536e-9,
            optimistic_irradiance_w_m2=irradiance,
            weak_regime_boundary_w_m2=5e8,
            shortfall=5e8 / irradiance,
        ),
        molecule=dict(
            pulse_photons=photons,
            off_yield=q,
            late_ceiling=late_ceiling(photons, q),
            effective_yield_needed_for_90pct=np.log(5) / photons,
        ),
        energy={k: compare_energy(v) for k, v in held["runs"].items()},
        sweep=[],
    )
    for qoff in (q, 0.001, 0.01, 0.1):
        for count in (1, 10, 100, 400):
            model = PhotoSwitch(qoff, 0.65, 1.0, count)
            row = dict(dark_yield=qoff, centers=count)
            for mode in ("memory", "reset"):
                vals = [
                    passive_trial(
                        photons, detect, prev["tile"], model, seed + i, reset=mode == "reset"
                    )
                    for i in range(4)
                ]
                row[mode] = dict(seeds=vals, mean=float(np.mean(vals)))
            r["sweep"].append(row)
    return r


if __name__ == "__main__":
    r = screen()
    r["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUTPUT.with_name("limits.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["gold"], r["molecule"], r["energy"]["0.65"])
    print(max(r["sweep"], key=lambda s: s["memory"]["mean"]))
