"""Candidate 07. Isolate passive memory from its own optical readout."""

import hashlib
import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link.late_probe import (
    LateProbe,
    cross_section_m2,
    poisson_peak,
)
from franklin_nano.simulation.optical_link.photoswitch import late_ceiling

ROOT = Path("runs/bci_duplex")
# Table 1, DOI 10.1002/anie.201607940. Peak extinction, off yield, uncertainty, emission.
DYES = {"1": (35000, 0.0012, 0.0003, 0.48), "2": (45000, 0.002, 0.0003, 0.57)}


def trial(model, photons, centers, p, seed, noise, *, reset=False):
    rng = np.random.default_rng(seed)
    bits = rng.permutation(np.arange(8192) % 2)
    w = photons * bits if not reset else np.zeros_like(bits)
    signal = model.sample(w, photons, centers, p, rng, read_noise=noise)
    # Analytic midpoint threshold uses no held-out labels. The classifier only sees the probe.
    threshold = sum(model.expected(x, photons, centers, p) for x in (0, photons)) / 2
    return float(np.mean((signal < threshold) == bits))


def collective_control(model, photons, n, p, seeds, noise, suppression):
    """Counterfactual: any write switch dims a fraction of the entire ensemble.
    The probe is assumed unable to trigger that collective response.
    """
    if not 0 <= suppression <= 1:
        raise ValueError("Invalid suppression")
    fraction = n * model.exposure(n, p)
    prob = -np.expm1(-photons * fraction * model.off_yield)
    bright = photons * fraction * model.fluorescence * model.detection
    cut = model.background + bright * (1 - suppression / 2)
    scores = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        bits = rng.permutation(np.arange(8192) % 2)
        event = rng.random(len(bits)) < prob * bits
        adc = rng.poisson(model.background + bright * (1 - suppression * event))
        read = adc + rng.normal(0.0, noise, len(bits))
        scores.append(float(np.mean((read < cut) == bits)))
    return dict(mean=float(np.mean(scores)), scores=scores)


def run():
    source = (ROOT / "photonic.json").read_bytes()
    prev = json.loads(source)
    budget, tile = prev["budget"], prev["tile"]
    photons = 3 * budget["memory_input_per_bin"]
    detect = budget["detection_fraction"] * budget["image_fractions"][0]
    area = (470e-9) ** 2 / (np.pi * prev["scope_na"] ** 2)
    seeds = list(range(71000, 71008))
    report = dict(
        candidate="07",
        physical_validation=False,
        seeds=seeds,
        source_sha256=hashlib.sha256(source).hexdigest(),
        photons_per_pulse=photons,
        spot_m2=area,
        detect=detect,
        dyes={},
    )
    for name, (epsilon, q, err, phi) in DYES.items():
        sigma = cross_section_m2(epsilon)
        p = sigma / area
        m = LateProbe(q, phi, detect, 6 * tile["background_e"])
        best = LateProbe(q + err, phi, 1.0, 0.0)
        row = dict(
            extinction=epsilon,
            sigma_m2=sigma,
            off_yield=q,
            uncertainty=err,
            fluorescence=phi,
            ideal_absorption_ceiling=late_ceiling(photons, q),
            fraction_required=np.log(5) / (photons * q),
            background_e=m.background,
            any_count_bound=m.upper(photons, photons, p),
            perfect_detector_high_yield_bound=best.upper(photons, photons, p),
            cases={},
        )
        for key, n, ratio in [
            ("unit", 2000, p),
            ("tile_concentrated", 800000, p),
            ("tile_distributed", 800000, p / 400),
            ("ideal_pooled", 4, 20.0),
        ]:
            fraction = n * m.exposure(n, ratio)
            case = dict(
                centers=n,
                fraction=fraction,
                write_ceiling=late_ceiling(photons, q * fraction),
                read_e=[m.expected(x, photons, n, ratio) for x in (0.0, photons)],
            )
            for reset in (True, False):
                scores = [
                    trial(m, photons, n, ratio, s, tile["read_noise_e"], reset=reset) for s in seeds
                ]
                case["reset" if reset else "memory"] = dict(
                    scores=scores, mean=float(np.mean(scores))
                )
            row["cases"][key] = case
        bright, dark = row["cases"]["tile_concentrated"]["read_e"]
        row["min_mean_change_e_for_90pct"] = 0.8 / poisson_peak(m.background)
        row["min_contrast_factor"] = row["min_mean_change_e_for_90pct"] / (bright - dark)
        row["hypothetical_collective"] = {
            str(s): collective_control(m, photons, 800000, p, seeds, tile["read_noise_e"], s)
            for s in (0.0, 0.5, 0.75, 0.9, 1.0)
        }
        report["dyes"][name] = row
    return report


if __name__ == "__main__":
    r = run()
    r["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (ROOT / "late_probe.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    for name, d in r["dyes"].items():
        print(
            name,
            d["any_count_bound"],
            d["perfect_detector_high_yield_bound"],
            d["fraction_required"],
        )
        for k, v in d["cases"].items():
            print(
                k,
                v["fraction"],
                v["write_ceiling"],
                v["read_e"],
                v["memory"]["mean"],
                v["reset"]["mean"],
            )
