"""Candidate 10 extension. Independent pair modules and a cyclic neighbor task."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import bench, storage
from .storage import ROOT, timing


def assess(labels, calls, clip):
    """Score whole-array recovery and digital XOR with the next site."""
    if labels.shape != calls.shape or labels.ndim != 2 or len(clip) != len(calls):
        raise ValueError("Expected parallel site flags and one clipping flag per record")

    def rule(x):
        return x ^ np.roll(x, -1, axis=1)

    def rate(values):
        return timing.interval(int((values & ~clip).sum()), len(values))

    return dict(
        all_flags=rate((labels == calls).all(1)),
        all_neighbor_xors=rate((rule(labels) == rule(calls)).all(1)),
        fraction_bad_site_flags=float((labels != calls).mean()),
        clipped=int(clip.sum()),
    )


def run():
    prior = ROOT / "photonic.json"
    source = ROOT / "bench_reference/profiles.csv"
    cfg = json.loads(prior.read_bytes())
    profiles = np.loadtxt(source, delimiter=",", skiprows=1)
    results = []
    for i, (sites, scale) in enumerate(((2, 1.0), (8, 1.0), (32, 1.0), (8, 0.25), (32, 0.0625))):
        # Replicate only demonstrated optical footprints. No extra inter-pair spill modeled.
        # A constant incident budget lowers light at each site. Calibrate at that level.
        budget = cfg["budget"].copy()
        budget["memory_input_per_bin"] *= scale
        batches = []

        def collect(y, called, clip, batches=batches):
            batches.append((y, called, clip))

        seeds = list(range(107000 + 100 * i, 107000 + 100 * i + sites // 2))
        for seed in seeds:
            storage.four_way(
                replace(storage.MODEL, capture_fraction=0.4),
                profiles,
                budget,
                cfg["tile"],
                20e-6,
                seed,
                n=1024,
                drift=0.02,
                compensate=True,
                observe_results=collect,
            )
        y, called, clip = zip(*batches, strict=True)
        scores = assess(np.hstack(y), np.hstack(called), np.any(clip, axis=0))
        results.append(
            dict(
                sites=sites,
                light_scale=scale,
                seeds=seeds,
                incident_relative_to_pair=sites * scale / 2,
                scores=scores,
            )
        )
    files = [
        prior,
        source,
        Path(__file__),
        Path(storage.__file__),
        Path(storage.afterglow.__file__),
        Path(timing.__file__),
    ]
    return dict(
        physical_validation=False,
        candidate="10-array",
        assumed_material=True,
        calibration_per_pair=512,
        results=results,
        source_sha256={str(p.resolve().relative_to(Path.cwd())): bench.digest(p) for p in files},
    )


if __name__ == "__main__":
    r = run()
    out = ROOT / "array_check.json"
    bench.save(out, r)
    out.with_suffix(".sha256").write_text(bench.digest(out) + "  " + out.name + "\n")
    for row in r["results"]:
        print(
            row["sites"],
            row["light_scale"],
            row["scores"]["all_flags"]["rate"],
            row["scores"]["all_neighbor_xors"]["rate"],
        )
