"""Freeze the optical emulator input and decoder for an inert two-site test."""

import json
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import timing
from franklin_nano.simulation.optical_link.duplex import brightness
from franklin_nano.simulation.optical_link.late_probe import poisson_peak

from physical_agent.hardware.nano_microscope import Bench

from . import bench, library
from .photonic import geometry

ROOT = Path("runs/bci_duplex")
OUT = ROOT / "bench"


def collective(report, gain):
    """Favorable finite quenching. Each conversion suppresses at most gain centers."""
    if type(gain) is not int or gain < 1:
        raise ValueError("Need positive quenching count")
    dye = report["dyes"]["2"]
    case = dye["cases"]["tile_concentrated"]
    n, f = case["centers"], case["fraction"]
    photons, bg = report["photons_per_pulse"], dye["background_e"]
    switched = -n * np.expm1(-photons * f * dye["off_yield"] / n)
    bright = photons * f * dye["fluorescence"] * report["detect"]
    delta = bright * min(1.0, gain * switched / n)
    return dict(
        gain=gain,
        mean_switched=switched,
        max_mean_loss_e=delta,
        accuracy_upper=min(case["write_ceiling"], 0.5 + 0.5 * delta * poisson_peak(bg)),
    )


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    b = Bench()
    tile = replace(geometry(b), memory_fraction=0.0)
    budget = brightness(b.device, b.scope, b.values["particle_diameter_m"], tile, read_scale=0.65)
    reuse = json.loads((ROOT / "reuse_heldout.json").read_bytes())
    if not np.allclose(budget["direct_e"], reuse["runs"]["0.65"]["direct_e"], rtol=1e-10):
        raise ValueError("Reconcile the Candidate 06 optical budget before freezing the kit")
    # No actuation. Use Bio's reference traces solely as light modulation patterns.
    cat = library.build(b, tile, paired=False, gains=())
    optical, reader = cat.observations(b, tile, budget)
    axis = np.arange(-400, 2900)
    waves = []
    for level in library.PROBES:
        k = cat.index(("probe", level))
        waves.append(
            np.interp(
                axis * library.DT + cat.crossings_s[k], cat.time_s, optical[k], left=0.0, right=0.0
            )
        )
    np.testing.assert_allclose(waves[0][355:550], reader.reference)
    np.savetxt(
        OUT / "profiles.csv",
        np.column_stack([axis, *waves]),
        delimiter=",",
        header="offset_bins," + ",".join(f"profile_{i}" for i in range(len(waves))),
        comments="",
        fmt=["%d"] + ["%.15g"] * len(waves),
    )
    info = dict(
        candidate="08",
        physical_validation=False,
        schedule_seed=81001,
        rehearsal_seed=82001,
        per_code=512,
        dt_s=library.DT,
        samples=library.SAMPLES,
        gap_bins=round(library.DELAY / library.DT),
        response_e=list(reader.response_e),
        background_e=tile.background_e,
        read_noise_e=tile.read_noise_e,
        leakage_e=tile.leakage_e,
        monitor_ratio=tile.reference_gain * 0.9,
        well_e=tile.well_e,
        profiles=len(waves),
        reference=reader.reference.tolist(),
        zero=reader.zero,
        sources={
            str(p.resolve().relative_to(Path.cwd())): bench.digest(p)
            for p in [
                ROOT / "reuse_heldout.json",
                ROOT / "late_probe.json",
                Path(__file__),
                Path(library.__file__),
                Path(geometry.__code__.co_filename),
                Path(brightness.__code__.co_filename),
                Path(library.membrane_batch.__code__.co_filename),
            ]
        },
    )
    bench.save(OUT / "config.json", info)
    prev = json.loads((ROOT / "late_probe.json").read_bytes())
    bounds = [collective(prev, g) for g in (1, 400, 420, 440)]
    bench.save(
        OUT / "memory.json",
        dict(
            physical_validation=False,
            bounds=bounds,
            min_gain_for_90=int(np.ceil(0.4 / (bounds[0]["accuracy_upper"] - 0.5))),
            source_sha256=info["sources"][str(ROOT / "late_probe.json")],
        ),
    )
    shutil.copyfile(bench.__file__, OUT / "bench.py")
    shutil.copyfile(timing.__file__, OUT / "timing.py")
    shutil.copyfile("docs/bci-bench.md", OUT / "README.md")
    bench.make_plan(OUT, info)
    bench.save(OUT / "manifest.json", {name: bench.digest(OUT / name) for name in bench.INPUTS})
    bench.verify(OUT)


def package():
    bench.verify(OUT)
    reports = ["nominal", "skew", "leak", "low_light"]
    files = [*bench.INPUTS, "manifest.json"]
    for mode in reports:
        name = f"{mode}.json"
        r = json.loads((OUT / name).read_bytes())
        if (
            r["source"] != f"synthetic/{mode}"
            or r["manifest_sha256"] != bench.digest(OUT / "manifest.json")
            or r["passed"] != (mode == "nominal")
        ):
            raise ValueError(f"Unexpected or stale rehearsal for {mode}")
        files.append(name)
    hashes = {name: bench.digest(OUT / name) for name in files}
    bench.save(OUT / "checksums.json", hashes)
    archive = ROOT / "bench-kit.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in [*files, "checksums.json"]:
            z.writestr(
                zipfile.ZipInfo("bench/" + name),
                (OUT / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    archive.with_suffix(".sha256").write_text(bench.digest(archive) + "  " + archive.name + "\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["package"]:
        package()
    elif not sys.argv[1:]:
        prepare()
    else:
        raise SystemExit("Use prepare_bench [package]")
