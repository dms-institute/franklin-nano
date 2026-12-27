"""Model exclusion checks for a single passive delayed bank per site. Offline only."""

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import storage_envelope as env

from . import memory19 as prior
from .memory19 import c, j, m

SOURCE = m.ROOT / "memory19.json"
MATERIALS = (
    dict(
        name="M-CDs, aqueous",
        lifetime_s=0.664,
        reported_excitation_m=468e-9,
        url="https://pubs.acs.org/doi/abs/10.1021/acs.chemmater.9b02176",
    ),
    dict(
        name="Silica-confined carbon nanodots, aqueous",
        lifetime_s=1.86,
        reported_excitation_m=None,
        url="https://www.sciencedirect.com/science/article/pii/S1748013220300694",
    ),
)
CASES = (
    ("fixed", False, 74000, 1000, 700000),
    ("fixed_extended", False, 74000, 1880, 745000),
    ("fixed_ideal_collection", False, 600000, 1000, 944000),
    ("shaped", True, 74000, 1000, 890000),
    ("shaped_extended", True, 74000, 1880, 930000),
    ("shaped_ideal_yield", True, 123100, 1000, 949000),
)


def verify_domain(t, z, waveforms, schedule):
    pump = z["emitted_per_bin"] * c.WIDTH / env.CENTERS
    collect = z["detection_fraction"] * sum(z["image_fractions"])
    write = c.WIDTH * c.DT
    maximum = c.BINS * c.DT + schedule["unallocated_s"] + 2 * c.GAP
    efficiency = collect * m.guarded.BANK.radiative_yield
    if not (
        t.units == 1
        and m.guarded.BANK.centers == 400 * env.CENTERS
        and 0 < pump <= env.MAX_PUMP / env.S
        and 0 < collect <= 0.1231
        and 0 < efficiency <= 0.074
        and m.guarded.BANK.radiative_yield <= 0.60
        and np.isfinite(waveforms).all()
        and waveforms.min() >= 1
        and waveforms.max() <= env.PEAK / env.S
        and math.isclose(write, 8e-4, rel_tol=1e-12)
        and math.isclose(c.BINS * c.DT, 0.001, rel_tol=1e-12)
        and math.isclose(maximum, 0.00188, rel_tol=1e-12)
    ):
        raise ValueError("Current model no longer lies in the certified domain")
    return dict(
        max_rest_pump_per_center=pump,
        collection=collect,
        efficiency=efficiency,
        peak_factor=float(waveforms.max()),
        min_factor=float(waveforms.min()),
        write_s=write,
        late_s=c.BINS * c.DT,
        extended_gate_s=maximum,
        centers_per_site=env.CENTERS,
    )


def replay():
    if m.pc.digest(SOURCE) != SOURCE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Changed prior evidence")
    report = json.loads(SOURCE.read_bytes())
    for path, digest in report["source_sha256"].items():
        if m.pc.digest(Path(path)) != digest:
            raise ValueError(f"Changed prior input {path}")
    bench, base = m.design()
    tile = replace(base, side=1, spacing_m=11e-6, memory_fraction=0.6)
    if replace(m.duplex.Tile(**report["template"]), side=1) != tile:
        raise ValueError("Different tile assumptions")
    budget = m.optics(bench, tile)
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    domain = verify_domain(tile, budget, waves[4:], j.CLOCK)
    bank = replace(m.guarded.BANK, centers=env.CENTERS)
    now = prior.bound(tile, budget, bank, waves)
    if now != report["bounds"][0]:
        raise ValueError("Candidate 19 upper bound did not reproduce")
    rows = []
    for example in MATERIALS:
        tau = example["lifetime_s"]
        comparison = replace(bank, lifetime_s=tau, radiative_yield=1.0)
        ideal = prior.bound(tile, budget, comparison, waves, ideal=True)
        rows.append(
            dict(
                **example,
                ideal_release_fraction=math.exp(-c.GAP / tau) * (-math.expm1(-c.BINS * c.DT / tau)),
                comparison_mean_upper=ideal["mean_upper"],
                comparison_max_upper=ideal["max_upper"],
                calibration="missing",
                coupling_at_536_nm="missing",
            )
        )
    return domain, now, rows


def run():
    domain, now, materials = replay()
    results = []
    for label, shaped, eff, gate, target in CASES:
        r = env.certify(shaped=shaped, efficiency_ppm=eff, gate_us=gate, target_ppm=target)
        results.append(dict(label=label, **r))
        print(label, r["upper_ppm"], r["boxes"], r["unresolved"], flush=True)
    fixture = json.loads(m.FIXTURE.read_bytes())
    provenance = Counter(item["provenance"] for item in fixture.values())
    m.temporal.save(
        "envelope20",
        dict(
            candidate="20",
            physical_test_ready=False,
            source="deterministic model bounds",
            scope="Fresh bits, two sites, delayed light only",
            input_domain=domain,
            prior=now,
            material_lifetime_comparisons=materials,
            reporter_source="https://escholarship.org/content/qt2m61c635/qt2m61c635.pdf#page=18",
            fixture_provenance=dict(provenance),
            results=results,
            all_cases_verified=all(r["certified"] for r in results),
        ),
        [
            Path(__file__),
            Path(env.__file__),
            SOURCE,
            SOURCE.with_suffix(".sha256"),
            m.BASE,
            m.PROFILES,
            m.FIXTURE,
            *[
                Path(x.__file__)
                for x in (
                    prior,
                    prior.readout,
                    m.gated,
                    m.afterglow,
                    m.temporal,
                    c,
                    m,
                    j,
                    prior.bench,
                    m.duplex,
                    m.guarded,
                )
            ],
        ],
    )
    if not all(r["certified"] for r in results):
        raise RuntimeError("Incomplete parameter cover")


if __name__ == "__main__":
    run()
