"""Paired passive observations on guarded Candidate 18 synthetic recordings."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson

from . import memory19 as exp
from . import rehearse18 as sim
from .joint18 import c, iso, m

j = exp.j
SEEDS = (191000, 191100, 191200)


def geometry(b, base, side, shared):
    ref = replace(base, spacing_m=11e-6, memory_fraction=0.6)
    tile = replace(ref, side=side)
    budget = m.optics(b, tile)
    ratio = budget["command_intercepted_w"][0] / m.optics(b, ref)["command_intercepted_w"][0]
    if shared:
        tile = replace(tile, leakage_e=tile.leakage_e * ratio)
    return asdict(tile), budget, sim.edge_target(budget)


def contrast_only(direct):
    """Diagnostic flags retain neither port identity nor the first input bit."""
    x = np.asarray(direct, float)
    if x.shape != (j.N, 2, 2) or not np.isfinite(x).all():
        raise ValueError("Need two finite prompt readings per write")
    difference = abs(x[:, :, 0] - x[:, :, 1])
    reference = np.median(difference[: c.TRAIN])
    if reference <= 0:
        raise ValueError("No calibration contrast")
    return (difference >= reference / 2).all(1)


def compare(raw, seed, invalid):
    # No alternative decisions enter the original guarded simulation or analyzer.
    values = exp.late_gate(raw["late_e"], raw["code"][exp.TRAIN], seed + 1)
    if values is None:
        return dict(fitted=False)
    d, confident, _ = values
    y = np.isin(raw["code"], [1, 2])
    checked = int((d[j.CHECK] == y[j.CHECK]).sum())
    passed = m.timing.interval(checked, c.CAL - c.TRAIN)["lower"] >= 0.75
    keep = confident & passed
    keep[: c.CAL] = False
    qualified = keep & contrast_only(raw["direct_e"])
    sent = raw["dispatch"] != -1
    agrees = sent & (raw["dispatch"] == d)
    return dict(
        fitted=True,
        calibrated=bool(passed),
        checked=checked,
        confident=int(keep.sum()),
        qualified=int(qualified.sum()),
        correct=None if invalid else int((qualified & (d == y)).sum()),
        wrong=None if invalid else int((qualified & (d != y)).sum()),
        invalid_qualified=int(qualified.sum()) if invalid else 0,
        same_as_dispatch=int((qualified & agrees).sum()),
        disagreed_with_dispatch=int((qualified & sent & ~agrees).sum()),
        qualified_without_dispatch=int((qualified & ~sent).sum()),
    )


def nominal_trip(tile, budget, q, sends=1024):
    """Post-return and edge risk conditional on correctly delivered isolated commands."""
    bg, signal = tile["background_e"], tile["leakage_e"]
    sd = tile["read_noise_e"]
    if not isinstance(sends, int) or sends < 1 or sd <= 0 or signal <= 0:
        raise ValueError("Expected positive count, signal and detector noise")

    def inside(mu, low, high):
        # Values above the well are censored. The remaining Poisson mass is rejected.
        k = np.arange(tile["well_e"])
        mass = poisson.pmf(k, mu)
        return float(mass @ (ndtr((high - k) / sd) - ndtr((low - k) / sd)))

    post = inside(bg + signal, bg + 0.65 * signal, tile["well_e"]) * inside(
        bg, -np.inf, bg + 0.5 * signal
    )
    z = abs(np.asarray(q)) / exp.bench.SD
    spill = z * budget["command_neighbor_ratio"]
    on = ndtr(0.25 * z) - ndtr(np.maximum(5 - z, -0.25 * z))
    quiet = ndtr(5 - spill) - ndtr(-5 - spill)
    edges = float(np.prod(on * quiet))
    return dict(
        sends=sends,
        post_failure_per_send=1 - post,
        edge_failure_per_send=1 - edges,
        any_failure=1 - (post * edges) ** sends,
    )


def alarm_details(raw, tile, q, stats):
    index = stats["first_alarm_row"]
    if index is None:
        return None
    edge = raw["current_a"][index].sum(-1) * c.DT
    live, ambiguous = exp.bench.measure(edge[None], q, exp.bench.SD)
    level = (raw["post_e"][index] - tile["background_e"]) / tile["leakage_e"]
    return dict(
        row=index,
        request=int(raw["dispatch"][index]),
        post_fraction=level.tolist(),
        measured_c=edge.tolist(),
        active=live[0].tolist(),
        ambiguous=ambiguous[0].tolist(),
    )


def trial(tile, budget, q, waves, seed, mode):
    if mode not in ("normal", "blank", "double", "loss", "crossed", "bridge", "stuck"):
        raise ValueError("Unknown challenge")
    raw = sim.capture(
        tile,
        budget,
        waves,
        seed,
        scale=0.7 if mode == "loss" else 1.0,
        fault=None if mode in ("normal", "loss") else mode,
    )
    result = j.assess(raw, tile, q)
    return dict(
        seed=seed,
        mode=mode,
        guarded=result,
        first_alarm=alarm_details(raw, tile, q, result),
        observer=compare(raw, seed, mode in ("blank", "double")),
    )


def run():
    b, base = m.design()
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    results = []
    risks = []
    for side, shared in ((16, True), (16, False), (18, True), (20, True)):
        tile, z, q = geometry(b, base, side, shared)
        risks.append(dict(units=z["units"], shared=shared, **nominal_trip(tile, z, q)))
        modes = ["normal", "loss"]
        if shared and side == 16:
            modes += ["blank", "double", "crossed", "bridge", "stuck"]
        for mode in modes:
            for seed in SEEDS:
                r = trial(tile, z, q, waves, seed, mode)
                results.append(
                    dict(
                        **r,
                        units=z["units"],
                        shared=shared,
                        span_m=z["size_m"],
                        tag_e=tile["leakage_e"],
                        reference_c=q.tolist(),
                        two_site_write_j=4 * c.WIDTH * c.DT * z["read_power_intercepted_w"],
                    )
                )
                print(
                    side,
                    shared,
                    mode,
                    seed,
                    r["guarded"]["correct"],
                    r["guarded"]["wrong"],
                    r["observer"].get("qualified"),
                    flush=True,
                )
    m.temporal.save(
        "scale19",
        dict(
            candidate="19",
            source="simulation",
            physical_test_ready=False,
            scope="Guarded synthetic loads and a separate passive observer.",
            seed_schedule=j.SEED,
            observer_seed_offset=1,
            results=results,
            conditional_risks=risks,
        ),
        [
            Path(__file__),
            m.BASE,
            m.PROFILES,
            m.FIXTURE,
            *[
                Path(x.__file__)
                for x in (
                    exp,
                    sim,
                    j,
                    exp.bench,
                    iso,
                    c,
                    m,
                    c.stream,
                    m.pc,
                    m.guarded,
                    m.duplex,
                    m.afterglow,
                    m.temporal,
                    m.interferometer,
                    m.return_check,
                    m.route_check,
                    m.timing,
                )
            ],
        ],
    )


if __name__ == "__main__":
    run()
