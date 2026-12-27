"""Candidate 09. Causal optical computation and delayed synthetic response replay."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import duplex, interferometer, ring, timing

from physical_agent.hardware.nano_microscope import Bench

from . import bench, history, library, photonic, trial

ROOT = Path("runs/bci_duplex")


def flags(predictions, clipped):
    """Only the site decision is exposed. An ambiguous episode inhibits the return."""
    calls = np.isfinite(predictions)
    valid = (calls.sum(axis=1) == 1) & ~clipped
    return calls[:, 1].reshape(-1, 6), valid.reshape(-1, 6).all(1)


def response(cat, optical, reader, b, t, budget, commands, first, seed, correction):
    """Run each requested action through the corresponding Bio and Nano path."""
    truth = np.full((len(first), 2), np.nan)
    pred = truth.copy()
    clip = np.zeros(len(first), dtype=bool)
    for offset, name in enumerate(("blank", "actuated", "dual")):
        rows = np.flatnonzero(commands.sum(axis=1) == offset)
        if not rows.size:
            continue
        sites = commands[rows, 1] if offset == 1 else first[rows]
        _, r, _ = trial.run_condition(
            cat,
            optical,
            reader,
            b,
            t,
            budget,
            name,
            True,
            len(rows),
            seed,
            first_site=sites,
            reference_scale=0.9,
            correction=correction,
        )
        truth[rows], pred[rows], clip[rows] = r["truth_s"], r["prediction_s"], r["clipped"]
    return truth, pred, clip


def rewire(commands, observed, clipped, fault, *, adapt):
    """Symmetric-channel counterfactual. Only completed single returns update the switch."""
    if observed.shape != commands.shape or not (len(observed) == len(fault) == len(clipped)):
        raise ValueError("Mismatched routing histories")
    flip = False
    streak = 0
    changes = []
    net = np.zeros(len(commands), dtype=bool)
    for i, cmd in enumerate(commands):
        net[i] = flip ^ bool(fault[i])
        # The simulated plant applies its permutation. The controller sees only the result.
        called = np.isfinite(observed[i, ::-1] if net[i] else observed[i])
        if not adapt or clipped[i] or cmd.sum() != 1 or called.sum() != 1:
            continue
        streak = 0 if np.array_equal(called, cmd) else streak + 1
        if streak == 2:
            flip = not flip
            changes.append(i + 1)
            streak = 0
    return net, changes


def rate(values):
    return timing.interval(int(values.sum()), len(values))


def evaluate(goals, commands, first, truth, pred, clip, valid, route):
    truth = np.where(route[:, None], truth[:, ::-1], truth)
    pred = np.where(route[:, None], pred[:, ::-1], pred)
    live = np.isfinite(truth)
    issued = (commands == goals).all(1)
    realized = (live == goals).all(1)
    seen = np.where(goals, abs(truth - pred) <= 25e-6, ~np.isfinite(pred)).all(1)
    dual = goals.all(1)
    sign = 1 - 2 * first.astype(int)
    actual = sign * (truth[:, 1] - truth[:, 0])
    measured = sign * (pred[:, 1] - pred[:, 0])
    gap = (
        (abs(actual - library.DELAY) <= 25e-6)
        & (abs(measured - library.DELAY) <= 25e-6)
        & (abs(measured - actual) <= 25e-6)
    )
    good = valid & issued & realized & seen & ~clip & (~dual | gap)
    stats = timing.grade(truth, pred, clip)
    return dict(
        joint=rate(good),
        requested_sites=rate(realized),
        commands=rate(issued),
        unintended_site_records=int((live & ~goals).any(1).sum()),
        by_goal={
            name: rate(good[(goals == code).all(1)])
            for name, code in zip(
                ("quiet", "a", "b", "pair"), ((0, 0), (1, 0), (0, 1), (1, 1)), strict=True
            )
        },
        receiver=stats,
    )


def run(seed=92001, n=1024):
    prior = ROOT / "reuse_heldout.json"
    cal = json.loads(prior.read_bytes())
    b = Bench()
    t = replace(photonic.geometry(b), memory_fraction=0.0)
    budget = duplex.brightness(
        b.device, b.scope, b.values["particle_diameter_m"], t, read_scale=1.0
    )
    np.testing.assert_allclose(budget["direct_e"], cal["base"]["direct_e"])
    cat = library.build(b, t, pair_clock={(a, b): d for a, b, d in cal["clock_s"]})
    optical, reader = cat.observations(b, t, budget)
    correction = timing.calibrate_reference(t, np.random.default_rng(seed), reference_scale=0.9)
    bits = history.histories(seed + 1, n)
    inputs, r, _ = trial.run_condition(
        cat,
        optical,
        reader,
        b,
        t,
        budget,
        "single",
        False,
        bits.size,
        seed + 2,
        first_site=bits.ravel(),
        reference_scale=0.9,
        correction=correction,
    )
    observed, valid = flags(r["prediction_s"], r["clipped"])
    chosen, models = history.compare(bits, observed, seed + 10)
    goals = history.tasks(bits)[:, :2]
    commands = chosen[:, :2] & valid[:, None]
    # The lead site for pairs is specified by an independent clock schedule.
    first = np.random.default_rng(seed + 3).integers(0, 2, n)
    truth, pred, clip = response(
        cat, optical, reader, b, t, budget, commands, first, seed + 4, correction
    )
    cases = {}
    for name, adapt in (("nominal", False), ("swapped", False), ("adaptive", True)):
        fault = np.zeros(n, dtype=bool)
        if name != "nominal":
            fault[n // 3 : 2 * n // 3] = True
        net, changes = rewire(commands, pred, clip, fault, adapt=adapt)
        cases[name] = evaluate(goals, commands, first, truth, pred, clip, valid, net)
        cases[name]["rerouted_from_episode"] = changes
    nominal = cases["nominal"]
    checks = dict(
        joint=nominal["joint"]["lower"] >= 0.95,
        paired=nominal["by_goal"]["pair"]["lower"] >= 0.95,
        recall_and_logic=all(s["lower"] >= 0.99 for s in models["ring"]["scores"].values()),
        silent=all(x["upper"] <= 0.01 for x in nominal["receiver"]["false_probability"]),
        history_required=all(
            models[k]["scores"]["both_actions"]["upper"] < 0.35
            for k in ("reset", "shuffled_history")
        ),
        adaptation=cases["adaptive"]["joint"]["lower"] > 0.95
        and cases["swapped"]["joint"]["upper"] < 0.9,
        unclipped=inputs["clipping"]["count"] == nominal["receiver"]["clipping"]["count"] == 0,
    )
    device = history.RING.device
    sources = [
        prior,
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (history, trial, library, photonic, interferometer, ring, timing, duplex)
        ],
        Path(library.membrane_batch.__code__.co_filename),
    ]
    return dict(
        candidate="09",
        seed=seed,
        episodes=n,
        physical_validation=False,
        ring=asdict(history.RING),
        controller_seed=seed + 10,
        carrier_j_per_episode=history.RING.nodes * 6 * device.gate_s * device.laser_w,
        serialized_gate_s_per_tick=history.RING.nodes * device.gate_s,
        record_s=library.BLOCK,
        unusable_episodes=int((~valid).sum()),
        checks=checks,
        inputs=inputs,
        models=models,
        responses=cases,
        source_sha256={str(p.resolve().relative_to(Path.cwd())): bench.digest(p) for p in sources},
    )


if __name__ == "__main__":
    report = run()
    path = ROOT / "closed_loop.json"
    bench.save(path, report)
    path.with_suffix(".sha256").write_text(bench.digest(path) + "  " + path.name + "\n")
    print(report["checks"])
    for key, row in report["responses"].items():
        print(key, row["joint"], row["by_goal"]["pair"], row["rerouted_from_episode"])
