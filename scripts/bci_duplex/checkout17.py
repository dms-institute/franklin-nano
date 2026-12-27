"""Candidate 17. Timed bench replay through paired electrical dummy loads."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import continuous17 as c
from . import matched as m

IDLE = 0.005
SD = 1e-16


def schedule(idle):
    """A serial schedule. Unused slots stay dark, including on withheld trials."""
    durations = [
        ("first", c.WIDTH * c.DT),
        ("gap", c.GAP),
        ("second", c.WIDTH * c.DT),
        ("settle", c.GAP),
        ("late", c.BINS * c.DT),
        ("external_gate", m.temporal.DEVICE.gate_s),
        ("pilot", 2 * c.DT),
        ("address", 2 * c.DT),
        ("pre", 2 * c.DT),
        ("local", 2 * c.DT),
        ("dummy_high", m.PULSE),
        ("falling_edge", m.pc.GATE_S),
        ("post", 2 * c.DT),
    ]
    end = 0.0
    timeline = {}
    for name, duration in durations:
        timeline[name] = [end, end + duration]
        end += duration
    period = timeline["late"][1] + idle
    if not np.isfinite(period) or end > period or m.PULSE < m.pc.GATE_S:
        raise ValueError("Readout and both dummy edge windows must fit before the next record")
    return dict(slots_s=timeline, period_s=period, unallocated_s=period - end)


def measure(edges, expected, sd):
    """Identify observable electrical events without access to digital requests."""
    x = np.asarray(edges, float)
    reference = np.asarray(expected, float)
    if (
        x.ndim != 3
        or x.shape[1:] != (2, 2)
        or not np.isfinite(x).all()
        or reference.shape != (2,)
        or not np.isfinite(reference).all()
        or not reference[0] < 0 < reference[1]
        or not np.isfinite(sd)
        or sd <= 0
    ):
        raise ValueError("Invalid two-port edge measurements")
    # Both signs and a magnitude window are required. A partial edge is a failure.
    signed = x * np.sign(reference)
    active = ((signed > 5 * sd) & (abs(signed - abs(reference)) <= 0.25 * abs(reference))).all(2)
    quiet = (abs(x) <= 5 * sd).all(2)
    return active, ~(active | quiet)


def score(edges, reference, noise, goals, armed):
    active, ambiguous = measure(edges, reference, noise)
    n = len(edges)
    if (
        goals.shape != (n,)
        or not np.isin(goals, [0, 1]).all()
        or armed.shape != (n,)
        or armed.dtype != bool
    ):
        raise ValueError("Invalid trial labels")
    target = goals[:, None] == np.arange(2)
    wrong = (active & ~target).any(1)
    unknown = ambiguous.any(1) & ~wrong
    correct = (active == target).all(1) & ~unknown & armed
    quiet = ~active.any(1) & ~unknown
    unrequested = active.any(1) & ~armed
    return dict(
        correct=int(correct.sum()),
        wrong=int(wrong.sum()),
        unresolved=int(unknown.sum()),
        quiet=int(quiet.sum()),
        unrequested=int(unrequested.sum()),
        lower=m.timing.interval(int(correct.sum()), n)["lower"],
    )


def trial(
    b,
    t,
    waves,
    seed,
    *,
    n=1024,
    background=1 / 16,
    post_scale=1.0,
    gain_shift=0.0,
    fault=None,
    idle=IDLE,
):
    clock = schedule(idle)
    if not 0 < background <= 1:
        raise ValueError("Invalid detector background")
    budget = m.optics(b, t)
    cfg = dict(tile=asdict(replace(t, background_e=t.background_e * background)), budget=budget)
    info, d, armed, goal = c.receive(
        cfg, waves, seed, n=n, idle=idle, post_scale=post_scale, gain_shift=gain_shift, fault=fault
    )
    q = m.charge(b, budget)
    reference = np.array([q["on_charge_c"], q["off_charge_c"]])
    routes = {}
    for j, mode in enumerate(
        (
            "stable",
            "crossed",
            "late",
            "relabel",
            "after",
            "duplicate",
            "lost",
            "edge_loss",
            "open",
            "bridge",
            "late_no_local",
            "spill",
        )
    ):
        optical = mode if mode not in ("open", "edge_loss", "bridge", "spill") else "stable"
        if mode == "late_no_local":
            optical = "late"
        out, sent, trip = c.dispatch(
            cfg, d, armed, goal, seed + 10, optical, local=mode != "late_no_local", capture=True
        )
        raw = out[:, :, None] * reference
        if mode == "spill":
            raw = raw + budget["command_neighbor_ratio"] * raw[:, ::-1]
        if mode == "bridge":
            raw = raw + raw[:, ::-1]
        if mode == "open":
            raw.fill(0)
        if mode == "edge_loss":
            raw[:, :, 1] = 0
        raw += np.random.default_rng(seed + 40 + j).normal(0, SD, raw.shape)
        # Compare independent electrical observations with the sent transaction.
        active, ambiguous = measure(raw, reference, SD)
        request = (d[:, None] == np.arange(2)) & sent[:, None]
        mismatch = ambiguous.any(1) | (active != request).any(1)
        alarms = trip | mismatch
        # Only a later transaction can be inhibited. Retain the offending record.
        clear = np.r_[True, np.logical_and.accumulate(~alarms)[:-1]]
        actual = raw.copy()
        # Future transactions after a trip are dark, rather than silently removed.
        actual[~clear] = np.random.default_rng(seed + 60 + j).normal(0, SD, actual[~clear].shape)
        stats = score(actual, reference, SD, goal, armed & clear)
        stats.update(
            first_alarm=int(np.flatnonzero(alarms)[0]) if alarms.any() else None,
            sent=int((sent & clear).sum()),
            commanded_edges=int(out[clear].sum()) * 2,
        )
        routes[mode] = stats
    read = 4 * c.WIDTH * c.DT * budget["read_power_intercepted_w"]
    command = m.PULSE * sum(budget["command_intercepted_w"])
    nominal = routes["stable"]
    return dict(
        seed=seed,
        n=n,
        units=t.units,
        split=t.memory_fraction,
        background_fraction=background,
        post_scale=post_scale,
        gain_shift=gain_shift,
        fault=fault,
        idle_s=idle,
        reference_c=reference.tolist(),
        write_j=read,
        calibration_write_j=c.CAL * read,
        command_pair_intercepted_j_per_send=command,
        stable_total_read_and_command_j=read * (n + c.CAL) + nominal["sent"] * command,
        duration_s=(n + c.CAL) * clock["period_s"],
        routes=routes,
        **info,
    )


def run():
    b, t = m.design()
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    rows = []
    for seed in (171000, 171100, 171200):
        for opts in (
            {},
            dict(background=1.0),
            dict(post_scale=0.93),
            dict(post_scale=0.70),
            dict(gain_shift=0.01),
            dict(fault="blank"),
            dict(fault="double"),
        ):
            r = trial(b, t, waves, seed, **opts)
            rows.append(r)
            z = r["routes"]["stable"]
            print(
                seed,
                opts,
                r["calibrated"],
                r["optical_correct"],
                z["correct"],
                z["wrong"],
                z["unresolved"],
                flush=True,
            )
        rows.append(trial(b, replace(t, side=1), waves, seed))
    m.temporal.save(
        "checkout17",
        dict(
            candidate="17",
            physical_test_ready=False,
            scope="Inert loads with independent dummy edges. Stable assumes isolation.",
            clock=schedule(IDLE),
            assumed_noise_c=SD,
            results=rows,
        ),
        [
            m.BASE,
            m.PROFILES,
            m.FIXTURE,
            Path(__file__),
            *[
                Path(x.__file__)
                for x in (
                    m,
                    c,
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
