"""Evaluate camera-only interference correction against paired C59 records."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import dual_frame, pulse_background

from . import reference59 as replay
from .dual53 import r, s


def schedules(tile):
    # A nominal transmitter log. Discard amplitude and weaker illumination
    # from the other site. Do not pass actual gain or the optical field.
    result = {}
    for gain, site, mode, cmd in s.tr.cases(tile, tile.beam()):
        if gain == 1:
            result[site, mode] = (cmd > 0.5 * cmd.max()).astype(float)
    return result


def decode(
    frames, blanks, ends, gate, tile, cal, weights, threshold, *, correct=pulse_background.correct
):
    ids = np.arange(gate.shape[1])
    phases = ends[:, 0] / tile.exposure_s
    if not np.all((phases >= 0) & (phases <= 1)):
        raise ValueError("Invalid trigger phase")
    gates = np.stack([gate if q == 1 else s.c.rx.exposures(gate, q) for q in phases])
    stream = correct(frames, blanks, gates)
    counts, end = dual_frame.merge(
        stream, [ids, ids], ends, np.zeros_like(stream, bool), ("AB", "AB"), tile.exposure_s, ids
    )
    args = (counts, np.zeros_like(counts), np.sum(blanks, axis=0), cal)
    return r.weighted(*args, end, weights, threshold), r.raw_voltage(*args)


def actuated(events, mode, site):
    """Check C39 requested response independently of the decoded calls."""
    if mode not in ("single", "neighbor", "same", "close", "quiet") or site not in (0, 1):
        raise ValueError("Unknown command")
    if len(events) != 2 or any(not np.isfinite(ts) or ts < 0 for port in events for ts in port):
        return False
    ports = [] if mode == "quiet" else [site, 1 - site] if mode in ("neighbor", "close") else [site]
    if any(len(port) != int(i in ports) for i, port in enumerate(events)):
        return False
    if mode == "close":
        return s.r.sim.ordered(events, ports)
    if mode in ("same", "neighbor"):
        # Second pulse starts 1.25 ms after the 2 ms command onset.
        return 0.00325 <= events[site][0] < 0.00325 + s.c.COMMAND_PULSE_S
    return True


def check_controls(rows):
    seen = {"simulated": set(), "flat": set()}
    for row in rows:
        group = row["group"]
        key = tuple(row[k] for k in ("case", "gain", "site", "mode", "phase", "rep"))
        if group not in seen or key in seen[group]:
            raise ValueError("Unknown or duplicate capture")
        seen[group].add(key)
        if group == "flat":
            score = r.score(row["truth_s"], row["calls_s"])
            if score["events"] or score["extra"] or not score["clean"]:
                raise ValueError("Unexpected flat-control event")
    if not seen["flat"] or seen["flat"] != seen["simulated"]:
        raise ValueError("Missing paired control")


def run():
    rows = []
    totals = defaultdict(Counter)
    modes = defaultdict(Counter)
    catalog = {}

    def observe(
        i,
        gain,
        site,
        mode,
        k,
        rep,
        flat,
        frames,
        blanks,
        ends,
        t,
        cal,
        weights,
        threshold,
        events,
        target,
    ):
        if not catalog:
            catalog.update(schedules(t))
        calls, decoded = decode(
            frames, blanks, ends, catalog[site, mode], t, cal, weights, threshold
        )
        score = r.score(events, calls)
        if not flat:
            passed = actuated(events, mode, site)
            score.update(actuated=int(passed), joint_clean=int(passed and score["clean"]))
        score.update(replay.errors(decoded, target, r.timing.QUIET))
        group = "flat" if flat else "simulated"
        totals[group].update(score)
        modes[group + "_" + mode].update(score)
        if gain in (0.9, 1.1):
            totals[group + "_outer_gains"].update(score)
        rows.append(
            dict(
                case=i,
                group=group,
                gain=gain,
                site=site,
                mode=mode,
                phase=k / 4,
                rep=rep,
                truth_s=events,
                calls_s=calls,
                score=score,
            )
        )

    replay.run(observe=observe)
    check_controls(rows)
    path = r.root / "reference59.json"
    reference = s.c.r.audit(path)
    controls = [row for row in reference["rows"] if row["group"] in ("none", "none_flat")]
    for row, control in zip(rows, controls, strict=True):
        if any(
            row[key] != control[key]
            for key in ("case", "phase", "rep", "truth_s", "mode", "gain", "site")
        ) or (row["group"] == "flat") != (control["group"] == "none_flat"):
            raise ValueError("Unpaired observations")
    for counts in [*totals.values(), *modes.values()]:
        counts["rmse_v"] = (counts["squared_v"] / counts["samples"]) ** 0.5
        if counts["active_samples"]:
            counts["active_rmse_v"] = (counts["active_squared_v"] / counts["active_samples"]) ** 0.5
    report = dict(
        source="Synthetic paired replay with scheduled pulses and camera blanks",
        physical_test_ready=False,
        seed=replay.SEED,
        deadline_s=r.LIMIT,
        totals=totals,
        by_mode=modes,
        rows=rows,
    )
    s.r.m.temporal.save(
        "pickup60",
        report,
        [
            Path(__file__),
            path,
            Path(replay.__file__),
            Path(pulse_background.__file__),
            Path(s.tr.__file__),
            Path(s.r.sim.__file__),
            Path(r.__file__),
            Path(s.c.rx.__file__),
            Path(dual_frame.__file__),
        ],
    )
    print(totals, modes["simulated_same"])


if __name__ == "__main__":
    run()
