"""Apply frozen repeat-pulse calibration to all paired Franklin captures."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from .repeat61 import model, old, r, s


def run():
    calibration = r.root / "repeat61.json"
    prior = r.root / "pickup60.json"
    trained = s.c.r.audit(calibration)
    baseline = s.c.r.audit(prior)
    correction = partial(model.correct, coefs=np.array(trained["coefficients"]))
    totals = defaultdict(Counter)
    rows = []
    gates = {}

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
        if not gates:
            gates.update(old.schedules(t))
        group = "flat" if flat else "simulated"
        original = baseline["rows"][len(rows)]
        metadata = dict(
            case=i,
            gain=gain,
            site=site,
            mode=mode,
            phase=k / 4,
            rep=rep,
            group=group,
            truth_s=events,
        )
        if any(original[key] != value for key, value in metadata.items()):
            raise ValueError("Capture pairing failed")
        calls, decoded = old.decode(
            frames, blanks, ends, gates[site, mode], t, cal, weights, threshold, correct=correction
        )
        score = r.score(events, calls)
        score.update(old.replay.errors(decoded, target, r.timing.QUIET))
        if not flat:
            score["joint_clean"] = int(old.actuated(events, mode, site) and score["clean"])
        if mode != "same" and original["calls_s"] != [list(a) for a in calls]:
            raise ValueError("Unexpected change outside repeated commands")
        totals[group].update(score)
        totals[group + "_" + mode].update(score)
        rows.append(dict(**metadata, score=score, calls_s=calls))

    old.replay.run(observe=observe)
    old.check_controls(rows)
    if len(rows) != len(baseline["rows"]):
        raise ValueError("Incomplete replay")
    for counts in totals.values():
        counts["rmse_v"] = (counts["squared_v"] / counts["samples"]) ** 0.5
    report = dict(
        source="Synthetic full catalog, frozen repeated-command fit",
        physical_test_ready=False,
        seed=old.replay.SEED,
        deadline_s=r.LIMIT,
        totals=totals,
        rows=rows,
    )
    s.r.m.temporal.save(
        "joint62",
        report,
        [
            Path(__file__),
            calibration,
            prior,
            Path(old.__file__),
            Path(old.replay.__file__),
            Path(model.__file__),
            Path(r.__file__),
            r.root / "reference59.json",
        ],
    )
    print(totals["simulated"], totals["simulated_same"])


if __name__ == "__main__":
    run()
