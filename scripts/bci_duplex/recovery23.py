"""Offline repeated-command and optical readback audit for Candidate 22."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import feedback22 as f
from .feedback22 import j, m, neuron

PERIOD = j.CLOCK["period_s"]
BASE = m.ROOT / "feedback22.json"


def schedule(ports, gap):
    """Ordered queue with a minimum interval per site, measured in serial cycles."""
    if (
        type(gap) is not int
        or gap < 1
        or np.asarray(ports).dtype.kind not in "iu"
        or len(ports) == 0
        or not np.isin(ports, [0, 1]).all()
    ):
        raise ValueError("Invalid two-site request sequence or interval")
    ready = [0, 0]
    slots = []
    for p in ports:
        slot = max(ready[p], len(slots))
        slots.extend([-1] * (slot - len(slots)))
        slots.append(int(p))
        ready[p] = slot + gap
    return slots


def audit(path):
    if m.pc.digest(path) != path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Changed replay report")
    data = json.loads(path.read_text())
    for name, h in data["source_sha256"].items():
        if m.pc.digest(Path(name)) != h:
            raise ValueError(f"Changed source {name}")
    return data


def solve(b, t, cases, start):
    # Vectorize independent runs on the same clock. No resets between requests.
    n = max(len(s) for s, g in cases)
    on = (start + np.arange(n) * PERIOD) * 1000
    off = on + 1000 * m.PULSE
    beam = t.beam()
    weights = np.zeros((n, len(cases), 2))
    for i, (slots, _gain) in enumerate(cases):
        for k, port in enumerate(slots):
            if port >= 0:
                weights[k, i] = beam if port == 0 else beam[::-1]
    electric = (weights * np.array([g for _, g in cases])[None, :, None]).reshape(n, -1)
    electric *= t.units * t.actuator_fraction
    edges = list(zip(on, off, strict=True))

    def drive(ms):
        return (
            np.array(
                [
                    b.device.current_density(
                        ms, diameter_m=b.values["particle_diameter_m"], on_ms=a, off_ms=d
                    )
                    for a, d in edges
                ]
            )
            @ electric
        )

    ms, v = neuron.membrane_batch(
        drive,
        len(cases) * 2,
        duration_ms=(n + 1) * PERIOD * 1000,
        sample_us=1.0,
        edge_ms=np.sort(np.r_[on, off]),
        max_step_ms=0.03,
    )
    return (
        ms,
        v.reshape(len(cases), 2, -1),
        weights,
        (ms >= on[:, None]) & (ms < off[:, None]),
        on / 1000,
    )


def crossings(est, confirmation=1):
    """Optical calls from 50 us samples only. Require return below -40 mV to rearm."""
    if confirmation not in (1, 2) or est.ndim != 2 or len(est) != 2 or not np.isfinite(est).all():
        raise ValueError("Expected two finite traces")
    calls = []
    for trace in est:
        active = False
        events = []
        for i, s in enumerate(trace):
            if i + 1 < confirmation:
                continue
            if active and s < -0.040 and trace[i + 1 - confirmation] < -0.040:
                active = False
            elif not active and s >= 0 and trace[i + 1 - confirmation] >= 0:
                events.append((i + 1) * 50e-6)
                active = True
        calls.append(events)
    return calls


def score(slots, starts, events):
    hits = []
    extra = 0
    for p, a in zip(slots, starts[: len(slots)], strict=True):
        counts = [sum(a <= s < a + PERIOD for s in side) for side in events]
        if p >= 0:
            hits.append(int(counts[p] == 1 and counts[1 - p] == 0))
        extra += sum(counts) - int(p >= 0 and counts[p] > 0)
    return hits, int(extra)


def run():
    data = audit(f.SOURCE)
    baseline = audit(BASE)
    b, _ = m.design()
    tile = m.duplex.Tile(**data["tile"])
    z = m.optics(b, tile)
    target = baseline["sent_ports"]
    sequences = list(itertools.product((0, 1), repeat=5))
    # Symmetric equations permit reflecting the two voltages before independent optical draws.
    cases = [(schedule(seq, gap), 1.0) for gap in (1, 2, 3) for seq in sequences[16:]]
    cases.extend((schedule(target, 3), gain) for gain in (0.0, 0.9, 1.1))
    ms, voltage, w, high, starts = solve(b, tile, cases, baseline["command_starts_s"][0])
    rows = []
    for i, (slots, gain) in enumerate(cases):
        for flip in range(2 if gain == 1 else 1):
            ports = [1 - p if flip and p >= 0 else p for p in slots]
            seq = [p for p in ports if p >= 0]
            order = slice(None, None, -1 if flip else 1)
            v = voltage[i, order]
            pulse = w[:, i, order].T @ high
            events = [(neuron.upstroke_times(ms, a) * 1e-3).tolist() for a in v]
            hits, extra = score(ports, starts, events)
            # Independent noise for each orientation. Include the whole response interval.
            seed = 230000 + 2 * i + flip
            end = int((len(slots) + 1) * PERIOD * 1e6 // 100) * 100
            est, truth, clip = f.read(b, tile, z, v[:, :end], pulse[:, :end], seed)
            calls = crossings(est)
            observed, spurious = score(ports, starts, calls)
            repeats = []
            for draw in (seed, seed + 1000, seed + 2000):
                test, nclip = est, clip
                if draw != seed:
                    test, _, nclip = f.read(b, tile, z, v[:, :end], pulse[:, :end], draw)
                confirmed = crossings(test, 2)
                oks, excess = score(ports, starts, confirmed)
                latency = [
                    det - actual
                    for calls_site, actual_site in zip(confirmed, events, strict=True)
                    for det, actual in zip(calls_site, actual_site, strict=False)
                ]
                repeats.append(
                    dict(
                        seed=draw,
                        observed=oks,
                        extra=excess,
                        clipped=nclip,
                        calls_s=confirmed,
                        latencies_s=latency
                        if all(len(x) == len(y) for x, y in zip(confirmed, events, strict=True))
                        else None,
                    )
                )
            if seq == target and i < 16:
                for side, reference in zip(events, baseline["rows"][0]["upstrokes_s"], strict=True):
                    np.testing.assert_allclose(side, reference, rtol=0, atol=1e-6)
            rows.append(
                dict(
                    sequence=seq,
                    slots=ports,
                    gap=min(i // 16 + 1, 3),
                    gain=gain,
                    seed=seed,
                    spikes_s=events,
                    observed_s=calls,
                    confirmed=repeats,
                    hits=hits,
                    extra=extra,
                    observed=observed,
                    optical_extra=spurious,
                    clipped=clip,
                    rmse_v=float(np.sqrt(np.mean((est - truth) ** 2))),
                    last_delay_s=(len(ports) - len(seq)) * PERIOD,
                )
            )
    for gap in (1, 2, 3):
        subset = [r for r in rows if r["gain"] == 1 and r["gap"] == gap]
        print(
            gap,
            [(k, sum(sum(r[k]) for r in subset)) for k in ("hits", "observed")],
            sum(r["extra"] for r in subset),
            sum(r["optical_extra"] for r in subset),
        )
    m.temporal.save(
        "recovery23",
        dict(
            candidate="23",
            source="simulation",
            physical_test_ready=False,
            scope="Two virtual neurons. Conditional on correct upstream delivery.",
            period_s=PERIOD,
            starts_s=starts.tolist(),
            rows=rows,
        ),
        [
            Path(__file__),
            Path(f.__file__),
            Path(neuron.__file__),
            Path(m.__file__),
            Path(m.temporal.__file__),
            BASE,
            f.SOURCE,
            m.FIXTURE,
            Path(m.duplex.__file__),
            Path(f.pm.__file__),
            Path(f.sim.marker.__file__),
        ],
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
