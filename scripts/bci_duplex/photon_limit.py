"""Upper bound on parity success from delayed light, without the prompt branch."""

import math
from pathlib import Path

import numpy as np

from . import matched as m


def ceiling(p, q, centers):
    """Two equally probable hypotheses. Grant the detector the true source port."""
    a, b = np.asarray(p, float), np.asarray(q, float)
    if (
        a.shape != b.shape
        or a.ndim < 1
        or a.shape[-1] != 2
        or type(centers) is not int
        or centers <= 0
        or not all(np.isfinite(x).all() and np.all((x >= 0) & (x <= 1)) for x in (a, b))
    ):
        raise ValueError("Invalid two-port photon probabilities")
    affinity = np.sqrt(a * b) + np.sqrt((1 - a) * (1 - b))
    overlap = np.prod(np.minimum(affinity, 1), axis=-1) ** centers
    return (1 + np.sqrt(np.maximum(0, 1 - overlap**2))) / 2


def screen(b, t, waves, *, collection=None, reset=False):
    """Reveal both waveform identities and the second address, hiding only the first."""
    z = m.optics(b, t)
    bank = m.replace(m.guarded.BANK, centers=2000 * t.units)
    if collection is None:
        collection = z["detection_fraction"] * sum(z["image_fractions"])
    flux = z["emitted_per_bin"] * m.guarded.POWER * t.memory_fraction
    dt = m.temporal.DT
    events = waves[4:].reshape(-1, m.temporal.WIDTH)
    signals = flux * np.vstack([events, np.ones((1, events.shape[1]))])
    # The second-slot affine map is independent of the first input.
    fresh = m.gated.advance(bank, np.zeros(len(signals)), signals, dt)
    carry = m.gated.advance(bank, np.ones(len(signals)), signals, dt) - fresh
    survival = 0 if reset else math.exp(-m.temporal.GAP / bank.lifetime_s)
    # By symmetry take the second address to be A. Mix the two possibilities
    # for the first address only after calculating a bound for each profile pair.
    active = fresh[:-1, None] * survival
    quiet = fresh[-1] * survival

    def probabilities(first_a, first_b):
        a = fresh[None, :-1] + carry[None, :-1] * first_a
        b = fresh[-1] + carry[-1] * first_b
        p = np.stack([np.broadcast_to(x, (len(events), len(events))) for x in (a, b)], axis=-1)
        return bank.delayed(p, m.temporal.GAP, 100 * dt, collection)

    same = probabilities(active, quiet)
    different = probabilities(quiet, active)
    bound = ceiling(same, different, bank.centers)
    return dict(
        units=t.units,
        centers=bank.centers,
        collection=collection,
        split=t.memory_fraction,
        reset=reset,
        profile_pairs=bound.size,
        mean_accuracy_ceiling=float(bound.mean()),
        most_favorable_ceiling=float(bound.max()),
        mean_detections=float(bank.centers * (same + different).sum(-1).mean() / 2),
    )


if __name__ == "__main__":
    b, t = m.design()
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    rows = []
    for side in (1, 2, 3, 5, 10, 20):
        tile = m.replace(t, side=side)
        for c in (None, 1.0):
            r = screen(b, tile, waves, collection=c)
            rows.append(r)
            print(side, c, r["mean_accuracy_ceiling"], r["mean_detections"])
    rows.append(screen(b, t, waves, reset=True))
    m.temporal.save(
        "photon_limit",
        dict(
            candidate="16",
            results=rows,
            scope="Delayed channel alone under the finite-center model. No prompt samples.",
        ),
        [
            Path(__file__),
            Path(m.__file__),
            m.BASE,
            m.PROFILES,
            m.FIXTURE,
            *[Path(x.__file__) for x in (m.afterglow, m.guarded, m.gated, m.duplex, m.temporal)],
        ],
    )
