"""Score external prompt counts and paired inert charge captures offline. No device access."""

import argparse
import json
from pathlib import Path

import numpy as np

from .prompt21 import SEEDS, bench, c, j, pm, prior


def site_bits(counts, training):
    delta = (counts[:, :, 0].astype(float) - counts[:, :, 1]).sum(-1)
    bits = np.column_stack((training & 1, training >> 1))
    middle = sum(delta[: len(bits)][bits == i].mean() for i in (0, 1)) / 2
    return delta < middle


def assess(raw, seed, reference_c, noise_c, *, marked=False):
    """No generated samples or simulated routing in the measurement path."""
    if seed not in SEEDS and not (marked and seed in (220000, 220100, 220200)):
        raise ValueError("Unknown schedule")

    def field(name, shape, kind):
        a = np.asarray(raw[name])
        if a.shape != shape or a.dtype.kind not in kind or not np.isfinite(a).all():
            raise ValueError(f"Invalid {name}")
        return a

    shape = (j.N, 2, 2, c.WIDTH)
    counts = field("counts_e", shape, "fiu")
    clip = field("clipped", shape, "b")
    if not np.array_equal(field("crc32", (j.N, 2), "iu"), pm.frame_checksums(counts, clip)):
        raise ValueError("Changed frame payload")
    ids = field("frame_id", (j.N, 2), "iu")
    if not np.all(ids == np.arange(j.N)[:, None]):
        raise ValueError("Missing or mismatched record")
    start = field("start_s", (j.N, 2), "f")
    times = np.arange(j.N)[:, None] * j.CLOCK["period_s"] + np.array([0, c.WIDTH * c.DT + c.GAP])
    if np.max(abs(start - start[0, 0] - times)) > c.DT / 2:
        raise ValueError("Slot timing mismatch")
    sent = field("sent_port", (j.N,), "i")
    if not np.isin(sent, [-1, 0, 1]).all():
        raise ValueError("Invalid dispatch")
    active, uncertain = bench.measure(field("edges_c", (j.N, 2, 2), "f"), reference_c, noise_c)
    code = prior.schedule(seed)
    pred, enabled = pm.decode(counts, clip, code[: c.TRAIN])
    # Individual identities are visible on an inert fixture even when parity is unchanged.
    locations = site_bits(counts, code[: c.TRAIN])
    actual = np.column_stack((code & 1, code >> 1))
    wrong_site = (locations != actual).any(1)
    if marked:
        from franklin_nano.simulation.optical_link import slot_marker

        enabled &= slot_marker.verify(counts, seed)
    expected = np.isin(code, (1, 2))
    dispatched = sent >= 0
    bad = uncertain.any(1) | (active != (sent[:, None] == np.arange(2))).any(1)
    bad |= dispatched & (wrong_site | ~enabled | (sent != pred) | (sent != expected))
    bad[: c.TRAIN] |= dispatched[: c.TRAIN]
    good = dispatched & ~bad
    check = float(good[j.CHECK].mean())
    hits = int(good[j.HOLD].sum())
    lower = prior.m.timing.interval(hits, j.N - c.CAL)["lower"]
    return dict(
        source="external/unverified",
        physical_validation=False,
        physical_test_ready=False,
        calibration_fraction=check,
        attempts=j.N - c.CAL,
        correct=hits,
        wrong_site_records=int(wrong_site[j.HOLD].sum()),
        parity_correct=int((pred[j.HOLD] == expected[j.HOLD]).sum()),
        lower=lower,
        faults=int(bad.sum()),
        clipped=int(clip.sum()),
        review_candidate=bool(check >= 0.95 and lower >= 0.95 and not bad.any() and not clip.any()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS + (220000, 220100, 220200))
    p.add_argument("--reference-c", type=float, nargs=2, required=True)
    p.add_argument("--noise-c", type=float, required=True)
    args = p.parse_args()
    with np.load(args.npz, allow_pickle=False) as raw:
        result = assess(
            raw, args.seed, args.reference_c, args.noise_c, marked=args.seed not in SEEDS
        )
    print(
        json.dumps(
            dict(
                result,
                seed=args.seed,
                reference_c=args.reference_c,
                noise_c=args.noise_c,
                capture_sha256=prior.m.pc.digest(args.npz),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
