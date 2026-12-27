"""Same-record front end and delayed-light check for an inert optical surrogate."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import fixture16 as f
from . import matched as m

BINS = 100
GAP = m.temporal.GAP
BANK = replace(m.guarded.BANK, centers=2000)


def delayed(raw, b, t, spec):
    """Paired read-minus-dark contrast after subtracting matched blank rows."""
    x = raw["delayed_e"]
    gap = raw["delay_s"]
    n = spec["rows"]
    if (
        x.shape != (n, BINS)
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        or np.any(x >= t.well_e)
        or gap.shape != (n,)
        or gap.dtype.kind not in "fiu"
        or not np.allclose(gap, GAP, rtol=1e-9, atol=0)
    ):
        raise ValueError("Invalid delayed observation or gap")
    totals = x.sum(1, dtype=float)
    slots = np.empty((b.values["trials"], 2, 2, 2, 2))
    for row, val in zip(m.pc.schedule(b), totals, strict=True):
        slots[row[:5]] = val
    net = slots[:, 1] - slots[:, 0]
    samples = (net[:, :, 1] - net[:, :, 0]).mean(1)
    result = []
    for cmd, v in enumerate(samples.T):
        avg = float(v.mean())
        sem = float(v.std(ddof=1) / np.sqrt(v.size))
        result.append(
            dict(command=cmd, mean_e=avg, sem_e=sem, resolved=bool(sem > 0 and avg > 5 * sem))
        )
    return result


def simulate_tail(b, t, budget, spec, seed, background_fraction, *, empty=False):
    """Thin delayed photons into disjoint time bins after the final optical sample."""
    if not 0 <= background_fraction <= 1:
        raise ValueError("Invalid background fraction")
    rng = np.random.default_rng(seed)
    _, present, _, read, _, voltage = np.asarray(list(m.pc.schedule(b))).T
    live = read * present
    exposure = (np.cumsum(live) - live) * spec["optical_window_s"]
    survival = np.exp(
        -exposure * b.values["reporter_bleach_yield"] * budget["absorptions_per_reporter_s"]
    )
    shape = 1 + m.duplex.contrast(voltage, b.device, replace(t, response_s=0))
    photons = live * survival * shape * budget["memory_input_per_bin"]
    if empty:
        photons.fill(0)
    # Constant flux over the full stationary write has a one-step analytic solution.
    p = BANK.occupation((photons * spec["optical_samples"])[:, None], spec["optical_window_s"])
    detect = budget["detection_fraction"] * budget["image_fractions"][0]
    prob = BANK.delayed(p, GAP, BINS * t.exposure_s, detect)
    pending = rng.binomial(BANK.centers, prob)
    x = rng.poisson(t.background_e * background_fraction, (len(p), BINS))
    for j in range(BINS):
        ratio = np.expm1(-t.exposure_s / BANK.lifetime_s) / np.expm1(
            -(BINS - j) * t.exposure_s / BANK.lifetime_s
        )
        k = rng.binomial(pending, min(1.0, ratio))
        pending -= k
        x[:, j] += k
    if pending.any() or np.any(x >= t.well_e):
        raise ValueError("Saturation or photon accounting error")
    return dict(delayed_e=x + rng.normal(0, t.read_noise_e, x.shape), delay_s=np.full(len(p), GAP))


def assess(raw, dummy, b, t, spec, *, synthetic):
    report = f.score(raw, dummy, b, t, spec, synthetic=synthetic)
    checks = delayed(raw, b, t, spec)
    report.update(
        late=checks, joint_screen=report["fixture_screen"] and all(v["resolved"] for v in checks)
    )
    return report


def analyse(folder, path, dummy):
    manifest = f.verify(folder)
    b, t, _, spec = f.fixture()
    with np.load(path, allow_pickle=False) as raw:
        if raw["manifest_sha256"].shape != () or raw["manifest_sha256"].item() != manifest:
            raise ValueError("Wrong acquisition plan")
        report = assess(raw, dummy, b, t, spec, synthetic=False)
    return dict(
        **report,
        raw_sha256=m.pc.digest(path),
        dummy_sha256=m.pc.digest(dummy),
        manifest_sha256=manifest,
    )


def rehearse():
    manifest = f.verify(f.KIT)
    b, t, budget, spec = f.fixture()
    rows = []
    for seed in (164000, 164100, 164200):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dummy.csv"
            raw, dummy = f.simulate(b, t, budget, spec, seed)
            m.write_dummy(path, dummy)
            for i, (factor, empty) in enumerate(
                ((1.0, False), (1 / 16, False), (1 / 64, False), (1 / 64, True))
            ):
                raw.update(simulate_tail(b, t, budget, spec, seed + i + 1, factor, empty=empty))
                result = assess(raw, path, b, t, spec, synthetic=True)
                rows.append(
                    dict(
                        seed=seed,
                        tail_seed=seed + i + 1,
                        background_fraction=factor,
                        empty=empty,
                        fixture_screen=result["fixture_screen"],
                        late=result["late"],
                        joint_screen=result["joint_screen"],
                    )
                )
                print(
                    seed,
                    factor,
                    empty,
                    result["fixture_screen"],
                    result["joint_screen"],
                    flush=True,
                )
            del raw
    m.temporal.save(
        "joint16",
        dict(
            candidate="16",
            manifest_sha256=manifest,
            bank=asdict(BANK),
            bins=BINS,
            gap_s=GAP,
            assumed_gate_sd_c=2e-17,
            physical_test_ready=False,
            results=rows,
        ),
        [
            Path(__file__),
            Path(f.__file__),
            Path(m.__file__),
            m.BASE,
            m.FIXTURE,
            f.KIT / "manifest.json",
            *[Path(x.__file__) for x in (m.pc, m.duplex, m.afterglow, m.temporal, m.guarded)],
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["rehearse", "analyse"])
    parser.add_argument("--kit", type=Path, default=f.KIT)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--dummy", type=Path)
    args = parser.parse_args()
    if args.action == "rehearse":
        rehearse()
    else:
        if not args.raw or not args.dummy:
            parser.error("Analysis requires --raw and --dummy")
        result = analyse(args.kit, args.raw, args.dummy)
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result["joint_screen"] else 1)
