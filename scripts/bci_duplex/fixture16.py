"""Offline single-article fixture. No instrument access or biological outputs."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import matched as m

pc = m.pc
KIT = m.ROOT / "fixture16"
REPEATS = 64
SAMPLES = 5
FILES = ("schedule.csv", "dummy.csv", "fixture.json", "README.md")
GUIDE = Path("docs/bci-fixture16.md")


def fixture():
    b, t = m.design()
    t = replace(t, side=1)
    budget = m.optics(b, t)
    duration = t.exposure_s * REPEATS * SAMPLES
    if duration > m.PULSE or not math.isclose(SAMPLES * t.exposure_s, pc.GATE_S):
        raise ValueError("Inconsistent gate timing")
    n = len(pc.CONDITIONS) * b.values["trials"]
    q = m.charge(b, budget)
    spec = dict(
        candidate="16",
        source="plan",
        physical_validation=False,
        scope="One immobilized inert article",
        article=asdict(t),
        fixture_sha256=pc.digest(m.FIXTURE),
        baseline_sha256=pc.digest(m.BASE),
        sample_period_s=t.exposure_s,
        rows=n,
        schedule_seed=b.values["seed"],
        read_wavelength_m=budget["read_wavelength_m"],
        emission_wavelength_m=b.scope.emission_wavelength_m,
        numerical_aperture=b.scope.numerical_aperture,
        pulse_wavelength_m=b.values["pulse_wavelength_m"],
        command_duration_s=m.PULSE,
        optical_samples=REPEATS * SAMPLES,
        current_samples=SAMPLES,
        optical_window_s=duration,
        edge_window_s=pc.GATE_S,
        read_on_s=n // 2 * duration,
        article_read_s=n // 4 * duration,
        read_energy_at_article_j=n // 4 * duration * budget["read_power_intercepted_w"],
        command_energy_at_article_j=n // 4 * m.PULSE * budget["command_intercepted_w"][0],
        charge_targets_c=q,
        detector_well_e=t.well_e,
        max_dummy_sd_c=0.10 * abs(q["on_charge_c"]) * math.sqrt(b.values["trials"] / 2) / 5,
    )
    return b, t, budget, spec


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def prepare(folder):
    b, _, _, spec = fixture()
    folder.mkdir(exist_ok=False)
    pc.write_table(folder / "schedule.csv", b)
    m.write_dummy(folder / "dummy.csv", m.dummy_rows(b, spec["charge_targets_c"]))
    save(folder / "fixture.json", spec)
    (folder / "README.md").write_bytes(GUIDE.read_bytes())
    hashes = {k: pc.digest(folder / k) for k in FILES}
    save(folder / "manifest.json", hashes)
    return hashes


def verify(folder):
    with TemporaryDirectory() as tmp:
        expected = prepare(Path(tmp) / "expected")
    if json.loads((folder / "manifest.json").read_text()) != expected or any(
        pc.digest(folder / k) != v for k, v in expected.items()
    ):
        raise ValueError("Changed fixture plan")
    return pc.digest(folder / "manifest.json")


def table(raw, b, t, spec, *, synthetic):
    """Collapse 64 contiguous optical windows only. Each edge occurs exactly once."""
    n = spec["rows"]
    length = spec["optical_samples"]

    def array(key, shape):
        x = raw[key]
        if x.shape != shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key}")
        return x

    if not np.array_equal(array("row_id", (n,)), np.arange(n)):
        raise ValueError("Unexpected row order")
    if not math.isclose(float(array("sample_period_s", ())), t.exposure_s, rel_tol=1e-10):
        raise ValueError("Unexpected sample period")
    if any(array(key, (n,)).any() for key in ("clipped", "dropped")):
        raise ValueError("Clipped or dropped observation")
    sync = array("sync_error_s", (n,))
    if np.any(abs(sync) > t.exposure_s):
        raise ValueError("Lost synchronization")
    counts = array("detected_e", (n, length))
    if np.any(counts >= t.well_e):
        raise ValueError("Detector saturated")
    voltage = array("voltage_v", (n, length))
    expected = np.array([row[-1] for row in pc.schedule(b)])
    if np.any(abs(voltage - expected[:, None]) > 0.01 * np.ptp(b.device.calibration_voltage_v)):
        raise ValueError("Unstable reference")
    name = raw["article_id"]
    if name.shape != () or name.dtype.kind != "U" or not name.item().strip():
        raise ValueError("Missing article identifier")
    identity = name.item().strip()
    if not synthetic and identity.lower().startswith(("synthetic", "sim-", "blank")):
        raise ValueError("Rehearsals cannot serve as captures")
    if synthetic and identity != "synthetic":
        raise ValueError("Incorrect rehearsal identifier")
    optical = counts.sum(axis=1, dtype=float) / REPEATS
    edges = [
        array(k, (n, SAMPLES)).sum(axis=1, dtype=float) * t.exposure_s
        for k in ("on_current_a", "off_current_a")
    ]
    means = voltage.mean(1)
    samples = iter(zip(means, sync, optical, *edges, strict=True))

    def observe(row):
        v, skew, e, on, off = next(samples)
        return (identity if row[1] else "blank", v, pc.GATE_S, skew, 0, 0, e, on, off)

    return observe


def score(raw, dummy, b, t, spec, *, synthetic):
    checks = pc.dummy_check(dummy, b, spec["charge_targets_c"])
    with TemporaryDirectory() as tmp:
        capture = Path(tmp) / "averages.csv"
        pc.write_table(capture, b, table(raw, b, t, spec, synthetic=synthetic))
        paired = pc.score(capture, b)
    return dict(
        source="simulation" if synthetic else "external/unverified",
        physical_validation=False,
        physical_test_ready=False,
        dummy=checks,
        **paired,
        fixture_screen=all(x["resolved"] for x in checks.values())
        and paired["all_contrasts_resolved"],
    )


def simulate(b, t, budget, spec, seed, *, sd=2e-17, flat=False):
    rng = np.random.default_rng(seed)
    rows = np.asarray(list(pc.schedule(b)))
    _, present, _, read, command, v = rows.T
    n = len(rows)
    k = spec["optical_samples"]
    contrast = m.duplex.contrast(v, b.device, replace(t, response_s=0))
    rate = b.values["reporter_bleach_yield"] * budget["absorptions_per_reporter_s"]
    active = present * read
    elapsed = (np.cumsum(active) - active) * spec["optical_window_s"]
    signal = (
        active * budget["direct_e"][0] * (1 if flat else 1 + contrast) * np.exp(-rate * elapsed)
    )
    mu = t.background_e + t.leakage_e * command + signal
    x = rng.poisson(mu[:, None], (n, k)).astype(float)
    clipped = (x >= t.well_e).any(1)
    x += rng.normal(0, t.read_noise_e, x.shape)
    raw = dict(
        article_id=np.asarray("synthetic"),
        row_id=np.arange(n),
        sample_period_s=np.array(t.exposure_s),
        voltage_v=np.broadcast_to(v[:, None], x.shape),
        detected_e=x,
        clipped=clipped.astype(int),
        dropped=np.zeros(n),
        sync_error_s=np.zeros(n),
    )
    for edge in ("on", "off"):
        charge = spec["charge_targets_c"][edge + "_charge_c"]
        weights = np.exp(-np.arange(SAMPLES) * t.exposure_s / budget["tau_s"])
        ideal = (present * command)[:, None] * charge * weights / weights.sum()
        raw[edge + "_current_a"] = (
            ideal + rng.normal(0, sd / math.sqrt(SAMPLES), ideal.shape)
        ) / t.exposure_s
    return raw, m.dummy_rows(b, spec["charge_targets_c"], rng, sd)


def rehearse(folder):
    manifest = verify(folder)
    b, t, budget, spec = fixture()
    results = []
    for seed, noise, flat in [
        (163000, 2e-17, False),
        (163100, 2e-17, False),
        (163200, 2e-17, False),
        (163300, 1e-16, False),
        (163400, 2e-17, True),
    ]:
        with TemporaryDirectory() as tmp:
            raw, rows = simulate(b, t, budget, spec, seed, sd=noise, flat=flat)
            path = Path(tmp) / "dummy.csv"
            m.write_dummy(path, rows)
            result = score(raw, path, b, t, spec, synthetic=True)
            del raw
        print(
            seed,
            noise,
            flat,
            result["fixture_screen"],
            sum(v["resolved"] for v in result["contrasts"].values()),
            flush=True,
        )
        results.append(dict(seed=seed, assumed_gate_sd_c=noise, flat=flat, **result))
    m.temporal.save(
        "fixture16_rehearsal",
        dict(candidate="16", manifest_sha256=manifest, results=results),
        [
            Path(__file__),
            Path(m.__file__),
            Path(pc.__file__),
            m.BASE,
            m.FIXTURE,
            folder / "manifest.json",
            *[folder / name for name in FILES],
        ],
    )


def analyse(folder, raw_path, dummy):
    manifest = verify(folder)
    b, t, _, spec = fixture()
    with np.load(raw_path, allow_pickle=False) as raw:
        if raw["manifest_sha256"].shape != () or raw["manifest_sha256"].item() != manifest:
            raise ValueError("Capture has wrong fixture identity")
        result = score(raw, dummy, b, t, spec, synthetic=False)
    return dict(
        **result,
        raw_sha256=pc.digest(raw_path),
        dummy_sha256=pc.digest(dummy),
        manifest_sha256=manifest,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "rehearse", "analyse"])
    parser.add_argument("--kit", type=Path, default=KIT)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--dummy", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        prepare(args.kit)
    elif args.action == "rehearse":
        rehearse(args.kit)
    else:
        if not args.raw or not args.dummy:
            parser.error("Analysis requires --raw and --dummy")
        report = analyse(args.kit, args.raw, args.dummy)
        print(json.dumps(report, indent=2, allow_nan=False))
        raise SystemExit(0 if report["fixture_screen"] else 1)
