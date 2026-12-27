"""Replay two inert detector streams before reviewing a paired51 event export."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import dual_frame

from . import paired51, preflight44
from .dual53 import r, s

EXAMPLE = Path("docs/bci-bench50/synthetic51.json")
ROOT = r.root / "raw56"


def calibration():
    fit = s.c.r.audit(r.root / "optics49.json")
    timing = s.c.r.audit(r.root / "timing36.json")
    manifest = r.root / "receiver35" / "manifest.json"
    ref = json.loads(manifest.read_bytes())
    if str(manifest) not in timing["source_sha256"] or ref["kit_sha256"] != timing["kit_sha256"]:
        raise ValueError("Calibration mismatch")
    geo = s.c.r.audit(s.tr.MODEL)
    b, t, _ = s.r.sim.tr.design()
    if (
        b.scope.optical_transmission != 0.5
        or t.memory_fraction != 0.2
        or ref["sample_s"] != t.exposure_s
    ):
        raise ValueError("Changed optics")
    gain = 2 * 0.85 / b.scope.optical_transmission
    ref.update(
        mixing=np.array(geo["matched_mixing"]) * gain / (1 - t.memory_fraction),
        read=geo["matched_read"],
    )
    return ref, np.asarray(fit["weights"]), fit["threshold_v"], t


def layout(cal):
    ref, w, _, _ = cal
    pre = r.timing.QUIET + len(w)
    dt = ref["sample_s"]
    periods = round(0.1 / dt)
    if not np.isclose(periods * dt, 0.1, atol=1e-12, rtol=0):
        raise ValueError("Block does not fit clock")
    return pre, np.arange(pre + periods), dt


def decode(raw, cal):
    ref, w, level, t = cal
    pre, ids, dt = layout(cal)
    frames = raw["counts_e"]
    ends = raw["ends_s"]
    counts, end = dual_frame.merge(frames, raw["ids"], ends, raw["invalid"], raw["ports"], dt, ids)
    if (
        ends.dtype.kind != "f"
        or np.any(abs(ends[:, pre]) >= dt)
        or not 0 <= end[pre] + r.timing.LATENCY < dt
    ):
        raise ValueError("Incorrect block origin")
    blank = raw["blank_e"]
    monitor = raw["pickup"]
    for array, shape in ((blank, (2, 2, 2, 256)), (monitor, frames.shape)):
        if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError("Invalid blank or pickup")
    flags = raw["blank_invalid"]
    if (
        flags.shape != blank.shape
        or flags.dtype.kind != "b"
        or flags.any()
        or max(blank.max(), frames.max()) >= t.well_e
    ):
        raise ValueError("Invalid or saturated detector")
    if monitor.min() < 0 or monitor[:, :, 1 : r.timing.QUIET + 1].max() > 0.05:
        raise ValueError("Invalid monitor or preamble")
    # Each view has its own measured leakage. Subtract before summing views.
    bg, on = blank.mean(axis=-1).transpose(1, 0, 2)
    leakage = monitor * (on - bg)[:, :, None]
    # Opposite gain errors in the two views can cancel in a summed preamble.
    for view in range(2):
        prefix = slice(1, r.timing.QUIET + 1)
        baseline = (frames[view, :, prefix] - leakage[view, :, prefix]).mean(1) - bg[view]
        scale = np.linalg.solve(ref["mixing"] / 2, baseline) / ref["read"]
        if not np.isfinite(scale).all() or np.any(abs(scale - 1) > 0.1):
            raise ValueError("Single-camera preamble outside calibration")
    counts -= np.sum(leakage, axis=0)
    calls = r.weighted(counts, np.zeros_like(counts), blank.sum(0, dtype=float), ref, end, w, level)
    return {port: [float(x * 1e6) for x in side] for port, side in zip("AB", calls, strict=True)}


def review(data, raw, cal):
    paired51.review(data)
    derived = copy.deepcopy(data)
    cameras = raw["camera_ids"]
    if (
        cameras.shape != (2,)
        or cameras.dtype.kind != "U"
        or len(set(cameras)) != 2
        or any(not x.strip() or x.strip() != x for x in cameras)
    ):
        raise ValueError("Distinct camera identities required")
    mismatches = []
    calls = {}
    for row in derived["records"]:
        key = row["order"] + "_" + row["command"]
        block = {
            k: raw[key + "_" + k]
            for k in (
                "counts_e",
                "ends_s",
                "ids",
                "ports",
                "invalid",
                "blank_e",
                "blank_invalid",
                "pickup",
            )
        }
        if not np.array_equal(raw[key + "_cameras"], cameras) or not np.array_equal(
            raw[key + "_clocks"], [data["clock_id"]] * 2
        ):
            raise ValueError("Camera or clock identity changed")
        actual = decode(block, cal)
        for port in "AB":
            claimed = row["calls_us"][port]
            if len(claimed) != len(actual[port]) or not np.allclose(
                claimed, actual[port], rtol=0, atol=1e-8
            ):
                mismatches.append([key, port])
        row["calls_us"] = calls[key] = actual
    result = paired51.review(derived)
    passed = (
        not mismatches
        and result["clean_pairs_25us"] == 6
        and not any(sum(x.values()) for x in result["quiet_calls"].values())
        and all(
            x["addressed_excludes_zero"] and not x["neighbor_excludes_zero"]
            for x in result["monitor"].values()
        )
    )
    return dict(
        result,
        camera_ids=cameras.tolist(),
        derived_calls_us=calls,
        disagreements=mismatches,
        screen_passed=passed,
    )


def check_manifest(data, manifest):
    """Require an explicit port mapping to the reviewed groups and exact files."""
    report = preflight44.review(manifest)
    if not report["document_links_consistent"]:
        raise ValueError("Incomplete article manifest")
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != report["manifest_sha256"]:
        raise ValueError("Manifest changed during review")
    packet = json.loads(content)
    groups = {item["group_id"]: item["article_ids"] for item in packet["groups"]}
    mapping = data.get("port_groups")
    if (
        not isinstance(mapping, dict)
        or set(mapping) != set("AB")
        or len(groups) != 2
        or set(mapping.values()) != set(groups)
        or any(data["article_ids"][port] not in groups[group] for port, group in mapping.items())
    ):
        raise ValueError("Port and article mismatch")
    expected = dict(
        manifest_sha256=report["manifest_sha256"],
        revision=packet["revision"],
        fixture_calibration_sha256=packet["documents"]["fixture_calibration"]["sha256"],
    )
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"Wrong {key}")
    return dict(
        **expected, port_groups=mapping, physical_test_ready=False, physical_validation=False
    )


def analyse(meta, path, manifest=None):
    content = meta.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    data = json.loads(content)
    links = {}
    if manifest is not None:
        if (
            digest in preflight44.archived_digests()
            or preflight44.digest(path) in preflight44.archived_digests()
        ):
            raise ValueError("Archived rehearsal supplied for article review")
        links["article_review"] = check_manifest(data, manifest)
    with np.load(path, allow_pickle=False) as raw:
        if raw["export_sha256"].shape != () or raw["export_sha256"].item() != digest:
            raise ValueError("Wrong paired export")
        result = review(data, raw, calibration())
    return dict(
        result,
        **links,
        export_sha256=digest,
        frames_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source="unverified offline replay",
    )


def rehearsal(folder):
    cal = calibration()
    ref, _, _, t = cal
    pre, ids, dt = layout(cal)
    data = json.loads(EXAMPLE.read_bytes())
    raw = dict(
        camera_ids=np.array(["synthetic-left", "synthetic-right"]),
        export_sha256=np.array(hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()),
    )
    for row in data["records"]:
        key = row["order"] + "_" + row["command"]
        ends = np.stack([(ids - pre) * dt, (ids - pre + 0.25) * dt])
        blank = np.full((2, 2, 2, 256), t.background_e * 1.7)
        blank[:, 1] += t.leakage_e * 1.7
        pickup = np.zeros((2, 2, len(ids)))
        if row["command"] != "off":
            pickup[:, "AB".index(row["command"]), pre + 80 : pre + 180] = 1
        # Deterministic instrument test pattern, not a neuron or a performance trial.
        signal = np.ones((2, len(ids)))
        for j, port in enumerate("AB"):
            ts = row["references_us"][port]
            if ts is not None:
                start = pre + round(ts * 1e-6 / dt)
                signal[j, start : start + 50] += 0.45
        signal *= ref["read"] * np.exp(-ids * ref["bleach"] * ref["read"])
        frames = (ref["mixing"] @ signal)[None] / 2 + 1.7 * (t.background_e + t.leakage_e * pickup)
        block = dict(
            cameras=raw["camera_ids"],
            clocks=np.array([data["clock_id"]] * 2),
            counts_e=frames,
            blank_e=blank,
            blank_invalid=np.zeros_like(blank, bool),
            ids=np.stack([ids, ids]),
            ends_s=ends,
            ports=np.array(["AB", "AB"]),
            pickup=pickup,
            invalid=np.zeros_like(frames, bool),
        )
        raw.update({key + "_" + k: v for k, v in block.items()})
    folder.mkdir(exist_ok=True)
    path = folder / "synthetic.npz"
    np.savez_compressed(path, **raw)
    result = analyse(EXAMPLE, path)
    (folder / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--export", type=Path)
    p.add_argument("--frames", type=Path)
    p.add_argument("--manifest", type=Path)
    a = p.parse_args()
    if a.rehearse:
        if a.export or a.frames or a.manifest:
            p.error("Rehearsal uses only built-in synthetic data")
        result = rehearsal(ROOT)
    elif a.export and a.frames:
        try:
            result = analyse(a.export, a.frames, a.manifest)
        except (ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
            p.error(str(exc))
    else:
        p.error("Specify --rehearse or both --export and --frames")
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["screen_passed"] else 1)
