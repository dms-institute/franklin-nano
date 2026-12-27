"""Replay discrete-site stimulation, emission and dual-view decoding offline."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import copy_capture, copy_layout, dual_frame

from . import dual53 as d
from .dual53 import r, s


def prepare():
    inputs = [r.root / name for name in ("layout57.json", "optics49.json", "timing36.json")]
    layout, fit, timing = map(s.c.r.audit, inputs)
    manifest = r.root / "receiver35" / "manifest.json"
    ref = json.loads(manifest.read_bytes())
    if str(manifest) not in timing["source_sha256"] or ref["kit_sha256"] != timing["kit_sha256"]:
        raise ValueError("Calibration mismatch")
    geo = s.c.r.audit(s.tr.MODEL)
    b, t, intensity = s.r.sim.tr.design()
    z = s.r.m.optics(b, t)
    xy = copy_layout.lattice(layout["copies_per_site"]) * layout["pitch_m"]
    radius = layout["radius_m"]
    beam = copy_layout.illumination(xy, radius, t, 16)
    np.testing.assert_allclose(beam, layout["beam"], rtol=1e-12, atol=0)
    read = geo["matched_read"]
    catalog = list(s.tr.cases(t, beam * layout["command_multiplier"]))
    drive = (
        np.vstack([cmd for _, _, _, cmd in catalog]) + read * intensity * s.c.READ_SPECTRAL_RATIO
    )
    truth, voltage = s.tr.solve(drive, b.device.membrane_area_m2, t.exposure_s, 4)
    drift = b.values["drift_rms_m"]
    offset = (t.spacing_m - s.c.PATCH_DIAMETER_M) / 2
    errors = []

    def matrix(delta):
        cols = []
        for sign in (1, -1):
            args = (b.scope, t, xy, radius, sign * delta)
            fine = copy_capture.capture(*args)
            coarse = copy_capture.capture(*args, order=4, step=40e-9)
            errors.append(float(abs(fine - coarse).max()))
            cols.append(fine[::sign])
        return np.array(cols).T * z["detection_fraction"] * z["emitted_per_bin"]

    nominal = matrix(0)
    views = [matrix(drift), matrix(drift + offset)]
    if max(errors) > 5e-4:
        raise ArithmeticError("Unresolved detector integral")
    blank = np.full((2, 2, 256), t.background_e)
    blank[1] += t.leakage_e
    cal = dict(ref, read=read, mixing=nominal * 2 * 0.85 / 0.5)
    weights = np.array(fit["weights"])
    return (
        inputs,
        manifest,
        b,
        t,
        z,
        read,
        catalog,
        truth,
        voltage,
        views,
        offset,
        errors,
        blank,
        cal,
        weights,
        fit,
    )


def run():
    (
        inputs,
        manifest,
        b,
        t,
        z,
        read,
        catalog,
        truth,
        voltage,
        views,
        offset,
        errors,
        blank,
        cal,
        weights,
        fit,
    ) = prepare()
    rows = []
    totals = Counter()
    peak = 0
    samples = []
    squares = 0.0
    size = 0
    for i, (gain, site, mode, cmd) in enumerate(catalog):
        if gain not in (0.9, 1.1) and mode != "quiet":
            continue
        pair = slice(2 * i, 2 * i + 2)
        events = [a.tolist() for a in truth[pair]]
        emission = s.emission(b, t, z, read, cmd, voltage[pair])
        base = cmd / (s.c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0])
        ids = np.arange(cmd.shape[1])
        invalid = np.zeros((2, 2, len(ids)), bool)
        for k in range(4):
            phases = np.array([k, k + 1]) / 4
            ends = (ids[None, :] + phases[:, None]) * t.exposure_s

            def expose(x, phase):
                return x if phase == 1 else s.c.rx.exposures(x, phase)

            pickup = [expose(base, q) for q in phases]
            signals = [expose(mat @ emission, q) for mat, q in zip(views, phases, strict=True)]
            for rep in range(8):
                frames = []
                blanks = []
                for view in range(2):
                    rng = np.random.default_rng([540000, i, k, 85, rep, view + 1])
                    params = ((1, 0.85, 0.0), t.read_noise_e, t.well_e)
                    dark, _ = d.acquire(rng, 0.0, blank, *params)
                    frame, value = d.acquire(
                        rng, signals[view], t.background_e + t.leakage_e * pickup[view], *params
                    )
                    peak = max(peak, value)
                    frames.append(frame)
                    blanks.append(dark)
                counts, end = dual_frame.merge(
                    frames, [ids, ids], ends, invalid, ("AB", "AB"), t.exposure_s, ids
                )
                calls = r.weighted(
                    counts,
                    np.mean(pickup, axis=0),
                    np.sum(blanks, axis=0),
                    cal,
                    end,
                    weights,
                    fit["threshold_v"],
                )
                decoded = r.raw_voltage(
                    counts, np.mean(pickup, axis=0), np.sum(blanks, axis=0), cal
                )
                phase = phases.mean()
                target = phase * voltage[pair, 1:] + (1 - phase) * voltage[pair, :-1]
                error = decoded - target
                squares += float(np.sum(error**2))
                size += error.size
                if k == rep == 0:
                    for port in range(2):
                        samples.extend(
                            (i, port, port * t.spacing_m, time, est, actual)
                            for time, est, actual in zip(
                                end[1:], decoded[port], target[port], strict=True
                            )
                        )
                score = r.score(events, calls)
                totals.update(score)
                rows.append(
                    dict(
                        case=i,
                        site=site,
                        gain=gain,
                        voltage_rmse_v=float(np.sqrt(np.mean(error**2))),
                        mode=mode,
                        phase=k / 4,
                        rep=rep,
                        truth_s=events,
                        calls_s=calls,
                        score=score,
                    )
                )
    sample = r.root / "discrete58.csv"
    with sample.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["case", "port", "site_x_m", "last_frame_end_s", "decoded_v", "mean_exposure_v"]
        )
        writer.writerows(samples)
    report = dict(
        voltage_rmse_v=(squares / size) ** 0.5,
        voltage_samples=size,
        source="synthetic discrete projection",
        physical_test_ready=False,
        seed=540000,
        offset_m=offset,
        skew_s=t.exposure_s / 4,
        deadline_s=r.LIMIT,
        peak_e=peak,
        max_capture_error=max(errors),
        totals=totals,
        rows=rows,
    )
    s.r.m.temporal.save(
        "discrete58",
        report,
        [
            *inputs,
            sample,
            manifest,
            s.tr.MODEL,
            Path(__file__),
            Path(copy_capture.__file__),
            Path(copy_layout.__file__),
            Path(d.__file__),
            Path(r.__file__),
            Path(s.__file__),
            Path(dual_frame.__file__),
        ],
    )
    print(totals, peak, max(errors))


if __name__ == "__main__":
    run()
