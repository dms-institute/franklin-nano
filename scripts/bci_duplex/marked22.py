"""Replay a two-site optical timing marker through external recording and inert loads."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import slot_marker as marker

from . import capture21 as capture
from . import prompt21 as p
from .prompt21 import bench, c, j, m, pm, prior

SEEDS = (220000, 220100, 220200)
H = j.HOLD


def record(b, t, z, waves, seed, mode):
    code = prior.schedule(seed)
    x = prior.inputs(waves, seed, code, mode)
    tags = marker.pattern(j.N, c.WIDTH, seed)
    perm = np.random.default_rng(seed + 33).permutation(j.N - c.CAL)
    if mode == "before_light":
        x[H, 0] = x[H, 0][perm]
    # Exactly one beam on in each bin. Mean over site positions is a reduced model.
    power = t.beam()
    dose = tags * power[0] + (1 - tags) * power[1]
    if mode == "flat":
        dose[H] = power.mean()
    beta = b.values["reporter_bleach_yield"] * z["absorptions_per_reporter_s"] * c.DT
    survival = np.exp(-beta * (np.cumsum(dose.transpose(2, 0, 1, 3).reshape(2, -1), axis=1)))
    dose *= survival.reshape(2, j.N, 2, c.WIDTH).transpose(1, 2, 0, 3)
    # A static one-RMS image displacement, opposite in each port's local coordinates.
    shift = b.values["drift_rms_m"]
    left, right = [
        m.duplex.brightness(b.device, b.scope, z["unit_diameter_m"], t, drift_m=d)["direct_e"]
        for d in (shift, -shift)
    ]
    mix = np.array([left, right[::-1]]).T
    rng = np.random.default_rng(seed + 2)
    raw = rng.poisson(mix @ (dose * x) + t.background_e)
    y = np.minimum(raw, t.well_e) + rng.normal(0, t.read_noise_e, raw.shape)
    clip = raw >= t.well_e
    if mode == "replay":
        y[H, 0] = y[H, 0][perm]
        clip[H, 0] = clip[H, 0][perm]
    if mode == "swap":
        y[H] = y[H, :, ::-1].copy()
        clip[H] = clip[H, :, ::-1].copy()
    pred, accept = pm.decode(y, clip, code[: c.TRAIN])
    valid = marker.verify(y, seed)
    armed = accept & valid
    q = np.array(list(m.charge(b, z).values()))
    route = replace(
        t, background_e=t.background_e * 4, leakage_e=t.leakage_e * 4, exposure_s=4 * c.DT
    )
    cfg = dict(tile=asdict(route), budget=z)
    sent_port = np.full(j.N, -1)
    edges = np.random.default_rng(seed + 42).normal(0, bench.SD, (j.N, 2, 2))
    qualified = True
    for rows, offset in ((j.CHECK, 20), (H, 10)):
        d = pred[rows].astype(int)
        out, sent, trip = c.dispatch(
            cfg,
            d,
            armed[rows] & qualified,
            None,
            seed + offset,
            "late" if rows == H and mode == "late" else "stable",
            capture=True,
        )
        flux = out.astype(float) + z["command_neighbor_ratio"] * out[:, ::-1]
        signal = flux[:, :, None] * q
        if mode == "edge_loss" and rows == H:
            signal[:, :, 1] = 0
        active, amb = bench.measure(edges[rows] + signal, q, bench.SD)
        alarm = (
            trip | amb.any(1) | (active != (sent[:, None] & (d[:, None] == np.arange(2)))).any(1)
        )
        clear = np.r_[True, np.logical_and.accumulate(~alarm)[:-1]]
        edges[rows] += signal * clear[:, None, None]
        sent_port[rows] = np.where(sent & clear, d, -1)
        if rows == j.CHECK:
            correct = (
                capture.site_bits(y, code[: c.TRAIN])[rows]
                == np.column_stack((code[rows] & 1, code[rows] >> 1))
            ).all(1)
            qualified = bool(not alarm.any() and sent.mean() >= 0.95 and correct[sent].all())
    raw = dict(
        counts_e=y,
        clipped=clip,
        frame_id=np.repeat(np.arange(j.N)[:, None], 2, axis=1),
        crc32=pm.frame_checksums(y, clip),
        edges_c=edges,
        sent_port=sent_port,
        start_s=np.arange(j.N)[:, None] * j.CLOCK["period_s"] + [0, c.WIDTH * c.DT + c.GAP],
    )
    result = capture.assess(raw, seed, q, bench.SD, marked=True)
    result.update(
        source="simulation",
        seed=seed,
        mode=mode,
        marker_rejections=int((~valid[H]).sum()),
        sent=int((sent_port[H] >= 0).sum()),
        qualified=qualified,
        survival=float(survival.min()),
    )
    return result, raw


def run():
    b, base = m.design()
    t = replace(
        base,
        side=16,
        spacing_m=5e-6,
        command_sigma_m=base.command_sigma_m * 5 / 11,
        memory_fraction=0.0,
    )
    z = m.optics(b, t)
    t = replace(
        t,
        leakage_e=t.leakage_e
        * z["command_intercepted_w"][0]
        / m.optics(b, base)["command_intercepted_w"][0],
    )
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    rows = []
    for seed in SEEDS:
        for mode in (
            "normal",
            "replay",
            "swap",
            "flat",
            "before_light",
            "loss",
            "blank",
            "double",
            "edge_loss",
            "late",
        ):
            r, raw = record(b, t, z, waves, seed, mode)
            if mode == "normal" and seed == SEEDS[0]:
                np.savez_compressed(m.ROOT / "marked22_synthetic.npz", **raw)
            rows.append(r)
            print(
                seed, mode, r["sent"], r["correct"], r["faults"], r["marker_rejections"], flush=True
            )
    m.temporal.save(
        "marked22",
        dict(
            candidate="22",
            source="simulation",
            physical_test_ready=False,
            scope="Inert two-site serial replay with patterned illumination",
            tile=asdict(t),
            budget=z,
            noise_c=bench.SD,
            reference_c=list(m.charge(b, z).values()),
            fixture_period_s=b.values["frame_period_s"],
            required_period_s=c.DT,
            fixture_timing_ok=bool(max(b.values["frame_period_s"], b.values["exposure_s"]) <= c.DT),
            unmeasured=b.unmeasured,
            rows=rows,
        ),
        [
            Path(__file__),
            m.FIXTURE,
            m.PROFILES,
            m.BASE,
            m.ROOT / "marked22_synthetic.npz",
            *[
                Path(mod.__file__)
                for mod in (
                    marker,
                    capture,
                    p,
                    prior,
                    c,
                    j,
                    pm,
                    m,
                    m.duplex,
                    m.temporal,
                    bench,
                    m.pc,
                    m.guarded,
                    m.route_check,
                    m.return_check,
                    m.timing,
                )
            ],
        ],
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
