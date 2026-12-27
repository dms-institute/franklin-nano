"""Compare external prompt memory, voltage reconstruction and offline dummy loads."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from franklin_nano.simulation.optical_link import prompt_memory as pm

from . import memory19 as prior
from .memory19 import bench, c, j, m

SEEDS = (210000, 210100, 210200)
H = j.HOLD


def voltage(b, t, z, seed):
    # Independent simultaneous random levels. Calibrate the inverse on settled plateaus.
    rng = np.random.default_rng(seed)
    levels = np.array([-0.065, 0.035])
    n = 5
    v = rng.uniform(*levels, (2, 2048))
    cal = np.repeat(levels, 256)
    ref = np.stack((cal, np.roll(cal, 128)))

    def record(u):
        light = 1 + m.duplex.contrast(np.repeat(u, n, axis=-1), b.device, t)
        y, clip = pm.observe(light, t, z, rng)
        return y.reshape(2, -1, n).mean(-1), clip.reshape(2, -1, n).any(-1)

    r, rc = record(ref)
    settled = np.arange(len(cal)) % 128 >= 64
    if rc.any():
        raise ValueError("Clipped reference")
    fit = np.linalg.lstsq(
        np.vstack([r[:, settled], np.ones(settled.sum())]).T, ref[:, settled].T, rcond=None
    )[0]
    y, clip = record(v)
    estimated = (np.vstack([y, np.ones(v.shape[1])]).T @ fit).T
    return dict(
        rmse_v=float(np.sqrt(np.mean((estimated - v) ** 2))),
        clipped=int(clip.sum()),
        constant_midpoint_rmse_v=float(np.sqrt(np.mean((v - levels.mean()) ** 2))),
    )


def trial(t, z, q, waves, seed, mode, multiplier):
    code = prior.schedule(seed)
    x = prior.inputs(waves, seed, code, mode)
    y, clip = pm.observe(x, t, z, np.random.default_rng(seed + 2))
    ids = np.arange(j.N)
    saved = pm.frame_checksums(y, clip)
    if mode in ("shuffle", "stale_payload", "before_capture"):
        idx = np.random.default_rng(seed + 3).permutation(j.N - c.CAL)
        if mode == "shuffle":
            ids[H] = ids[H][idx]
            saved[H, 0] = saved[H, 0][idx]
        y[H, 0] = y[H, 0][idx]
        clip[H, 0] = clip[H, 0][idx]
    if mode == "before_capture":
        saved = pm.frame_checksums(y, clip)
    valid = (saved == pm.frame_checksums(y, clip)).all(1)
    pred, accept = pm.decode(y, clip, code[: c.TRAIN])
    truth = np.isin(code[H], (1, 2))
    ok = pred[H] == truth
    armed = accept[H] & valid[H] & (ids[H] == np.arange(c.CAL, j.N))
    port = pred[H, None] == np.arange(2)
    route = replace(
        t,
        background_e=t.background_e * multiplier,
        leakage_e=t.leakage_e * multiplier,
        exposure_s=t.exposure_s * multiplier,
    )
    cfg = dict(tile=asdict(route), budget=z)
    # An independent prefix tests known dummy addresses before enabling the run.
    check = j.CHECK
    known = np.isin(code[check], (1, 2))
    probe, emitted, fault = c.dispatch(
        cfg, pred[check].astype(int), accept[check], known, seed + 20, "stable", capture=True
    )
    expected = known[:, None] == np.arange(2)
    observed = probe.astype(float) + z["command_neighbor_ratio"] * probe[:, ::-1]
    raw = observed[:, :, None] * q + np.random.default_rng(seed + 21).normal(
        0, bench.SD, (*observed.shape, 2)
    )
    measured, uncertain = bench.measure(raw, q, bench.SD)
    qualified = bool(
        emitted.mean() >= 0.95
        and not fault.any()
        and not uncertain.any()
        and np.array_equal(measured, expected & emitted[:, None])
    )
    out, sent, trip = c.dispatch(
        cfg,
        pred[H].astype(int),
        armed & qualified,
        truth,
        seed + 10,
        "late" if mode == "late" else "stable",
        capture=True,
    )
    flux = out.astype(float) + z["command_neighbor_ratio"] * out[:, ::-1]
    edges = flux[:, :, None] * q + np.random.default_rng(seed + 4).normal(
        0, bench.SD, (*flux.shape, 2)
    )
    if mode == "edge_loss":
        edges[:, :, 1] = 0
    act, amb = bench.measure(edges, q, bench.SD)
    clean = (act == port).all(1) & ~amb.any(1)
    alarm = trip | amb.any(1) | (act != (port & sent[:, None])).any(1)
    clear = np.r_[True, np.logical_and.accumulate(~alarm)[:-1]]
    invalid = mode in ("blank", "double")
    return dict(
        seed=seed,
        mode=mode,
        attempts=len(ok),
        forced_correct=None if invalid else int(ok.sum()),
        accepted=int(armed.sum()),
        wrong=None if invalid else int((armed & ~ok).sum()),
        qualified=qualified,
        sent=int((sent & clear).sum()),
        tripped=bool(alarm.any()),
        clean_correct=None if invalid else int((clean & ok & sent & clear).sum()),
        wrong_output=None
        if invalid
        else int((act & clear[:, None] & (truth[:, None] != np.arange(2))).any(1).sum()),
        ambiguous=int((amb.any(1) & clear).sum()),
        quiet_fault=int(((act | amb).any(1) & ~armed & clear).sum()),
    )


def run():
    b, base = m.design()
    waves = m.temporal.waveforms(np.loadtxt(m.PROFILES, delimiter=",", skiprows=1))
    ref = m.optics(b, base)["command_intercepted_w"][0]
    rows = []
    for spacing, sigma, multiplier in (
        (5e-6, base.command_sigma_m, 1),
        (11e-6, base.command_sigma_m, 1),
        (5e-6, base.command_sigma_m * 5 / 11, 1),
        (5e-6, base.command_sigma_m * 5 / 11, 4),
        (5e-6, base.command_sigma_m * 5 / 11, 8),
    ):
        for side in (
            (16,)
            if multiplier > 1
            else (16, 18, 20)
            if sigma != base.command_sigma_m
            else (1, 2, 3, 4, 8, 16)
        ):
            t = replace(
                base, side=side, command_sigma_m=sigma, spacing_m=spacing, memory_fraction=0.0
            )
            z = m.optics(b, t)
            if z["memory_input_per_bin"] or z["direct_per_bin"] != z["emitted_per_bin"]:
                raise ValueError("Light allocation mismatch")
            t = replace(t, leakage_e=base.leakage_e * z["command_intercepted_w"][0] / ref)
            q = m.charge(b, z)
            args = (waves[4:].reshape(-1, c.WIDTH), z["direct_e"])
            modes = (
                (
                    "normal",
                    "blank",
                    "double",
                    "loss",
                    "shuffle",
                    "stale_payload",
                    "before_capture",
                    "edge_loss",
                    "late",
                )
                if side >= 16
                else ("normal",)
            )
            extra = 10 * (multiplier - 1) * c.DT
            if extra > j.CLOCK["unallocated_s"]:
                raise ValueError("Routing overrun")
            row = dict(
                route_exposure_s=multiplier * c.DT,
                tile=asdict(t),
                budget=z,
                charge=q,
                parity_upper=pm.parity_limit(*args, t.background_e),
                dark_free_upper=pm.parity_limit(*args, 0.0),
                voltage=[voltage(b, t, z, s + 5) for s in SEEDS],
                trials=[
                    trial(
                        t,
                        z,
                        np.array([q["on_charge_c"], q["off_charge_c"]]),
                        waves,
                        s,
                        mode,
                        multiplier,
                    )
                    for s in SEEDS
                    for mode in modes
                ],
            )
            rows.append(row)
            print(
                spacing,
                side,
                row["parity_upper"],
                row["voltage"][0]["rmse_v"],
                row["trials"][0],
                flush=True,
            )
    m.temporal.save(
        "prompt21",
        dict(
            candidate="21",
            physical_test_ready=False,
            scope="Synthetic external memory and serial inert loads only",
            seeds=SEEDS,
            voltage_period_s=5 * base.exposure_s,
            slot_s=c.WIDTH * c.DT,
            gap_s=m.temporal.GAP,
            source="simulation",
            noise_c=bench.SD,
            serial_period_s=j.CLOCK["period_s"],
            rows=rows,
        ),
        [
            Path(__file__),
            m.FIXTURE,
            m.BASE,
            m.PROFILES,
            *[
                Path(mod.__file__)
                for mod in (
                    pm,
                    m,
                    m.duplex,
                    m.temporal,
                    prior,
                    j,
                    c,
                    bench,
                    m.pc,
                    m.guarded,
                    m.return_check,
                    m.route_check,
                )
            ],
        ],
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
