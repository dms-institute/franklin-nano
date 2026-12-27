"""Inert thermal sensitivity and incident-energy audit for the circular catalog."""

from pathlib import Path

import numpy as np
from franklin_nano.compatibility import gaussian_sheet as sheet
from franklin_nano.compatibility import thermal

from . import candidate39 as prev

r, c, tr = prev.r, prev.c, prev.tr


def budget(peak, dt, sigma, radius, beam):
    """Integrate each full beam and both disjoint disks without counting spill twice."""
    peak = np.asarray(peak, float)
    beam = np.asarray(beam, float)
    if (
        peak.ndim != 2
        or peak.shape[0] != 2
        or not peak.size
        or beam.shape != (2,)
        or not np.isfinite(peak).all()
        or (peak < 0).any()
        or not np.isfinite(beam).all()
        or (beam < 0).any()
        or not np.isfinite([dt, sigma, radius]).all()
        or min(dt, sigma, radius) <= 0
    ):
        raise ValueError("Invalid beam ledger")
    areas = np.pi * radius**2 * beam
    full = 2 * np.pi * sigma**2
    if areas.sum() > full:
        raise ValueError("Disks exceed available power")
    exposure = float(peak.sum() * dt)
    intended, other = areas * exposure
    outside = (full - areas.sum()) * exposure
    return dict(
        incident_j=full * exposure,
        intended_j=float(intended),
        other_j=float(other),
        outside_j=float(outside),
        residual_j=float(full * exposure - intended - other - outside),
    )


def run():
    joint = r.m.ROOT / "candidate39.json"
    report = c.r.audit(joint)
    data = c.r.audit(tr.SOURCE)
    geom = c.r.audit(tr.MODEL)
    _, tile, intensity = r.sim.tr.design()
    sigma = tile.command_sigma_m
    radius = geom["disk_radius_m"]
    dt = data["dt_s"]
    beam = np.array(geom["disk_beam"])
    if 2 * radius > tile.spacing_m or dt != tile.exposure_s:
        raise ValueError("Invalid disk or clock")
    cases = list(tr.cases(tile, beam))
    if len(cases) != report["actuation_cases"]:
        raise ValueError("Incomplete catalog")
    matrix = c.f.pm.mixing(beam)
    for row, case in zip(data["rows"], cases, strict=True):
        if (row["gain"], row["site"], row["mode"]) != case[:3]:
            raise ValueError("Trace catalog changed")
    fields = np.concatenate([case[3] for case in cases], axis=1)
    cmd = np.linalg.solve(matrix, fields)
    if cmd.min() < -1e-8:
        raise ValueError("Negative reconstructed beam")
    cmd = np.maximum(cmd, 0.0)
    np.testing.assert_allclose(matrix @ cmd, fields, atol=1e-8)
    read = np.full_like(cmd, c.READ_MULT * intensity)
    np.testing.assert_allclose(read[0, 0] * beam[0], data["read_w_m2"])
    ledger = {k: budget(v, dt, sigma, radius, beam) for k, v in (("read", read), ("command", cmd))}
    power = (read + cmd) * (2 * np.pi * sigma**2)
    d = tile.spacing_m
    dist = np.array([[0, d], [d / 2, d / 2], [d, 0]])
    series = sheet.trace(power, dt, dist, sigma)
    read_trace = sheet.trace(read * (2 * np.pi * sigma**2), dt, dist, sigma)
    cmd_trace = sheet.trace(cmd * (2 * np.pi * sigma**2), dt, dist, sigma)
    np.testing.assert_allclose(series, read_trace + cmd_trace, atol=1e-11, rtol=0)
    peak = np.unravel_index(np.argmax(series), series.shape)
    refined = sheet.trace(np.repeat(power, 2, axis=1), dt / 2, dist, sigma, segments=8192)
    err = float(np.max(abs(refined[:, 1::2] - series)))
    bound = sheet.response(np.inf, 0, sigma) * power.max(axis=1).sum()
    if err > 1e-5 or series.max() > bound + 1e-10:
        raise ArithmeticError("Thermal verification failed")
    records = []
    for i, p in enumerate(np.split(power, len(cases), axis=1)):
        fresh = sheet.trace(p, dt, dist, sigma)
        start = i * p.shape[1]
        seq = series[:, start : start + p.shape[1]]
        records.append(
            dict(
                index=i,
                isolated_peak_k=float(fresh.max()),
                continuous_peak_k=float(seq.max()),
                prior_heat_k=float((seq - fresh).max()),
                start_rise_k=float(series[:, start - 1].max()) if start else 0.0,
            )
        )
    isolated_max = max(x["isolated_peak_k"] for x in records)
    out = dict(
        source="simulation",
        physical_test_ready=False,
        thermal_validation=False,
        interpretation="Full planar deposition scenario. No safety inference.",
        ledger=ledger,
        read_at_peak_k=float(read_trace[peak]),
        command_at_peak_k=float(cmd_trace[peak]),
        peak_time_s=float((peak[1] + 1) * dt),
        peak_probe=int(peak[0]),
        max_isolated_k=isolated_max,
        peak_difference_k=float(series.max() - isolated_max),
        incident_share_outside=ledger["read"]["outside_j"] / ledger["read"]["incident_j"],
        read_neighbor_fraction=float(beam[1] / beam[0]),
        total_duration_s=dt * power.shape[1],
        records=records,
        probe_peaks_k=series.max(axis=1).tolist(),
        steady_envelope_k=float(bound),
        refinement_error_k=err,
        missing=[
            "absorption map",
            "optical routing losses",
            "interfaces",
            "material properties",
            "time-resolved thermometry",
            "actual recording cadence",
        ],
    )
    r.m.temporal.save(
        "heat40",
        out,
        [
            joint,
            tr.SOURCE,
            tr.MODEL,
            *r.SOURCES,
            Path(__file__),
            *[Path(x.__file__) for x in (sheet, thermal, tr, prev)],
        ],
    )
    print(
        ledger,
        out["probe_peaks_k"],
        err,
        max(x["isolated_peak_k"] for x in records),
        max(x["prior_heat_k"] for x in records),
        out["read_neighbor_fraction"],
    )


if __name__ == "__main__":
    run()
