"""Replay Candidate 24 illumination, including idle and inhibited slots. Offline only."""

import argparse
from pathlib import Path

import numpy as np
from franklin_nano.compatibility import thermal
from franklin_nano.compatibility import transient_heat as heat

from . import overlap24 as prev
from .overlap24 import f, m, r


def patterns(tile, z, b):
    xy = np.vstack((tile.positions(), tile.positions() + [tile.spacing_m, 0]))
    centers = np.array([[0.0, 0.0], [tile.spacing_m, 0.0]])
    beam = np.exp(
        -np.sum((xy[None] - centers[:, None]) ** 2, axis=2) / (2 * tile.command_sigma_m**2)
    )
    area = z["unit_projected_area_m2"]
    peaks = np.array(
        [z["read_power_intercepted_w"] / (tile.units * area), b.device.pulse_irradiance_w_m2]
    )
    power = np.vstack([beam * peak * area for peak in peaks])
    # The whole illuminated particle can heat, including the non-actuator area.
    np.testing.assert_allclose(
        power[2].reshape(2, -1).sum(1) * tile.actuator_fraction,
        z["command_intercepted_w"],
        rtol=1e-10,
    )
    full = np.repeat(2 * np.pi * tile.command_sigma_m**2 * peaks, 2)
    if (power.sum(1) > full).any():
        raise ValueError("Intercepted energy exceeds incident beam")
    return np.column_stack((xy, np.zeros(len(xy)))), power, full, beam


def clock(row, n, on, duration):
    mask = np.zeros((4, n))
    mask[:2] = f.sim.marker.pattern(1, n, row["seed"])[0, 0]
    for port, start in zip(row["sent"], on, strict=True):
        if port not in (-1, 0, 1) or start < 0 or start + duration > n:
            raise ValueError("Invalid recorded dispatch")
        if port >= 0:
            mask[2 + port, start : start + duration] = 1
    if not (mask[:2].sum(0) == 1).all() or (mask[2:].sum(0) > 1).any():
        raise ValueError("Invalid beam overlap")
    return mask


def run():
    source = m.ROOT / "overlap24.json"
    recovery = m.ROOT / "recovery23.json"
    data = r.audit(source)
    timing = r.audit(recovery)
    design = r.audit(f.SOURCE)
    b, _ = m.design()
    tile = m.duplex.Tile(**design["tile"])
    z = m.optics(b, tile)
    xyz, power, full, beam = patterns(tile, z, b)
    dt = data["dt_s"]
    n = prev.bins((1 + len(data["ports"])) * r.PERIOD, dt)
    n += (-n) % 10
    on = [prev.bins(a, dt) for a in timing["starts_s"][: len(data["ports"])]]
    duration = prev.bins(m.PULSE, dt)
    # One center-adjacent and one outer corner probe per tile.
    probes = [tile.side * (tile.side // 2 - 1) + tile.side // 2, 0]
    probes += [len(xyz) - 1 - i for i in probes]
    impulse, steady = heat.kernels(
        xyz, power, probes, radius_m=z["unit_diameter_m"] / 2, dt_s=dt / 2, bins=n * 2
    )
    # Positive heat kernel, so an always-on envelope bounds all switching histories.
    envelope = power[:2].max(axis=0) + power[2:].max(axis=0)
    _, bound = heat.kernels(
        xyz, envelope[None], probes[:1], radius_m=z["unit_diameter_m"] / 2, dt_s=dt, bins=1
    )
    excitation = b.device.excitation_rate(
        b.values["pulse_irradiance_w_m2"],
        b.values["reporter_pulse_cross_section_m2"],
        b.values["pulse_wavelength_m"],
    )
    results = []
    for i, row in enumerate(data["rows"]):
        mask = clock(row, n, on, duration)
        u = mask.sum(1) * dt
        exposure = u[:2] @ beam * z["absorptions_per_reporter_s"] + u[2:] @ beam * excitation
        survival = np.exp(-exposure * b.values["reporter_bleach_yield"])
        temp = heat.replay(impulse, np.repeat(mask, 2, axis=1))
        if (temp.max(1) > bound[probes, 0] + 1e-12).any() or temp.min() < -1e-12:
            raise ArithmeticError("Temperature outside analytical envelope")
        results.append(
            dict(
                row=i,
                seed=row["seed"],
                control=row["control"],
                commands=int(mask[2:].sum() / duration),
                incident_j=float(u @ full),
                intercepted_j=float(u @ power.sum(1)),
                read_intercepted_j=float(u[:2] @ power[:2].sum(1)),
                command_intercepted_j=float(u[2:] @ power[2:].sum(1)),
                minimum_reporter_survival=float(survival.min()),
                peak_rise_k=temp.max(1).tolist(),
                end_rise_k=temp[:, -1].tolist(),
                peak_sampling_difference_k=float(temp.max() - temp[:, 1::2].max()),
            )
        )
        if i == 0:
            trace = m.ROOT / "heat25.csv"
            np.savetxt(
                trace,
                np.column_stack(((np.arange(n) + 1) * dt, mask.T, temp[:, 1::2].T)),
                delimiter=",",
                header="end_s,read_left,read_right,command_left,command_right,left_inner_k,left_corner_k,right_inner_k,right_corner_k",
                comments="",
            )
    m.temporal.save(
        "heat25",
        dict(
            candidate="25",
            source="simulation",
            physical_test_ready=False,
            scope="Read and command beams in water. Full absorption on projected areas.",
            routing_power_w=None,
            dt_s=dt,
            probes=probes,
            probe_xyz_m=xyz[probes].tolist(),
            units=len(xyz),
            simulated_duration_s=n * dt,
            steady_all_centers_envelope_k=float(bound.max()),
            peak_sampled_rise_k=max(max(a["peak_rise_k"]) for a in results),
            rows=results,
        ),
        [
            Path(__file__),
            Path(heat.__file__),
            Path(thermal.__file__),
            source,
            recovery,
            f.SOURCE,
            m.FIXTURE,
            trace,
            *[Path(x.__file__) for x in (prev, r, m, m.duplex, f.sim.marker, m.temporal)],
        ],
    )
    print(float(bound.max()), results[0])


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
