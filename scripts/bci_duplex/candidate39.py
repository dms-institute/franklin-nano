"""Joint circular optical replay with fixed receiver calibration and event criteria."""

from pathlib import Path

import numpy as np

from . import traces39 as tr

g, r, c = tr.g, tr.r, tr.c
mon = g.mon
SEED = 390000


def emission(b, t, z, read, cmd, v):
    rate = z["absorptions_per_reporter_s"]
    pump = b.device.excitation_rate(
        cmd, b.values["reporter_pulse_cross_section_m2"], b.values["pulse_wavelength_m"]
    )
    total = read + pump / rate
    survival = np.exp(
        -np.cumsum(total, axis=1) * rate * t.exposure_s * b.values["reporter_bleach_yield"]
    )
    return total * survival * (1 + r.m.duplex.contrast(v, b.device, t))


def recall(incident, sites, gains, t, capture):
    """Read out only the first five frames after input cutoff, with matched reset."""
    cut = round(0.0039 / t.exposure_s)
    x = np.array(incident)[:, : cut + 5].copy()
    x[:, cut:] = 0
    train = np.isin(gains, [0.95, 1.0, 1.05])
    bank = c.optical_memory.OpticalBank(6400, 100e-6, 0.0, 0.6, 2e5, 0.6)
    results = {}
    for label, reset in (("retained", None), ("reset", cut)):
        released = bank.propagate(x, t.exposure_s, reset_at=reset)["emitted"][:, cut:]
        results[label] = r.prev.classify(released @ capture, t, np.array(sites), train, [SEED, 999])
    return results


def run():
    data = c.r.audit(tr.SOURCE)
    geometry = c.r.audit(tr.MODEL)
    b, t, intensity = r.sim.tr.design()
    z = r.m.optics(b, t)
    ref0, model = mon.frozen()[1:]
    read = geometry["matched_read"]
    if data["read_w_m2"] != read * intensity or data["dt_s"] != t.exposure_s:
        raise ValueError("Trace settings differ")
    ref = dict(ref0, read=read, mixing=geometry["matched_mixing"])
    drift = b.values["drift_rms_m"]
    left, right = [
        g.pp.patch_optics(b.scope, t, c.PATCH_DIAMETER_M / 2, drift_m=d, gaussian_read=True)[1]
        for d in (drift, -drift)
    ]
    capture = np.array([left, right[::-1]]).T * z["detection_fraction"]
    matrix = capture * z["direct_per_bin"]
    records, incident, pairs, sites, gains = [], [], [], [], []
    for i, (row, case) in enumerate(
        zip(data["rows"], tr.cases(t, geometry["disk_beam"]), strict=True)
    ):
        gain, site, mode, cmd = case
        if (row["gain"], row["site"], row["mode"]) != (gain, site, mode):
            raise ValueError("Mismatched traces")
        v = np.array(row["voltage_v"])
        for flat in (False, True):
            signal = emission(b, t, z, read, cmd, np.full_like(v, -0.065) if flat else v)
            if not flat:
                incident.append(signal.T * z["memory_input_per_bin"])
                if mode == "close":
                    pairs.append(incident[-1])
                    sites.append(site)
                    gains.append(gain)
            expected = dict(row, flat=flat, truth_s=[[], []] if flat else row["truth_s"])
            for k in range(4):
                phase = k / 4
                # Keep the reference pickup coefficient tied to its original intensity.
                pickup = c.rx.exposures(cmd / (c.COMMAND_IRRADIANCE_W_M2 * t.beam()[0]), phase)
                light = c.rx.exposures(matrix @ signal, phase)
                ends = (np.arange(v.shape[1]) + phase) * t.exposure_s
                rng = np.random.default_rng([SEED, i, int(flat), k])
                blank = np.full((2, 2, 256), t.background_e)
                blank[1] += t.leakage_e
                blanks = mon.noisy(rng, blank, t.read_noise_e, t.well_e)
                counts = mon.noisy(
                    rng, light + t.background_e + t.leakage_e * pickup, t.read_noise_e, t.well_e
                )
                calls = mon.t.calibrated(
                    counts, pickup, blanks, ref, ends, model["threshold_v"], mon.t.LATENCY
                )
                score = mon.t.check(expected, calls)
                score["clean"] = score["clean"] and (flat or row["actuation_ok"])
                records.append(
                    dict(index=i, phase=phase, group=mon.t.group(expected), calls_s=calls, **score)
                )
    summary = mon.t.total(records)
    quiet = [x for x in records if x["group"] == "quiet"]
    summary["quiet"] = dict(n=len(quiet), clean=sum(x["clean"] for x in quiet))
    memory = r.sim.memory(np.array(incident), t.exposure_s)
    memory["first_site_after_cutoff"] = recall(pairs, sites, gains, t, capture)
    report = dict(
        source="simulation",
        physical_test_ready=False,
        assumed_material=True,
        seed=SEED,
        threshold_v=model["threshold_v"],
        latency_s=mon.t.LATENCY,
        summary=summary,
        records=records,
        memory=memory,
        actuation_passed=sum(x["actuation_ok"] for x in data["rows"]),
        actuation_cases=len(data["rows"]),
        all_clean=all(x["clean"] for x in records),
    )
    r.m.temporal.save(
        "candidate39",
        report,
        [
            tr.SOURCE,
            tr.MODEL,
            mon.BASE,
            *r.SOURCES,
            Path(__file__),
            *[Path(x.__file__) for x in (tr, g, g.pp, g.microscope, mon, mon.t, c.optical_memory)],
        ],
    )
    print(summary, memory["first_site_after_cutoff"], memory["max_abs_photon_residual"])


if __name__ == "__main__":
    run()
