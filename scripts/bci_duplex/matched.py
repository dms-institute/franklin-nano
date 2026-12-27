"""Candidate 16. Offline integration audit using inert loads and one fixed design."""

import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from franklin_nano.compatibility import medium, thermal
from franklin_nano.simulation.optical_link import afterglow, duplex, gated, interferometer, timing

from physical_agent.hardware import particle_checkout as pc
from physical_agent.hardware.nano_microscope import Bench

from . import guarded, return_check, route_check, temporal

ROOT = temporal.ROOT
BASE = ROOT / "integrated.json"
PROFILES = ROOT / "bench_reference/profiles.csv"
FIXTURE = ROOT / "unit-particle-plan/bench.json"
PULSE = (pc.LIGHT_OFF_US - pc.LIGHT_ON_US) * 1e-6
SEEDS = (160100, 160200, 160300)


def design():
    """Reconstruct the array first. Preserve its area fractions when reducing site count."""
    if pc.digest(BASE) != BASE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Changed baseline report")
    ref = json.loads(BASE.read_bytes())
    if ref["profiles_sha256"] != pc.digest(PROFILES):
        raise ValueError("Changed waveform catalog")
    b = Bench(FIXTURE.read_text())
    b.scope = replace(b.scope, numerical_aperture=1.2, emission_wavelength_m=536e-9)
    t = duplex.Tile(**ref["tile"])
    budget = optics(b, t)
    for k, v in budget.items():
        if not np.allclose(v, ref["budget"][k], rtol=1e-10, atol=0):
            raise ValueError(f"Fixture differs from baseline at {k}")
    return b, t


def optics(b, t):
    return duplex.brightness(b.device, b.scope, b.values["particle_diameter_m"], t)


def charge(b, budget):
    tau = budget["tau_s"]
    q = (
        budget["command_intercepted_w"][0]
        * b.device.photocurrent_responsivity_a_w
        * tau
        * (-math.expm1(-pc.GATE_S / tau))
    )
    return dict(on_charge_c=q, off_charge_c=q * math.expm1(-PULSE / tau))


def dummy_rows(b, q, rng=None, sd=None):
    for block in range(b.values["trials"]):
        for inj in (q["on_charge_c"], q["off_charge_c"]):
            if rng is None:
                yield [block, inj, "", "", "", ""]
            else:
                a, c = rng.normal(0, sd, 2)
                yield [block, inj, a, inj + c, 0, 0]


def write_dummy(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(pc.DUMMY_FIELDS)
        writer.writerows(rows)


def electrical(b, t, seed, sd, *, blocks=None):
    """Synthetic matched blank/particle measurements. Hold receiver noise fixed."""
    if blocks is not None:
        records = json.loads(json.dumps(b.records))
        records["trials"]["value"] = blocks
        copy = Bench(json.dumps(records))
        copy.scope = b.scope
        b = copy
    budget = optics(b, t)
    q = charge(b, budget)
    rng = np.random.default_rng(seed)
    bins = round(pc.GATE_S / t.exposure_s)
    # Settled voltage, single site. Command light enters as receiver leakage.
    contrast = duplex.contrast(
        np.array(b.device.calibration_voltage_v)[[0, -1]], b.device, replace(t, response_s=0)
    )
    mean = budget["direct_e"][0] * (1 + contrast)

    def observe(row):
        _, present, high, read, cmd, v = row
        signal = present * read * mean[high]
        counts = rng.poisson(t.background_e + cmd * t.leakage_e + signal, bins)
        edges = np.array([q["on_charge_c"], q["off_charge_c"]]) * present * cmd + rng.normal(
            0, sd, 2
        )
        return (
            "synthetic" if present else "blank",
            v,
            pc.GATE_S,
            0,
            int(np.any(counts >= t.well_e)),
            0,
            counts.sum() + rng.normal(0, math.sqrt(bins) * t.read_noise_e),
            *edges,
        )

    with TemporaryDirectory() as tmp:
        d = Path(tmp) / "dummy.csv"
        cap = Path(tmp) / "synthetic.csv"
        write_dummy(d, dummy_rows(b, q, rng, sd))
        dummy = pc.dummy_check(d, b, q)
        pc.write_table(cap, b, observe)
        result = pc.score(cap, b)
    return dict(
        seed=seed,
        units=t.units,
        blocks=b.values["trials"],
        assumed_gate_sd_c=sd,
        **q,
        expected_optical_difference_e=float(bins * (mean[1] - mean[0])),
        dummy=dummy,
        dummy_resolved=all(v["resolved"] for v in dummy.values()),
        **result,
    )


def link(
    b, t, waves, seed, *, n=1024, survival=1.0, reset=False, reference_bins=4096, require_cal=False
):
    """Simulate a balanced stream. Neither labels nor intended load enter decoding."""
    if not 0 <= survival <= 1:
        raise ValueError("Invalid surviving fraction")
    budget = optics(b, t)
    cfg = dict(tile=asdict(t), budget=budget)
    bank = replace(guarded.BANK, centers=t.units * 2000)
    split = t.memory_fraction
    cal = guarded.integrate(cfg, waves, seed, 512, cal=True, split=split, bank=bank)
    aged = dict(cfg, budget=dict(budget, emitted_per_bin=budget["emitted_per_bin"] * survival))
    rec = guarded.integrate(aged, waves, seed + 1, n, split=split, bank=bank, reset=reset)
    if cal["clipped"].any():
        raise ValueError("Clipped reference")
    gain = np.array([1.02, 0.98])
    corrected, _ = guarded.correct(
        rec["delayed"] * gain,
        gain,
        cfg["tile"],
        np.random.default_rng(seed + 2),
        samples=reference_bins,
    )
    result = dict(
        seed=seed,
        units=t.units,
        centers_per_site=bank.centers,
        split=split,
        reset=reset,
        survival=survival,
        attempts=n,
        reference_records=512,
        reference_dark_bins=reference_bins,
        background_e=t.background_e,
        require_cal=require_cal,
        mean_emitted=rec["incident"],
        storage_photons=split * rec["incident"],
        prompt_photons=(1 - split) * rec["incident"],
        write_j=4
        * guarded.POWER
        * temporal.WIDTH
        * temporal.DT
        * budget["read_power_intercepted_w"],
    )
    try:
        end = 384 if require_cal else 512
        span, cut = temporal.calibrate(cal["delayed"][:end], cal["code"][:end])
    except ValueError:
        result.update(calibration=False, correct=0, wrong=0, quiet=n, qualified=False)
        return result
    if require_cal:
        check, _, _ = guarded.decode(
            cal["delayed"][end:], span, cut, np.random.default_rng(seed + 5)
        )
        ok = check == np.isin(cal["code"][end:], [1, 2])
        result["calibration_correct_of_128"] = int(ok.sum())
        if timing.interval(int(ok.sum()), len(ok))["lower"] < 0.75:
            result.update(calibration=False, correct=0, wrong=0, quiet=n, qualified=False)
            return result
    decision, confident, _ = guarded.decode(corrected, span, cut, np.random.default_rng(seed + 3))
    valid = rec["valid"] & ~rec["clipped"]
    direct = rec["direct"][:, 0] ^ rec["direct"][:, 1]
    armed = valid & confident & (decision == direct)
    goal = np.isin(rec["code"], [1, 2]).astype(int)
    # Feed the actual accepted addresses to the independent tagged return model.
    ports = guarded.route(cfg, decision, armed, seed + 4, "stable")
    routings = {}
    for i, mode in enumerate(("stable", "common", "late", "lost", "relabeled")):
        rng = np.random.default_rng(seed + 10 + i)
        crossed = mode in ("common", "relabeled")
        actual = ports[:, ::-1] if crossed else ports
        opts = dict(
            crossed=crossed,
            tagged=True,
            repeats=1,
            labels_reversed=mode == "relabeled",
            transmission=float(mode != "lost"),
        )
        pre = return_check.readback(actual, cfg, rng, **opts)
        loads = actual.copy()
        if mode == "late":
            loads[n // 2 :] = loads[n // 2 :, ::-1]
        post = return_check.readback(loads, cfg, rng, **opts)
        sent, trip = return_check.interlock(pre, post, decision, cfg["tile"], armed)
        delivered = loads & sent[:, None]
        stats = guarded.score_routes(delivered, decision, goal)
        routings[mode] = {key: stats[key]["count"] for key in ("correct", "wrong_goal", "quiet")}
        routings[mode].update(
            trips=int(trip.sum()), witness_bins=int(2 * (armed.sum() + sent.sum()))
        )
    stable = routings["stable"]
    lo = timing.interval(stable["correct"], n)["lower"]
    result.update(
        calibration=True,
        valid=int(valid.sum()),
        digital_correct=int(((direct == goal) & valid).sum()),
        optical_correct=int(((decision == goal) & ~rec["clipped"]).sum()),
        armed=int(armed.sum()),
        routes=routings,
        correct=stable["correct"],
        wrong=stable["wrong_goal"],
        quiet=stable["quiet"],
        lower=lo,
        qualified=bool(lo >= 0.95 and not stable["wrong_goal"]),
        fault_free_all_modes=all(not route["wrong_goal"] for route in routings.values()),
    )
    return result


def environment(b, t):
    z = optics(b, t)
    r = z["size_m"] / 2
    p = z["read_power_intercepted_w"]
    command = z["command_intercepted_w"][0]
    tau = thermal.thermal_diffusion_time_s(radius_m=r)
    bleach = b.values["reporter_bleach_yield"]
    rate = z["absorptions_per_reporter_s"]
    return dict(
        units=t.units,
        assumed_radius_m=r,
        read_w=z["read_power_intercepted_w"],
        command_w=command,
        diffusion_s=tau,
        simultaneous_steady_k=thermal.steady_state_temp_rise_k(power_w=p + command, radius_m=r),
        adiabatic_command_k=thermal.pulsed_temp_rise_k(energy_j=command * PULSE, radius_m=r),
        screen=asdict(
            thermal.check_thermal_budget(
                power_w=p + command,
                radius_m=r,
                pulse_energy_j=command * PULSE,
                pulse_duration_s=PULSE,
            )
        ),
        bleach_yield=bleach,
        read_only_survival_100s=math.exp(-100 * bleach * rate),
        life=asdict(
            thermal.check_operating_lifetime(
                bleach_yield=bleach, absorption_rate_s=rate, required_duration_s=100
            )
        ),
        water=[
            asdict(medium.check_water_path(wavelength_nm=wave * 1e9, path_length_mm=2.0))
            for wave in (
                z["read_wavelength_m"],
                b.scope.emission_wavelength_m,
                b.values["pulse_wavelength_m"],
            )
        ],
    )


def run():
    b, t = design()
    unit = replace(t, side=1)
    waves = temporal.waveforms(np.loadtxt(PROFILES, delimiter=",", skiprows=1))
    env = [environment(b, x) for x in (unit, t)]
    electrical_runs = []
    optical_runs = []
    for seed in SEEDS:
        for side, sd in [(1, 1e-16), (1, 2e-17), (2, 1e-16), (3, 1e-16)]:
            row = electrical(b, replace(t, side=side), seed, sd)
            electrical_runs.append(row)
            print(
                seed,
                side,
                sd,
                row["dummy_resolved"],
                sum(x["resolved"] for x in row["contrasts"].values()),
                flush=True,
            )
        for article, opt in (
            (unit, {}),
            (t, {}),
            (replace(t, memory_fraction=0.8), {}),
            (t, dict(survival=env[1]["read_only_survival_100s"])),
            (t, dict(reset=True)),
        ):
            row = link(b, article, waves, seed + 10, **opt)
            optical_runs.append(row)
            print(
                seed,
                article.units,
                article.memory_fraction,
                opt,
                row["correct"],
                row["wrong"],
                flush=True,
            )
    redesign = []
    filtered = replace(t, background_e=t.background_e / 16)
    for seed in (162000, 162100, 162200):
        for article, survival in (
            (unit, 1.0),
            (filtered, 1.0),
            (filtered, env[1]["read_only_survival_100s"]),
            (filtered, 0.70),
        ):
            row = link(
                b, article, waves, seed, survival=survival, reference_bins=131072, require_cal=True
            )
            print(
                "retest",
                seed,
                article.units,
                survival,
                row["correct"],
                row.get("lower"),
                flush=True,
            )
            redesign.append(row)
    report = dict(
        candidate="16",
        redesign=redesign,
        scope="Inert surrogate, separate electrical and optical modes",
        article=asdict(t),
        assumed_material=True,
        physical_test_ready=False,
        environment=env,
        paired=electrical_runs,
        links=optical_runs,
        missing=[
            "identified physical article",
            "measured memory and reporter response",
            "amplifier reference and synchronized captures",
            "independent load identity",
            "same-device concurrent operation",
            "full power, thermal and aging measurements",
            "biological compatibility, delivery and response",
        ],
    )
    temporal.save(
        "matched",
        report,
        [
            BASE,
            PROFILES,
            FIXTURE,
            Path(__file__),
            *[
                Path(m.__file__)
                for m in (
                    pc,
                    duplex,
                    guarded,
                    temporal,
                    return_check,
                    route_check,
                    thermal,
                    medium,
                    gated,
                    afterglow,
                    interferometer,
                    timing,
                )
            ],
        ],
    )


if __name__ == "__main__":
    run()
