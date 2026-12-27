"""Offline load and geometry audit on the integrated design and its single-unit control."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from franklin_nano.materials import library
from franklin_nano.simulation.optical_link import interface_load as load

from . import fixture16 as kit
from . import heat25 as h
from .checkout17 import measure
from .heat25 import f, m, r

ROOT = m.ROOT / "fixture30"
FILES = ("schedule.csv", "dummy.csv", "fixture.json", "README.md")
GUIDE = Path("docs/bci-fixture30.md")


def design():
    source = r.audit(f.SOURCE)
    b, old, _, spec = kit.fixture()
    tile = m.duplex.Tile(**source["tile"])
    single = replace(tile, side=1)
    budget = m.optics(b, single)
    if single.exposure_s != old.exposure_s or single.well_e != old.well_e:
        raise ValueError("Recompute sampling and detector constraints")
    q = m.charge(b, budget)
    spec.update(
        candidate="30",
        article=asdict(single),
        array_sha256=m.pc.digest(f.SOURCE),
        physical_test_ready=False,
        charge_targets_c=q,
        read_energy_at_article_j=spec["article_read_s"] * budget["read_power_intercepted_w"],
        command_energy_at_article_j=spec["rows"]
        // 4
        * m.PULSE
        * budget["command_intercepted_w"][0],
        max_dummy_sd_c=0.10 * abs(q["on_charge_c"]) * np.sqrt(b.values["trials"] / 2) / 5,
    )
    return b, tile, single, budget, spec


def prepare(folder):
    b, _, _, _, spec = design()
    folder.mkdir(exist_ok=False)
    m.pc.write_table(folder / "schedule.csv", b)
    m.write_dummy(folder / "dummy.csv", m.dummy_rows(b, spec["charge_targets_c"]))
    kit.save(folder / "fixture.json", spec)
    (folder / "README.md").write_bytes(GUIDE.read_bytes())
    kit.save(folder / "manifest.json", {k: m.pc.digest(folder / k) for k in FILES})


def verify(folder):
    with TemporaryDirectory() as tmp:
        ref = Path(tmp) / "kit"
        prepare(ref)
        for name in (*FILES, "manifest.json"):
            if (folder / name).read_bytes() != (ref / name).read_bytes():
                raise ValueError(f"Fixture mismatch in {name}")
    return m.pc.digest(folder / "manifest.json")


def analyse(folder, path, dummy):
    manifest = verify(folder)
    b, _, single, _, spec = design()
    with np.load(path, allow_pickle=False) as raw:
        if raw["manifest_sha256"].shape != () or raw["manifest_sha256"].item() != manifest:
            raise ValueError("Wrong single-unit fixture")
        result = kit.score(raw, dummy, b, single, spec, synthetic=False)
    return dict(
        result,
        manifest_sha256=manifest,
        raw_sha256=m.pc.digest(path),
        dummy_sha256=m.pc.digest(dummy),
    )


def run(folder):
    manifest = verify(folder)
    b, t, single, budget, spec = design()
    source = r.audit(f.SOURCE)
    plan = r.audit(m.ROOT / "preflight23.json")
    z = m.optics(b, t)
    if z != source["budget"]:
        raise ValueError("Changed optical model")
    _, power, _, _ = h.patterns(t, z, b)
    command = power[2] * t.actuator_fraction
    read = power[0, : t.units] * t.actuator_fraction
    np.testing.assert_allclose(read.sum(), plan["read_peak_at_actuator_w"], rtol=1e-10, atol=0)
    diameter = z["unit_diameter_m"]
    face = plan["actuator_face_m2"]
    surface = np.pi * diameter**2
    model = library.citrate_gold()
    resistance = b.device.actuator_resistance_ohm
    target = b.device.actuator_capacitance_f
    freq = 1 / (2 * np.pi * z["tau_s"])
    loads = []
    for name, area in (
        ("assumed", None),
        ("actuator", face),
        ("entire_surface_split", surface / 2),
    ):
        params = (
            {}
            if area is None
            else load.interface(
                model.medium,
                {"temperature_k": model.conditions["temperature_k"]},
                area,
                diameter,
                freq,
            )
        )
        cap = params.get("series_capacitance_f", target)
        q = load.edges(
            command,
            b.device.photocurrent_responsivity_a_w,
            resistance,
            cap,
            t.exposure_s,
            h.prev.bins(m.PULSE, t.exposure_s),
            h.prev.bins(m.pc.GATE_S, t.exposure_s),
        )
        summed = q.reshape(2, t.units, 2).sum(1)
        active, uncertain = measure(summed[None], source["reference_c"], source["noise_c"])
        if area is None:
            np.testing.assert_allclose(summed[0], source["reference_c"], rtol=1e-10, atol=0)
        loads.append(
            dict(
                name=name,
                **params,
                capacitance_f=cap,
                tau_s=cap * resistance,
                required_area_multiplier=target / cap if area is not None else None,
                aggregate_charge_c=summed.tolist(),
                target_unit_on_range_c=[float(q[: t.units, 0].min()), float(q[: t.units, 0].max())],
                active=active[0].tolist(),
                uncertain=uncertain[0].tolist(),
            )
        )
    rehearsals = []
    reference = r.audit(m.ROOT / "fixture16_rehearsal.json")
    for row in reference["results"]:
        noise = row["assumed_gate_sd_c"]
        raw, dummy = kit.simulate(b, single, budget, spec, row["seed"], sd=noise, flat=row["flat"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dummy.csv"
            m.write_dummy(path, dummy)
            score = kit.score(raw, path, b, single, spec, synthetic=True)
        del raw
        rehearsals.append(dict(seed=row["seed"], flat=row["flat"], gate_sd_c=noise, **score))
    old = kit.fixture()[3]["article"]
    report = dict(
        candidate="30",
        source="simulation",
        physical_test_ready=False,
        manifest_sha256=manifest,
        scope="Inert planar interface sensitivity with fixed resistance and photocurrent",
        changed_fields={
            k: dict(old=old[k], current=v) for k, v in spec["article"].items() if old[k] != v
        },
        unit_diameter_m=diameter,
        pitch_clearance_per_side_m=(t.pitch_m - diameter) / 2,
        additional_shell_at_target_diameter_m=0.0,
        surface_m2=surface,
        actuator_area_m2=face,
        target_tile_read_power_w=float(read.sum()),
        target_unit_read_range_w=[float(read.min()), float(read.max())],
        isolated_command_w=budget["command_intercepted_w"][0],
        target_tile_command_w=float(command[: t.units].sum()),
        resistance_ohm=resistance,
        frequency_hz=freq,
        medium=model.medium.as_dict(),
        temperature_k=model.conditions["temperature_k"].value,
        loads=loads,
        rehearsals=rehearsals,
    )
    m.temporal.save(
        "stack30",
        report,
        [
            Path(__file__),
            GUIDE,
            *[
                Path(x.__file__)
                for x in (
                    kit,
                    h,
                    m,
                    m.duplex,
                    m.pc,
                    m.temporal,
                    library,
                    load,
                    load.transport,
                    load.rc_trace,
                    h.prev,
                    h.prev.bench,
                    r,
                )
            ],
            f.SOURCE,
            m.BASE,
            m.FIXTURE,
            m.PROFILES,
            m.ROOT / "fixture16_rehearsal.json",
            m.ROOT / "preflight23.json",
            *[folder / name for name in (*FILES, "manifest.json")],
        ],
    )
    print([(x["name"], x["capacitance_f"], x["active"]) for x in loads])
    print([x["fixture_screen"] for x in rehearsals])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "rehearse", "analyse"])
    parser.add_argument("--kit", type=Path, default=ROOT)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--dummy", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        prepare(args.kit)
    elif args.action == "rehearse":
        run(args.kit)
    else:
        if not args.raw or not args.dummy:
            parser.error("Missing raw capture or dummy calibration")
        result = analyse(args.kit, args.raw, args.dummy)
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result["fixture_screen"] else 1)
