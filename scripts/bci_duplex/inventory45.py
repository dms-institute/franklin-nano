"""Reconcile the archived circular optical source with the inherited packing ledger."""

import math
from pathlib import Path

from . import candidate39 as sim


def reconcile(t, z):
    count = t.units * t.reporters_per_unit
    per_reporter = z["absorptions_per_reporter_s"] * t.exposure_s * z["rest_yield"]
    total = z["emitted_per_bin"]
    if not all(math.isfinite(x) and x > 0 for x in (total, per_reporter)):
        raise ValueError("Invalid photon budget")
    inferred = total / per_reporter
    if not math.isclose(inferred, count, rel_tol=1e-12):
        raise ValueError("Emitter population differs from photon budget")
    if not math.isclose(z["direct_per_bin"] + z["memory_input_per_bin"], total, rel_tol=1e-12):
        raise ValueError("Unbalanced optical split")
    c = sim.c
    area = math.pi * (c.PATCH_DIAMETER_M / 2) ** 2
    channel_area = c.CHANNELS_PER_SITE * c.ca.LightGatedChannel().footprint_m2

    def ledger(n):
        return dict(
            reporters=n,
            reporter_area_m2=n * c.REPORTER_FOOTPRINT_M2,
            partial_area_fraction=(n * c.REPORTER_FOOTPRINT_M2 + channel_area) / area,
        )

    return dict(
        diameter_m=c.PATCH_DIAMETER_M,
        spacing_m=t.spacing_m,
        nominal_edge_gap_m=t.spacing_m - c.PATCH_DIAMETER_M,
        site_area_m2=area,
        channels=c.CHANNELS_PER_SITE,
        channel_area_m2=channel_area,
        inherited_packing=ledger(c.REPORTERS_PER_SITE),
        optical_equivalent=ledger(count),
        reporters_inferred_from_photons=inferred,
        reporter_difference=c.REPORTERS_PER_SITE - count,
        population_consistent=count == c.REPORTERS_PER_SITE,
        memory_optical_fraction=t.memory_fraction,
        memory_area_m2=None,
        routing_area_m2=None,
        actual_reporter_count=None,
        verified_parts_list=False,
    )


def run():
    joint = sim.r.m.ROOT / "candidate39.json"
    sim.c.r.audit(joint)
    b, t, _ = sim.r.sim.tr.design()
    report = reconcile(t, sim.r.m.optics(b, t))
    report.update(source="model accounting only", physical_test_ready=False)
    sim.r.m.temporal.save(
        "inventory45",
        report,
        [
            Path(__file__),
            joint,
            Path(sim.c.__file__),
            Path(sim.r.m.duplex.__file__),
            Path(sim.c.ca.__file__),
            Path(sim.r.sim.tr.__file__),
        ],
    )
    print(report["reporter_difference"], "reporters per site discrepancy")


if __name__ == "__main__":
    run()
