"""Offline design consistency checks for a two-site inert optical fixture."""

import argparse
import json
from pathlib import Path

from scipy.constants import epsilon_0

from .recovery23 import audit, f, m


def run():
    data = audit(f.SOURCE)
    camera = audit(m.ROOT / "camera23.json")
    b, _ = m.design()
    tile = m.duplex.Tile(**data["tile"])
    z = m.optics(b, tile)
    if z != data["budget"]:
        raise ValueError("Reconstructed budget changed")
    area = tile.actuator_fraction * z["unit_projected_area_m2"]
    capacitance = b.device.actuator_capacitance_f
    # Parallel plate equivalence only. An electrochemical interface needs a different model.
    power = z["command_intercepted_w"][0]
    # Derive peak tagged read power from the same fixture as the pump calculation.
    peak_read = z["read_power_intercepted_w"] * tile.actuator_fraction * tile.beam()[0]
    required = abs(b.device.photocurrent_responsivity_a_w) * power / peak_read
    report = dict(
        candidate="23",
        source="simulation",
        physical_test_ready=False,
        scope="Per-unit conditional bounds and missing evidence for an inert fixture",
        shell_clearance_per_side_m=(tile.pitch_m - z["unit_diameter_m"]) / 2,
        flat_reporter_area_limit_m2=(z["unit_projected_area_m2"] - area) / tile.reporters_per_unit,
        actuator_face_m2=area,
        capacitance_f=capacitance,
        equivalent_capacitance_density_f_m2=capacitance / area,
        equivalent_plate_gap_over_permittivity_m=epsilon_0 * area / capacitance,
        read_wavelength_m=z["read_wavelength_m"],
        pulse_wavelength_m=b.values["pulse_wavelength_m"],
        read_peak_at_actuator_w=peak_read,
        command_peak_at_actuator_w=power,
        read_responsivity_for_equal_initial_current_a_w=required,
        camera_missing_dimensions=camera["planned"]["unresolved_dimensions"],
        unmeasured_fixture_fields=sorted(b.unmeasured),
        missing_article_evidence=[
            "Integrated stack, contacts, insulation and return path with measured tolerances",
            "Actual impedance spectrum and charge transient on the same article",
            "Measured actuator response to the read beam alone and both beams together",
            "Reporter calibration, drift and bleaching on the integrated article",
            "Independent source timing and position reference",
            "Raw two-site optical and dummy-load capture with uncertainty and traceable controls",
        ],
        fixture_overrides={
            k: dict(fixture=b.values[k], simulation=value)
            for k, value in {
                "frame_period_s": tile.exposure_s,
                "exposure_s": tile.exposure_s,
                "quantum_efficiency": tile.quantum_efficiency,
                "emission_wavelength_m": b.scope.emission_wavelength_m,
                "numerical_aperture": b.scope.numerical_aperture,
                "read_wavelength_m": z["read_wavelength_m"],
                "read_irradiance_w_m2": z["read_power_intercepted_w"]
                / (tile.units * z["unit_projected_area_m2"]),
            }.items()
            if b.values[k] != value
        },
    )
    m.temporal.save(
        "preflight23",
        report,
        [
            Path(__file__),
            m.FIXTURE,
            f.SOURCE,
            m.ROOT / "camera23.json",
            Path(m.__file__),
            Path(m.duplex.__file__),
        ],
    )
    print(json.dumps(report["fixture_overrides"]))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
