"""Run the copper materials benchmark and save a replayable ASE trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..simulation.atomistic.metals import dynamics, equation_of_state, thermal_fit
from ..validation.measurements import compare

SOURCE = "https://journals.iucr.org/paper?buy=yes&cnor=a06566"


def benchmark(out):
    import ase
    from ase.data import atomic_masses, atomic_numbers
    from scipy.constants import atomic_mass

    out.mkdir(exist_ok=True, parents=True)
    static = equation_of_state("Cu", 3.6)
    a = static["lattice_A"]
    series = dynamics("Cu", a, trajectory=out / "copper.traj", seed=80, steps=100)
    np.savetxt(
        out / "nve.csv",
        series,
        delimiter=",",
        header="time_fs,temperature_K,total_eV_atom,pressure_GPa",
        comments="",
    )
    thermal = thermal_fit("Cu", a)
    lattice = thermal["lattice_A"]
    density = 4 * atomic_masses[atomic_numbers["Cu"]] * atomic_mass * 1e27 / lattice**3
    refs = {
        "lattice": {
            "value": 3.61491,
            "unit": "angstrom",
            "source": SOURCE,
            "tolerance": 0.01 * 3.61491,
        },
        "density": {
            "value": 8.9314,
            "unit": "g/cm3",
            "source": SOURCE,
            "tolerance": 0.01 * 8.9314,
        },
    }
    scores = compare(
        {
            "lattice": {"value": lattice, "unit": "angstrom"},
            "density": {"value": float(density), "unit": "g/cm3"},
        },
        refs,
    )
    report = {
        "engine": "ASE EMT",
        "ase_version": ase.__version__,
        "atoms": 32,
        "dt_fs": 2,
        "static": static,
        "thermal": thermal,
        "nve_energy_span_eV_atom": float(np.ptp(series[:, 2])),
        "literature": scores,
        "screen_relative_tolerance": 0.01,
        "reference_density_reported_plus_minus_g_cm3": 0.0002,
        "new_experiment": False,
        "device_validated": False,
    }
    (out / "copper.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    print(benchmark(parser.parse_args().output)["literature"])
