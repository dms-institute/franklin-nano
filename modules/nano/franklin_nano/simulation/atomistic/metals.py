"""Optional ASE effective-medium models for periodic elemental FCC metals."""

import numpy as np


def crystal(symbol, a, cells=2):
    from ase.build import bulk
    from ase.calculators.emt import EMT

    if (
        symbol not in ("Cu", "Ag", "Au", "Al", "Ni", "Pd", "Pt")
        or not np.isfinite(a)
        or a <= 0
        or type(cells) is not int
        or cells < 1
    ):
        raise ValueError(
            "Expected an EMT FCC metal, positive angstrom spacing and cell count"
        )
    atoms = bulk(symbol, "fcc", a=a, cubic=True).repeat((cells,) * 3)
    atoms.calc = EMT()
    return atoms


def equation_of_state(symbol, center):
    """Static energy-volume fit using an explicit starting guess in angstrom."""
    from ase.eos import EquationOfState
    from ase.units import GPa

    points = []
    for a in np.linspace(center * 0.95, center * 1.05, 11):
        atoms = crystal(symbol, a, 1)
        points.append(
            [atoms.get_volume() / len(atoms), atoms.get_potential_energy() / len(atoms)]
        )
    v, e = np.array(points).T
    if np.argmin(e) in (0, len(e) - 1):
        raise ValueError("Energy minimum outside scan")
    volume, energy, modulus = EquationOfState(v, e, eos="birchmurnaghan").fit()
    if not v.min() < volume < v.max() or not modulus > 0:
        raise ValueError("Unstable fit")
    return {
        "lattice_A": float((4 * volume) ** (1 / 3)),
        "energy_eV_atom": float(energy),
        "bulk_GPa": float(modulus / GPa),
        "volume_A3_energy_eV_per_atom": points,
    }


def dynamics(
    symbol,
    a,
    *,
    temperature_K=298.15,
    steps=300,
    dt_fs=2.0,
    seed=1,
    cells=2,
    thermostat=False,
    trajectory=None,
):
    """Seeded Verlet or Langevin evolution with per-step thermodynamic samples."""
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import Stationary, thermalize_momenta
    from ase.md.verlet import VelocityVerlet

    if (
        not np.isfinite([temperature_K, dt_fs]).all()
        or min(temperature_K, dt_fs) <= 0
        or type(steps) is not int
        or steps < 1
    ):
        raise ValueError("Positive temperature, timestep and integer steps required")
    atoms = crystal(symbol, a, cells)
    rng = np.random.default_rng(seed)
    thermalize_momenta(atoms, temperature_K, exact_temperature=True, rng=rng)
    Stationary(atoms)
    dt = dt_fs * units.fs
    opts = {"trajectory": str(trajectory) if trajectory else None}
    sim = (
        Langevin(
            atoms,
            dt,
            temperature_K=temperature_K,
            friction=0.02 / units.fs,
            fixcm=False,
            rng=rng,
            **opts,
        )
        if thermostat
        else VelocityVerlet(atoms, dt, **opts)
    )
    samples = []

    def sample():
        stress = atoms.get_stress(include_ideal_gas=True)
        samples.append(
            [
                sim.nsteps * dt_fs,
                atoms.get_temperature(),
                atoms.get_total_energy() / len(atoms),
                -stress[:3].mean() / units.GPa,
            ]
        )

    with sim:
        sim.attach(sample)
        sim.run(steps)
    values = np.array(samples)
    if not np.isfinite(values).all():
        raise ArithmeticError("Unstable trajectory")
    return values


def thermal_fit(symbol, center, *, temperature_K=298.15, steps=300, seeds=(81, 82, 83)):
    """Interpolate the pressure zero from three volumes for each seed."""
    if steps < 10 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct seeds and at least ten steps")
    estimates = []
    grid = center * np.array([0.985, 1.0, 1.015])
    runs = []
    for seed in seeds:
        pressure = []
        for a in grid:
            series = dynamics(
                symbol,
                a,
                temperature_K=temperature_K,
                steps=steps,
                seed=seed,
                thermostat=True,
            )
            tail = series[steps // 2 + 1 :]
            pressure.append(float(tail[:, 3].mean()))
            runs.append(
                {
                    "seed": seed,
                    "lattice_A": float(a),
                    "pressure_GPa": pressure[-1],
                    "mean_K": float(tail[:, 1].mean()),
                }
            )
        if (
            not pressure[0] > pressure[1] > pressure[2]
            or not pressure[0] > 0 > pressure[2]
        ):
            raise ValueError("Pressure zero not bracketed")
        estimates.append(float(np.interp(0, pressure[::-1], grid[::-1])))
    return {
        "lattice_A": float(np.mean(estimates)),
        "seed_estimates_A": estimates,
        "temperature_K": temperature_K,
        "steps": steps,
        "runs": runs,
    }
