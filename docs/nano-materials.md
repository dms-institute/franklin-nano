# Franklin Nano materials and fabrication

## Reproduce the examples

Install the optional ASE dependency from the Franklin Nano repository root for the metal calculations. The film example runs with NumPy and SciPy alone.

```sh
python -m pip install -e '.[atomistic,test]'
export PYTHONPATH=modules/nano:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m franklin_nano.benchmarks.copper runs/copper-example
python -m franklin_nano.benchmarks.film runs/film-example
python -m pytest -q tests/unit/test_nano_{metals_film,ladder}.py
```

Both commands write to the supplied directory. Use a new directory to preserve existing results.

## Atomistic modelling and dynamics

The [ASE backend](../modules/nano/franklin_nano/simulation/atomistic/metals.py) constructs periodic face-centred cubic cells for Cu, Ag, Au, Al, Ni, Pd or Pt. Only Cu was benchmarked. It uses a classical effective medium theory potential. Material calculations assume a uniform bulk crystal. Surfaces, defects, mixtures and electronic structure are outside this model.

The planner exposes `fcc_static_lattice_A`, `fcc_static_bulk_GPa` and `fcc_nve_samples`. The species selects the element. The reference cell uses the supplied lattice guess and ignores the enclosing device geometry. The planner's cost and relative uncertainty estimates are heuristics. For example,

```python
from franklin_nano import Question, default_ladder
from franklin_nano.core.system import Geometry, Medium, NanoSystem, Species

system = NanoSystem("copper", Geometry((1e-9,) * 3), Medium("vacuum"),
                    [Species("Cu", "element")])
q = Question("fcc_static_lattice_A", context={"center_A": 3.6})
ladder = default_ladder()
plan = ladder.plan(system, q)
print(ladder.execute(plan, system) if plan.satisfiable else plan.reason)
```

The static fit uses 11 cell spacings and the Birch–Murnaghan equation of state. It predicts 3.59009 Å and 133.57 GPa for Cu. The [constant-energy trajectory](../designs/nano-copper/copper.traj) contains 101 frames of 32 atoms at 2 fs intervals. [Thermodynamic samples](../designs/nano-copper/nve.csv) include time in fs, temperature in K, total energy in eV per atom and pressure in GPa. The energy span was 0.0000424 eV per atom.

## Experimental comparison

The [room-temperature calculation](../designs/nano-copper/copper.json) uses three Langevin seeds at each of three cell volumes. At 298.15 K it estimates the zero-pressure lattice spacing by interpolating the mean pressure from the second half of each 300-step trace. Density follows from four atoms per conventional cell and the ASE atomic mass.

| Observable | Prediction | Published measurement | Relative error |
|---|---:|---:|---:|
| Lattice spacing | 3.61338 Å | 3.61491 Å | −0.042% |
| Density | 8.94658 g/cm³ | 8.9314 g/cm³ | +0.170% |

The reference is the [IUCr study of pure Cu and Cu–In](https://journals.iucr.org/paper?buy=yes&cnor=a06566). Both errors fall within the illustrative 1% engineering screen. The density discrepancy exceeds the reported ±0.0002 g/cm³. The density prediction derives from the lattice estimate, so the two comparisons are correlated. These short trajectories have no demonstrated time or cell-size convergence. Independence from the potential's original training data is unknown. No new laboratory experiment was performed.

The [measurement comparison API](../modules/nano/franklin_nano/validation/measurements.py) takes two dictionaries keyed by identical sample IDs. Predictions require value and unit. Measurements also require a source and absolute tolerance in that unit. Units must match exactly. The caller supplies the provenance and decides whether the samples and experimental conditions are comparable. A tolerance pass alone cannot validate another system.

## Thin-film process model

[FilmStack](../modules/nano/franklin_nano/simulation/thinfilm.py) tracks maps of thickness on an inert substrate. Masks represent fractional exposure. Optional Gaussian blur uses reflecting boundaries. Deposition adds a layer. Etching consumes the exposed layer at its material rate and carries remaining time into each underlying layer. A zero rate blocks etching locally where that layer remains.

The [nine-case example](../designs/nano-film/film.json) varies mask displacement and blur and exports nanometre height maps. It checks deposited volume against remaining and removed volume. The rates are synthetic. The vertical columns cannot model overhangs, lateral undercut, shadowing, redeposition, reaction chemistry or fabrication yield. No measured film profile was available.

## Related systems

[ASE](https://docs.ase-lib.org/index.html) supplies the atomistic implementation. [LAMMPS](https://www.lammps.org/) supports a wider range of interactions and parallel molecular dynamics. [ViennaPS](https://viennatools.github.io/ViennaPS/) models process topography with level sets and ray tracing. [OpenKIM](https://openkim.org/publications/wen-msmse-2017.pdf) covers interatomic model testing and reference comparisons. [QuantumATK](https://www.synopsys.com/manufacturing/quantumatk.html) combines atomistic methods with semiconductor applications.
