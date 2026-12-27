# Thermal audit 40

**Integrated physical testing remains on hold.** This is an inert optical
sensitivity calculation. It cannot establish the temperature or safety of an
assembled device. No source absorption, interface resistance or temperature
trace has been measured.

## Which energy is counted

The calculation replays the 41 distinct Candidate 39 records in catalog order
once each. Detector noise, phase replays and frozen-voltage controls do not
multiply the incident energy. The continuous case joins the records without
gaps for 0.656 s. The isolated case resets temperature before each record.
Neither cadence is a measured duty cycle.

The model reconstructs the two command beams from the disk-mean fields and
checks the forward mapping. Read illumination is interpreted as two simultaneous
Gaussian beams. Their tails add 0.486% of the intended disk's mean read
irradiance at the other disk. The earlier channel calculation included only
the local read contribution. This discrepancy is retained as an uncertainty.

| Incident energy in µJ | Full plane | Intended disk | Other disk | Outside both |
| --- | ---: | ---: | ---: | ---: |
| Read | 2.980618 | 2.515247 | 0.012228 | 0.453144 |
| Command | 0.141988 | 0.119819 | 0.000582 | 0.021586 |

The two disjoint disk partitions leave 15.20% of incident energy outside.
Each partition closes to within 2 × 10⁻²² J before rounding. These numbers
are incident energies. Neither detector counts nor disk area identify heat
deposition.

## Conditional thermal response

For sensitivity only, all incident power becomes heat in a planar Gaussian
sheet surrounded by infinite homogeneous liquid with Franklin's water
constants. The calculation samples the two centers and midpoint. The largest
sampled rise was 0.75306 K under continuous replay and 0.73741 K for isolated
records. At the continuous peak the read contribution was 0.39326 K and the
command contribution was 0.35980 K. Spatially concentrated absorption, other
heat sources and interfaces could produce different maxima. Full planar
deposition is not an upper bound for other geometries.

The kernel spreads the initial lateral Gaussian with variance σ² + 2αt and
multiplies it by the axial diffusion kernel. Integrating in the transformed
time coordinate atan(√(2αt)/σ) removes the zero-time singularity. Differences
of step responses propagate the sampled power histories. Halving the time
step and doubling quadrature resolution changed aligned samples by less than
2 × 10⁻⁸ K. Tests independently integrate the original time kernel, check the
central steady limit and check that power changes cannot affect earlier bins.

A physical interpretation needs independently measured absorption distributions
at each wavelength, routing losses, boundary conditions, thermal properties,
recording cadence and synchronized temperature measurements including baseline
and cooldown. This replay does not couple temperature back to optical output
or membrane dynamics.

## Reproduce

From the Franklin root with the preceding reports present, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.heat40
python -m pytest -q tests/unit/test_bci_heat40.py
(cd runs/bci_duplex && sha256sum -c heat40.sha256)
```
