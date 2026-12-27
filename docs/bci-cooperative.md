# Candidate 03 — cooperative optical memory

This computation-only experiment reuses the [Duplex](bci-duplex.md) Nano/Bio
report. Its SHA-256 is recorded in the output. It tests synthetic pairs of
binary inputs, not neural recordings. Sensing and stimulation were unchanged
and were not revalidated with the new optical components.

## Model

The two pools each have 3,200 centers, a 100 µs lifetime and 60% ordinary
radiative yield. For fractional occupancies x and y, both lose occupancy at
kxy per second. Each encounter removes two excitations and emits at most one
photon in a distinguishable band with probability 0.6. The assumed k is
100,000 per second. These are hypothetical targets selected after a pilot on
seeds 0–3. No material, including carbon dots, has been validated here.
The integrator uses expected populations with detector shot and read noise.
It omits microscopic fluctuations, wavelength-dependent losses and the
physical cost of separating pumps and emissions.

Each 320 µs record uses the existing 20% memory tap. The two six-frame pulses
are separated by two dark frames. The brightest record uses about 17,194
input photons. The ordinary and pair bands share that input. Each detector
incurs background and read noise on every frame. The count ledger residual
was below 6e-11 per record. Changing 8 to 32 substeps changed the nominal
signal by 0.035% in relative L2 norm. This checks counts, not energy or heat.

## Findings

Each of 24 seeds (3100–3123) uses 256 training examples and three balanced
256-trial test phases with a reward reversal and restoration. The readout
fits linear ridge weights. Only the external controller adapts to reward.
With fixed linear sums over frames split at 6, 8, 14 and 20, adaptive accuracy
was 93.57%, 91.54% and 91.34%. The frozen decoder scored 6.02% during
reversal. Resetting before the second input reduced integrated performance
to 49.91%. The timing windows assume a known clock.

With all frames retained, the resolved model scored 90.41%. Suppressing
pair emission while retaining depletion gave 55.27%. A slower interaction
(20,000 per second) gave 72.48%. Restoring the old exchange rate (20,000
per second) gave 55.40%. Equal pump mixing gave 51.48%. The model depends
on selective excitation and weak exchange. One random prior record with no
reset and 10% wrong-pool excitation gave 84.67% with integration. This is a
one-record history test, not a steady-state stream. The direct digital product
scored 98.18%. No general computing advantage or physical validation follows.

## Reproduce from the repository root

Use the saved report or generate it with the Duplex instructions first.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:. OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.bci_duplex.cooperative
.venv/bin/python -m pytest -q tests/unit/test_bci_cooperative.py tests/unit/test_bci_duplex.py tests/unit/test_nano_module_boundary.py
```
