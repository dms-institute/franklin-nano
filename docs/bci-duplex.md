# Candidate 02: Duplex Optical Tile (`bci_duplex`)

Candidate 02 replaces the assumed fixed-electron budget of Candidate 01 with a
coupled physical budget computed from the Franklin Nano microscope PSF,
single-unit optical device parameters, and Bio Hodgkin-Huxley membrane
dynamics.

## Architecture

Each site is a **10 × 10 tile (100 units)** at 240 nm pitch (2.36 µm total
span, well inside the 5 µm site spacing). Each 200 nm unit splits its surface
between:

- **Optocapacitive actuator** (`actuator_fraction = 0.25`): driven by a
  Gaussian command beam (`command_sigma_m = 2.5 µm`), giving a 15.6% neighbor
  command spill ratio at 5 µm spacing.
- **Voltage reporter population** (`2,000` reporters/unit, `47.1 nm²`/reporter)
  with 80% of emitted photons routed to a direct timing channel and 20%
  (`memory_fraction = 0.20`) routed to a two-pool optical memory tap.
- **Receiver**: disjoint `3.6 µm` bins (`quantum_efficiency = 0.90`,
  `well_e = 5,000`, `read_noise_e = 1.2 e`, `background_e = 20 e`,
  `leakage_e = 80 e`, `reference_gain = 4.0`). Integrated vectorial PSF yields
  **833.0 direct electrons / 10 µs bin** and **1.37 electrons** neighbor
  crosstalk (`0.16%`).
- **Blind timing decoder** (`franklin_nano.simulation.optical_link.timing.Reader`):
  unmixes the two channels, normalizes rolling window variance to eliminate
  template-end bias, and refines timestamps with a local maximum-likelihood
  step on the rising edge using a whole-record median resting-light estimate.

## Held-out simulation results (`runs/bci_duplex/report.json`)

| Requirement | Result (n = 200 held-out blocks/condition) | Status |
| --- | --- | --- |
| Geometry fits within 5 µm spacing | 2.36 µm tile span (`100` units, `0.545` fill) | PASS |
| Selective actuation (`gain = 0.90–1.10`) | Target fires `6.82–7.00 ms`; neighbor strictly silent (`0` off-target spikes) | PASS |
| Ordered dual actuation (`50 µs` command gap) | All gains ordered; `36.4 µs` electrical gap | PASS |
| Sensitivity ≥ 90% (all 6 conditions, ± command) | **99.5%–100.0%** across all conditions | PASS |
| False positive rate ≤ 1% / silent site / 100 ms | **0 / 1,400** silent site-blocks (`< 0.22%` 95% upper bound) | PASS |
| Pair recovery ≥ 90% (order + timestamps + gap ≤ 25 µs) | **95.0%–99.5%** (`p50 = 4.9–5.9 µs`, `p95 = 13.7–16.8 µs`) | PASS |
| Zero detector clipping | **0 / 1,800** blocks | PASS |
| External adaptive controller (delayed XOR + reversal) | **100.0% → 97.3% → 97.3%** (10 seeds) | PASS |
| Passive two-pool optical memory (linear XOR readout) | **51.9% / 50.9% / 50.7%** (chance) | **FAIL** |

### Stress margins (`n = 64` held-out blocks)

- **PASS**: 2 mm pure-water path (`98.4%` pair / `100%` actuated), 85%
  one-way transmission (`90.6%` / `100%`), `250 nm` lateral drift (`96.9%` /
  `100%`), `75%` live reporter fraction (`96.9%` / `100%`), `+10%` command
  reference scale (`95.3%` / `100%`).
- **Boundary**: `-10%` command reference scale drops pair recovery to `87.5%`
  (`98.4%` actuated, `0` false calls).
- **Material requirement**: Replacing the declared `+40% / 100 mV` (`target`)
  reporter spec with either the raw `dot_shape` curve or `vf_proxy` (`45.7`
  e/bin) drops detection to `0%`.

## Open physical gaps (not yet solved)

1. **Passive optical memory cannot solve linear XOR under shot noise**:
   In a passive two-pool saturable absorber, saturation of pulse 2 leaves
   `[1, 1]` on the wrong side of the `(0, 1)–(1, 0)` hyperplane in the
   `(pulse1, pulse2)` plane, leaving only a tiny second-order temporal shape
   distortion (`eff_snr ≈ 0.04`). Solving XOR optically requires either a
   separate cooperative/upconversion emission band (`∝ x0 * x1`), stimulated
   cross-depletion of stored excitations, or keeping the nonlinear product in
   the external controller.
2. **Voltage reporter material**: Requires an experimentally verified
   biocompatible reporter achieving ~`+40% / 100 mV` contrast at `20 µs`
   response time and `833 e / 10 µs` detected brightness.
3. **In-vivo unknowns**: Tissue scattering, thermal heating, chronic
   photobleaching, immune response, delivery/anchoring, and in-vivo actuator
   coupling are not modeled.

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
.venv/bin/python -m scripts.bci_duplex
.venv/bin/python -m pytest -q tests/unit/test_bci_duplex.py tests/unit/test_nano_module_boundary.py
```
