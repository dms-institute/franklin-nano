# Franklin 30 • matched single-unit checkout and interface load audit

**Simulation only (`physical_test_ready: false`, `physical_validation: false`).**
This offline kit updates the [Franklin 16](bci-fixture16.md) single-unit inert
checkout to match the current integrated array design (retaining all emitted
light on the direct path instead of diverting 20% to the removed memory tap).
It is a data contract and instrument resolution screen on an isolated,
nonliving electrical fixture. It contains no hardware drivers and makes no
claim of biological response, manufacturing feasibility, or thermal safety.

## What changed from Franklin 16

* `article` settings come directly from the current array report (`memory_fraction`
  updated to match the active array, `side=1`).
* `charge_targets_c`, `read_energy_at_article_j`, `command_energy_at_article_j`,
  and `max_dummy_sd_c` are recomputed against the matched single-unit budget.
* The companion load audit compares the assumed actuator capacitance against
  two planar double-layer estimates computed from Franklin Nano's continuum
  electrolyte impedance (`transport.impedance_spectrum` in citrate/gold
  conditions) at `1 / (2 pi tau_s)`: the actuator face area alone and half the
  full sphere surface area.

## Files and order

Keep the kit immutable. Use a single article identifier across all 4,800 rows
of `schedule.csv` (300 randomized blocks × 16 conditions). Use a separate copy
of `dummy.csv` for the two-polarity charge reference, replacing nominal
injections with independently calibrated values in coulombs and recording
`before_c`, `response_c`, `clipped`, and `dropped`. Retain all original
instrument records and calibration certificates.

## Export for Franklin

Export a numeric NumPy NPZ file (no pickled objects) with `N = 4,800`:

* Scalar Unicode `article_id` and `manifest_sha256` (SHA-256 hex digest of
  `fixture30/manifest.json`).
* Scalar `sample_period_s = 0.000010` and `row_id` `0..N-1`.
* Length-`N` arrays `sync_error_s`, `clipped`, and `dropped`.
* Arrays `detected_e` and `voltage_v` with shape `(N, 320)`.
* Arrays `on_current_a` and `off_current_a` with shape `(N, 5)`.

Run from the Franklin Everything root with its Python environment active:

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.stack30 plan
python -m scripts.bci_duplex.stack30 rehearse
python -m scripts.bci_duplex.stack30 analyse --raw capture.npz --dummy calibration.csv
```

Use `--kit` to point at an unpacked directory. The analyzer verifies every file
against a fresh reconstruction of the kit, rejects mismatched
`manifest_sha256` digests, checks both polarity gain references within ±10% of
unity at five standard errors, and scores all ten paired contrasts. Exit `1`
indicates an unresolved screen or invalid capture. A pass remains an
unverified external observation pending independent review of raw records,
article identity, blanks, and calibration.

## Load and geometry audit findings (`runs/bci_duplex/stack30.json`)

| Load case (`1 mM` aqueous KCl, `298 K`) | Capacitance | RC `tau_s` | Area multiplier for `500 fF` | Array charge (on / off) | Active `[target, neighbor]` |
| --- | ---: | ---: | ---: | ---: | --- |
| Assumed target (`500 fF`) | `5.00e-13 F` | `50.0 µs` | `—` | `±19.06 fC` | `[True, False]` |
| Actuator face (`2.327e-15 m²`) | `8.40e-17 F` | `8.4 ns` | **`5,951×`** | `±0.005 fC` | `[False, False]` |
| Half of 200 nm sphere (`6.283e-14 m²`) | `2.27e-15 F` | `227 ns` | **`220×`** | `±0.137 fC` | `[False, False]` |

Even raising electrolyte concentration to `150 mM` at `310 K` (`λ_D = 0.78 nm`)
yields `1.03 fF` on the actuator face (`486×` short) and `27.8 fF` on half the
sphere (`18.0×` short). Reaching `500 fF` inside `200 nm` requires a measured
high-surface-area/porous electrode or high-κ dielectric structure (or a
different actuation mechanism).

All five matched single-unit rehearsals reproduced the expected screens
(`[True, True, True, False, False]`): three nominal runs at `0.02 fC` gate SD
passed, the `0.10 fC` noise control failed, and the flat-voltage control failed.
