# Franklin 16 • inert optical and electrical checkout

This offline kit is for a stationary surrogate on an isolated electrical
fixture. It is a data contract and a test of instrument resolution.
There is no hardware driver. No physical article or exposure limit has
been qualified. Do not use it to drive a biological sample.

## Files and order

Keep the kit immutable. The authoritative overrides for the 200 nm unit
are in fixture.json. Its settings derive from the Candidate 15 tile.
Read the randomized schedule in order. Use a single article identifier
for the whole run. Each of 300 blocks covers the 16 combinations of
presence, reference level, read flag and dummy command flag. Setpoints
represent settled electronic inputs. A row is a stationary acquisition.
A missing row, a clipped gate, drift of the reference exceeding 1% of its
span, or a synchronization error above one bin invalidates the capture.

Use a separate copy of dummy.csv for the two-polarity charge reference.
Keep the nominal ordering. Replace nominal injections with independently
calibrated values in coulombs. Enter the blank and response integrals in
coulombs and clipping and loss flags as 0 or 1. Retain the original
reference records. A missing or unresolved reference blocks acceptance.

## Export for Franklin

Use a NumPy NPZ file with numeric arrays, no pickled objects. N is 4,800.
Use the exact schedule row order and preserve the original instrument
records separately. No synthetic noise is added during analysis.

* Scalar Unicode article_id and manifest_sha256, the latter being the
  SHA-256 hex digest of the kit manifest.json bytes.
* Scalar sample_period_s equals 0.000010. row_id is 0 through N−1.
* Arrays sync_error_s, clipped and dropped have length N.
* detected_e and voltage_v each have shape (N, 320). Use electrons per
  bin and independent reference volts. The optical total is divided by
  64 for comparison to a 50 µs gate. Each row still counts only once.
* on_current_a and off_current_a each have shape (N, 5). Use amperes in
  the two separately synchronized edge windows. Each edge is integrated
  once. Preserve the energy and timing metadata of the full recording.

Run from the Franklin Everything root with its Python environment active.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
python -m scripts.bci_duplex.fixture16 analyse --raw capture.npz --dummy calibration.csv
```

The default kit is runs/bci_duplex/fixture16. Use --kit to select a
different unpacked location. The analyzer verifies the plan against a
fresh reconstruction, checks the two gain references and scores ten
paired contrasts. Both gain intervals must fit within ±10% of unity.
Each directional contrast must exceed five standard errors. Exit 1
means an unresolved screen or invalid input. A pass is an unverified
external observation pending inspection of the original instrument
records, article identity, blanks and calibration. It does not establish
single-event readout, memory, routing, stimulation or thermal safety.
