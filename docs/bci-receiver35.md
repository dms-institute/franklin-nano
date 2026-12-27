# Receiver 35 · inert two-channel checkout

**Decision — integrated physical test on hold.** This package tests a receiver
with synthetic electronic inputs. It contains no device driver, activation
instructions or living test article. There are no measured captures in the
package. A working receiver alone would leave the membrane interface, material
properties, stimulation, optical memory, heating and assembly unverified.

## Rehearsal

The fixture uses the C33 close pairs and the C34 single and overlapping cases.
Each has ten numerical records, four clock phases and a matching flat control.
An independent noise draw and separate per-channel blank estimates make this a
new rehearsal. Differences from C33 or C34 are not evidence of improvement.

| Case | Clean trials | Extra | Missed | Late |
| --- | ---: | ---: | ---: | ---: |
| Single | 35/40 | 2 | 2 | 3 |
| Close pair | 27/40 | 3 | 3 | 6 |
| Same-site overlap | 33/40 | 4 | 4 | 3 |
| Neighbor overlap | 30/40 | 4 | 4 | 8 |
| Flat controls | 160/160 | 0 | 0 | 0 |

A clean trial requires the expected number of calls at each site, each after
its crossing and within 50 µs. Close pairs also need the right order and a gap
of 50 ± 25 µs. Early calls can count as both extra and missed. The clock is
the exposure end, so downstream processing latency is still unmeasured.
The all-clean screen is a conservative diagnostic chosen for this checkout.
No result grants hardware authorization or establishes safety.

## Package and data contract

Use the Franklin repository with the matching scripts and archived C33/C34
inputs. The zip is an exchange package for offline instrument data, not a
standalone simulator. Verify SHA256SUMS inside the unpacked folder. Keep the
package and original instrument files unchanged. No physical acquisition has
been performed. The reference arrays describe detector-domain quantities only.

* targets.npz contains a shuffled row_id vector and 320 records. Each record
  has two channels and 1,600 bins. signal_e gives the expected prompt electron
  contribution before background and direct pickup. pickup is a dimensionless
  interference template. Both already include shutter phase. end_s gives
  relative exposure end times in seconds, including a partial prefix frame.
* manifest.json contains the source digests, calibration assumptions, schedule
  and reference events. The event labels are for scoring only. rehearsal.json
  records synthetic calls. Keep it separate from instrument exports.

For analysis, provide a separate numeric NPZ without pickle. Use scalar Unicode
source equal to external, nonempty receiver_id and kit_sha256 copied from the
manifest. Include the following arrays, with N = 320 and B = 1,600.

| Field | Shape | Meaning |
| --- | --- | --- |
| row_id | N | Integer record identifiers in kit order |
| end_s | N × B | Measured floating exposure end times relative to row trigger |
| counts_e | N × 2 × B | Floating raw electron counts before correction |
| monitor | N × 2 × B | Independent floating pickup monitor in template units |
| reference_e | N × 2 × B | Independent floating reference for the prompt signal |
| clipped, dropped | N × 2 × B each | Boolean instrument fault flags |
| blank_e | 2 × 2 × 256 | Floating background and unit-pickup blanks, then channel and frame |
| blank_fault | 2 × 2 × 256 | Boolean fault flags for both blank conditions |

Retain original timestamp, conversion, blank, calibration and monitor records
for independent review. Copying targets into measured fields invalidates the
test. The analyzer cannot authenticate the acquisition. It treats every
import as external and unverified. A raw file digest binds its report to that
specific export.

The proposed fixture checks reject timing deviations above 1 µs, monitor
deviations above 0.05 and reference deviations above 5% of global peak,
nonfinite data, flags, saturation and invalid blank calibration. These are
software acceptance choices, not measured instrument capabilities. The model
mixing matrix, read brightness, reporter slope and bleaching remain fixed.

## Run from the Franklin root

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.receiver35 rehearse
python -m pytest -q tests/unit/test_bci_receiver35.py
python -m scripts.bci_duplex.receiver35 analyse --raw capture.npz --out review.json
```

The last command requires an external file and a new output path. It returns
nonzero on invalid input or failed trials. A valid capture with failed trials
still produces a report. The prepare command regenerates the reference kit only.
