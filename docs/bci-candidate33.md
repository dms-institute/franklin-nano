# Candidate 33 shared voltage replay

Simulation only. Physical validation and physical test readiness remain false.

The Candidate 32 timing benchmark read earlier event traces. Its independent
XOR task used separate optical patterns. Neither score demonstrates joint operation.
Candidate 33 batches the existing Franklin Bio channel model, then uses its actual
voltages in the Franklin Nano reporter. A single local command array drives both
the channel calculation and optical pickup. Read pickup uses the irradiance
inferred from the reporter budget. The inherited 16 × 16 optical grid has
512,000 reporters per site, replacing the inconsistent 800,000 used for packing.
The resulting projected coverage of 14.12% excludes memory, anchors and other
membrane occupants. The grid remains an optical approximation.

## Results

The 21 numerical records cover both directions of single and paired commands at
five gains and one read-only control. Four shutter offsets with seeded camera
noise give 84 replays, not 84 independent membrane simulations. The receiver
reads continuously. The earliest true crossing at 3.704 ms follows the last
command edge at 3.05 ms. This run does not establish detection of an unrelated
crossing during a command.

| Trial | Clean trials | On time | Late | Missed | Extra |
| --- | ---: | ---: | ---: | ---: | ---: |
| Read only | 4/4 | 0 | 0 | 0 | 0 |
| Single | 37/40 | 37 | 2 | 1 | 1 |
| Paired | 20/40 | 69 | 8 | 3 | 3 |

Clean trials require the exact commanded sites and counts, causal detection
within 50 µs, no clipping and, for pairs, the correct order and a gap of
50 ± 25 µs in both the voltage reference and calls. Nine paired trials had
two on-time calls but failed the gap requirement. No clipped bins or calls
in the voltage-frozen optical control occurred. This checks modeled reporter
pickup only. Direct command leakage into the camera is uncalibrated.

The same normalized emission feeds both the prompt path (80%) and a
hypothetical two-pool optical bank (20%). The largest absolute photon ledger
residual was below 0.000001 photon. No trained task was scored on these records.
The assumed materials, routing, fixed three-pass voltage approximation, independent
sites, and lack of physical calibration limit interpretation. No heat or safety
qualification follows from this run.

## Reproduce from the Franklin root

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.traces33
python -m scripts.bci_duplex.candidate33
python -m pytest -q tests/unit/test_bci_candidate{32,33}.py
(cd runs/bci_duplex && sha256sum -c {traces33,candidate33}.sha256)
```

The second command verifies the saved voltage data and its sources before replay.
The receiver uses seed [330000, record index, phase index]. The voltage-frozen
control repeats each seed. The JSON report retains calls and the trace index.
