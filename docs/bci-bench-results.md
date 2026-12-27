# Candidate 08 — selecting the receiver checkout

Use the full reference kit in `runs/bci_duplex/receiver-checkout.zip`.
Its README and config specify **860.44 own and 5.57 spill electrons** per
10 µs exposure at rest. The [reduced-light protocol](bci-bench.md) and
`bench-kit.zip` are the 65% challenge. Both use the same source schedule,
calibration checks, timing template, scoring rules and raw file format.

The reduced-light pass on the original rehearsal seed barely cleared the
paired timing limit, with 496/512 pairs and a 95.29% lower confidence
limit. This motivated a three-seed sensitivity test on all paired records.
Use the full reference setting for initial checkout. It is the only tested
level that met the margin criterion on every run.

| Read level | Pair hits per 512, exact markers | Pair hits per 512, adverse markers | Lowest adverse lower limit |
|---|---|---|---|
| 65% | 494, 494, 494 | 478, 477, 471 | 89.74% |
| 80% | 504, 497, 502 | 494, 481, 491 | 91.92% |
| 100% | 507, 511, 510 | 498, 502, 505 | 95.76% |

The [margin report](../runs/bci_duplex/bench_margin.json) holds the 512
paired stimuli fixed and draws fresh shot and read noise with seeds 83001
through 83003. It assumes exact gain calibration. A hit under adverse
markers must tolerate up to 2 µs additional absolute error per site and
4 µs on the gap. The 25 µs gap tolerance automatically preserves the
order of a 50 µs pair. These are worst-case perturbations of the timing
reference, independent of the detector observations. Exact one-sided
binomial limits are per run. They describe performance under modeled noise
on this schedule. Repeating the same optical profiles does not test new
waveform families. Selection on these results requires independent hardware
confirmation.

## Reproduce from the repository

Use the Franklin virtual environment with modules/nano, modules/bio, src
and the repository root on PYTHONPATH. The commands below assume the
Candidate 06 and 07 reports already exist. Run the three negative controls
individually. Each should write a report with failed checks and exit 1.

```sh
python -m scripts.bci_duplex.prepare_bench
python runs/bci_duplex/bench/bench.py rehearse nominal
python runs/bci_duplex/bench/bench.py rehearse skew
python runs/bci_duplex/bench/bench.py rehearse leak
python runs/bci_duplex/bench/bench.py rehearse low_light
python -m scripts.bci_duplex.prepare_bench package
python -m scripts.bci_duplex.bench_margin
python -m scripts.bci_duplex.bench_reference
python runs/bci_duplex/bench_reference/bench.py rehearse nominal
python runs/bci_duplex/bench_reference/bench.py rehearse skew
python runs/bci_duplex/bench_reference/bench.py rehearse leak
python runs/bci_duplex/bench_reference/bench.py rehearse low_light
python -m scripts.bci_duplex.bench_reference release
```

In the skew control, B shifts by 60 µs relative to the independent pickup.
In the leak control, artifact light at the signal detectors increases to
2.5 times its calibrated value while the monitors remain unchanged. In
the low-light control, source intensities fall to 55% after calibration.
These controls test failure detection. No instrument has been operated.

## Full receiver rehearsal

The [four-channel dry run](../runs/bci_duplex/bench_reference/nominal.json)
at the full reference level used schedule seed 81001 and noise seed 82001.
The scored set had 2,048 records after four calibration records. Each site
met the timestamp tolerance on 1,024/1,024 events, with zero false calls
in 2,048 silent site opportunities. The 95th percentile absolute time error
was 12.55 µs. Six paired records missed the gap tolerance despite recovering
both individual timestamps and order. Pair recovery was 506/512 with a
one-sided 95% lower limit of 97.70%. All 2,048 digital XOR decisions were
correct. This result tests event flags only. It provides no evidence of
reservoir computing or stimulation.

## Evidence needed after the checkout

Preserve the original four-channel acquisition, independent marker and
clock logs, offset and conversion calibrations, and the scored report.
Repeat after an independent recalibration. Inspect missed pairs before
changing the template or thresholds. If the hardware cannot reproduce the
calibrated counts, record the measured distribution and update the optical
budget before drawing conclusions. An optical emulator cannot establish
that a nanoscale emitter generates these signals, that the receiver resolves
nearby sites in a specimen, or that stimulation, retention and computing
work together. These remain separate open requirements.
