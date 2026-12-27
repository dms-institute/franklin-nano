# Receiver timing 36

The integrated device remains on hold. These are electronic receiver simulations
against the Receiver 35 target waveforms. There are no measured response,
processing latency or brightness stability data.

## Timing evidence

The original rehearsal included both early and late calls. A trailing average
of 16 completed frames reduces timing scatter. The fixed threshold of −15.849 mV
is an optical estimate used to anticipate the zero crossing. It was fitted to
noiseless interior gains 0.95, 1 and 1.05 with a 5 µs assumed processing delay.
Each call uses the end of the last contributing exposure plus processing delay.
No timestamps are backdated. The optional normalization estimates the resting
level separately on each channel from 180 initial full frames (1.8 ms) and
starts scoring only after the next 16 frames. This is a triggered fixture
with a known quiet prefix. It cannot establish continuous monitoring.

The simulation replays 16 active records and their flat controls, with four
shutter phases and eight noise draws per record. The two outer gains were held
out of threshold fitting. Earlier development saw these waveform families,
including the sensitivity to brightness. The 512 trials are correlated.
Fresh noise uses seed 360100 plus draw index. The older detector sees the
same nominal camera counts and 5 µs processing delay.

| Receiver and condition | Clean events / 512 | Clean close pairs / 128 |
| --- | ---: | ---: |
| Previous | 378 | 74 |
| Trailing average | 484 | 113 |
| Trailing average with 15 µs delay | 461 | 104 |
| Trailing average, 3% dimmer | 59 | 6 |
| Trailing average, 3% brighter | 17 | 1 |
| Normalized | 480 | 112 |
| Normalized, 3% dimmer | 494 | 115 |
| Normalized, 3% brighter | 495 | 120 |
| Normalized, 3% brighter after calibration | 34 | 3 |

Every branch passed 512 flat controls. Of the 16 normalized close-pair
failures, 11 missed the gap requirement despite on-time calls. The abrupt
brightness change affected both ports after the quiet interval. Flat controls
alone missed that failure. A physical receiver evaluation needs independent
evidence of within-record gain stability and actual end-to-end latency.
The first-site memory result and the simulated material assumptions from
Candidate 34 remain unresolved.

## Reproduction and external review

From the Franklin root with the Receiver 35 kit present, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.timing36
python -m pytest -q tests/unit/test_bci_timing36.py
```

To review an independently acquired [Receiver 35 export](bci-receiver35.md),
run the same module with --raw capture.npz --out review.json and --latency-us
followed by the assumed processing delay in microseconds. The importer checks
the archived filter and input provenance, retains the original zero-delay
analysis and applies the normalized detector. It returns nonzero on invalid
data or any failed trial. The reviewed file remains external and unverified.
A constant delay is a scenario assumption. It cannot demonstrate timing jitter
or substitute for measured per-event processing times.
