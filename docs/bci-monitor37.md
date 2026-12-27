# Receiver 37 · independent source monitoring

The integrated device remains on hold. Franklin now accepts an additional
independent brightness reading per detector channel and exposure for the inert
checkout. This is a hypothetical optical path. No monitor hardware or physical
capture is available here.

## What changed

The Receiver 35 prompt reference contains the event modulation, and its pickup
monitor tracks command interference. Neither measures the independent source
brightness needed to correct a step. This replay adds two distinct source
readings. After subtracting blanks and command pickup, the decoder divides
only the prompt component by each source reading relative to the mean of its
180 quiet frames. The frozen Receiver 36 filter follows. Only completed
exposures are used. The initial quiet period is still required.

Assumptions include 20,000 detected electrons per source channel per full
10 µs frame, 3 electrons RMS read noise, a 40,000 electron well and 5 µs total
processing latency. A hypothetical 1% upstream tap would require 1/0.99 times
the source power to preserve the existing illumination. The assumed count
level is independent of that estimate. Actual conversion efficiency, available
power, latency, matching and thermal load remain unverified. This tap is
separate from the existing 20% emission allocation to optical memory.

## Held-out rehearsal

The frozen timing model and held rows are from Receiver 36. Eight new noise
draws use seeds [370000, draw]. The 512 active and 512 flat replays per case
reuse 16 active waveforms and four camera phases. The counts are correlated.
The no-monitor controls reuse exactly the same main detector frames.
The transient and lag cases also share these frames.

| Condition | Clean active / 512 | Clean close pairs / 128 |
| --- | ---: | ---: |
| Stable, no monitor | 487 | 112 |
| Stable, monitored | 482 | 109 |
| 3% brighter after calibration, no monitor | 31 | 3 |
| Same step, monitored | 487 | 115 |
| Same step, 1,000 monitor electrons | 429 | 95 |
| Opposite 3% excursions at frames 370–409 | 483 | 111 |
| Same excursions with 40 µs monitor response lag | 461 | 96 |
| 3% increase on channel zero invisible to monitor | 166 | 12 |

All flat controls passed, including the unobserved change. A clean flat control
does not establish accurate timing. The monitor can track common source changes
but fails to observe changes after the tap. The test cannot establish a stable
membrane interface, independent stimulation performance or optical memory.

## Reproduce and review a capture

From the Franklin root with Receiver 35 and Timing 36 artifacts present, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.monitor37
python -m pytest -q tests/unit/test_bci_monitor37.py
```

For external review, supply the [Receiver 35 contract](bci-receiver35.md)
with three additional arrays shaped (320, 2, 1600). source_e contains
independent floating electron counts corrected for monitor background,
source_end_s contains floating exposure end times relative to the row trigger,
and source_fault contains boolean clipping, dropout or calibration fault flags.
The prefix monitor sample is ignored for decoding but must be a valid positive
reading. Any fault, nonpositive or saturated value, nonfinite sample, clock
reversal or timestamp mismatch over 1 µs rejects the file. Matched timestamps
do not exclude internal response lag. Retain the original calibration records.

Use the same module with --raw capture.npz --out review.json and --latency-us
followed by an assumed total delay. The analysis retains the original Receiver
35 zero-delay result, returns nonzero on failed trials and never certifies
physical validation. The importer cannot authenticate independent acquisition.
