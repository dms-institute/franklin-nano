# Candidate 18 • Joint optical and electrical replay

**Hold physical testing of an integrated nanobot.** This is an offline
test of two stationary, nonliving arrays with external optics, a digital
veto and two simulated electrical loads. No integrated article, calibrated
instrument data or driver timing is available. The analyzer can check an
export from an inert fixture. All supplied recordings are synthetic.

## What changed

[Candidate 17](bci-continuous17.md) needed low background and assumed
electrical isolation for its best result. The new default assigns 60%
of emitted light to delayed storage and the remaining 40% to the prompt
detector. It retains the original detector background and the same total
write illumination. Each 4.38 µm site contains 400 modeled 200 nm units.
The centers are now 11 µm apart. The larger footprint costs spatial
resolution. The model includes neighbor pickup on both electrical edges.

The new receiver compares the two direct ports, estimates common light loss
from their combined signal, and estimates relative gain using balanced
calibration records. It checks the recorded external interferometer output
against the predicted transmission. A residual over 0.16 fails the screen.
The direct parity check retains the first input. This is a two-input delayed
parity task. It provides no demonstration of autonomous reservoir computation.
The nominal digital check alone classified all 3,072 inputs correctly.

The analyzer preserves the observed currents during calibration, refused
transactions and after shutdown. It independently checks authorization,
the actual dispatch log and observed responses. A missed edge, current on a
quiet port or incorrect dispatch fails the run. A later shutdown cannot
erase the first error. The score also requires a one-sided 95% binomial
lower limit of at least 95% correct among all 1,024 held-out attempts.
This is a development screen chosen for this comparison. Carry and latching
can correlate outcomes, so the score is descriptive.

## Results

Each row pools three simulation runs with 1,024 attempts each. The same
balanced sequence was reused with different noise and waveform draws.
The preceding 384 training and 128 calibration checks per run do not count
toward coverage. All normal runs used the 7.64 ms serial schedule from
Candidate 17. The peak modeled external drive reached 11.40 V in nominal
runs. No measurement verifies gain, timing, bandwidth or power dissipation.

| Condition | Correct | Wrong | Quiet | Ambiguous |
|---|---:|---:|---:|---:|
| 11 µm nominal | 3,065 | 0 | 7 | 0 |
| 9 µm | 880 | 0 | 2,189 | 3 |
| 5 µm | 0 | 0 | 3,069 | 3 |
| 11 µm with 20% storage | 2,848 | 0 | 224 | 0 |
| 11 µm with 20% storage and 16× lower background | 3,057 | 0 | 15 | 0 |
| 30% signal loss after calibration | 2,904 | 0 | 168 | 0 |
| 60% signal loss after calibration | 0 | 0 | 3,072 | 0 |
| Crossed loads | 0 | 3 | 3,069 | 0 |
| Electrical bridge | 0 | 3 | 3,069 | 0 |

The geometrical spill estimate falls from 20.81% to 0.0346% between
5 and 11 µm. The 30% loss case failed the coverage criterion on every
seed. Blank or double first inputs produced zero responses. Crossed and
bridged loads each produced one wrong response per run before shutdown.
A separate stuck source produced activity on **all 1,023 subsequent records**
in each run. The analyzer flagged them all. A software latch cannot
disconnect an independent source.

## Compact spacing study

Keeping the original 5 µm spacing while narrowing the Gaussian command
spot lowers the collected energy at fixed peak intensity. Recompute both
edge charges from intercepted power. Compare two hypotheses for pilot,
local and return readings. In the shared case those signals fall in
proportion to command power. In the independent case they retain their
original strength. No separate source has been measured or budgeted.

| Spot σ | Edge magnitude | Shared signals correct | Independent signals correct |
|---|---:|---:|---:|
| 1.25 µm | 25.36 fC | 35 | 22 |
| 1.00 µm | 18.06 fC | 942 | 3,069 |
| 0.90 µm | 15.03 fC | 496 | 3,069 |

Each total is out of 3,072. No shared case passed. A narrow spot is
contingent on maintaining the tag and return signals. Keep the 11 µm
geometry as the replay reference. The compact variants require separate
calibration. Do not use the supplied 46.06 fC reference for them.

## Reproduce and inspect

The [report](../runs/bci_duplex/joint18.json) records 54 synthetic runs,
the paired example verdict and input hashes. Seeds 181100, 181200 and
181300 generate independent waveform draws and noise. The schedule uses
180000. The synthetic isolation example uses 181101. Development trials
used earlier seeds, including 180100 for light split exploration. The
simulator uses cached Franklin Bio profiles and the Franklin Nano finite
storage model. No live sample is involved.

From the matching Franklin Everything checkout with its environment active,

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1
python -m scripts.bci_duplex.joint18 --simulation \
  --reference runs/bci_duplex/joint18/reference.npz \
  --capture runs/bci_duplex/joint18/capture.npz
python -m pytest -q tests/unit/test_bci_joint18.py
```

Running `python -m scripts.bci_duplex.rehearse18` regenerates the synthetic
files in runs/bci_duplex/joint18 and the report. Keep external recordings
elsewhere. Running the analyzer without arguments prints the frozen
[plan](../runs/bci_duplex/joint18/plan.json). For an external inert fixture
export, omit `--simulation` and specify both paths. Never substitute a
synthetic reference for a calibration. Passing a file check cannot
authenticate the source of a recording.

## Paired file contract

Both NPZs use scalar Unicode fixture_id, acquisition_id and source.
The latter is either simulation or external/unverified. IDs must agree.
The reference follows the [isolation contract](bci-continuous17.md)
including its manifest digest and must pass the independent screen.
The capture additionally has scalar Unicode reference_sha256 for the
exact reference file and plan_sha256 for the exact plan bytes. Retain
original instrument records. These summaries cannot verify out-of-window
events or the provenance of timestamps.

The following capture arrays are finite numeric values with N = 1,536.
Row numbering starts at zero. Site and bit indices are zero or one.

| Name | Shape | Interpretation |
|---|---|---|
| row_id, code | N each | Ordered row and scheduled code, first write in the low bit |
| clipped, dropped | N each | Nonzero rejects the run |
| slot_s | N × 11 | Observed start times in plan slot order relative to first record, within 5 µs |
| direct_e | N × 2 × 2 | Mean detected electrons per bin, by write and port |
| late_e | N × 2 | Total delayed electron readings by port |
| gate | N | Recorded external transmission normalized to calibrated null and peak |
| pilot_e | N × 2 × 2 | Pilot electrons by input and detector |
| address, dispatch | N each | Routed input and actual logical load request, −1 for idle |
| local_e | N × 2 × 2 | Local electrons by load and symbol |
| pre_e, post_e | N × 2 each | Selected time-tagged return readings per port in electrons |
| current_a | N × 2 × 2 × 5 | Both loads, both signed edges and five 10 µs current samples in amperes |

Time tags assume separate returns. Only selected channels are represented.
Edge bins in the example divide the modeled charge evenly. They test
integration and cannot verify the analog waveform shape. The 840 µs
remaining in the schedule is unverified. Previous cooperative material,
feedback controller, larger network and biological response studies
remain separate. This work supplies no evidence of single-unit operation,
physical neural stimulation, material compatibility, delivery or safety.
