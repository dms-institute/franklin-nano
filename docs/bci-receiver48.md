# Receiver 48 · timing under optical loss

Keep Candidate 47 as the confirmed output. Use a second, software-only
estimate to flag possible events for analysis. A hint never replaces a
confirmation or drives an output. This is an offline evaluation on fixed
synthetic signals. No hardware or physical material has been qualified.

## What changed

Score the first call on each port between zero and 25 µs after the reference
crossing. Reject early calls, duplicates and wrong ports. Also score the
0–50 µs window. Both scores use correct ordering and gap error within 25 µs
of the true gap. The 25 µs causal window is a stricter diagnostic than the
previous retrospective timestamp metric. No timestamps are backdated.

The centered decoder moves the existing threshold toward a 12.5 µs mean
delay. The second decoder weights 31 completed frames by the rising slope
of a median calibration trace. Both use earlier Franklin calibration
records at gains 0.95, 1 and 1.05. Evaluation uses the outer two gains,
with new detector noise. These records were used in earlier design reviews.
They share a simulator and are not independent hardware measurements.

| Integrated replay, 512 records | Baseline | Centered | Weighted |
|---|---:|---:|---:|
| Clean within 25 µs | 243 | 350 | 298 |
| Clean within 50 µs | 500 | 396 | 490 |
| Early events out of 768 | 2 | 119 | 14 |

The 512 records reuse 16 active trajectories at four clock phases and
eight noise draws each. All 512 frozen-voltage records were clean. No
calls occurred in 100 quiet 100 ms windows per command condition for each
decoder. This sample alone cannot establish a 1% false-call upper bound.

## Integration sensitivity

For the separate 50 µs pair challenge, copy the earlier waveform five
frames later during synthetic command pickup, leaving the waveform fixed.
The four source cases are repeated across two command targets, four phases
and 16 noise draws. Baseline and weighted paths saw identical detector
samples in each condition.

| Assumed signal loss | Baseline pairs within 25 µs | Weighted pairs within 25 µs |
|---|---:|---:|
| None | 177/512 | 264/512 |
| 20% | 175/512 | 229/512 |
| 40% | 142/512 | 200/512 |

The loss values are hypothetical. Calibration knows the static loss.
Background and command leakage stay fixed. This tests the receiver's
dependence on optical throughput. It cannot establish chemical compatibility,
stability, simultaneous physical actuation or fit. The two paths assume
parallel processing with 5 µs latency. Real transport and compute delays
remain unmeasured. The memory bypass remains in effect.

Reproduce with Franklin Nano and Bio available using
`python -m scripts.bci_duplex.receiver48` and
`python -m pytest -q tests/unit/test_bci_receiver48.py`.

## Advisory result

Only the first weighted call per port that precedes its first confirmation
is eligible. A tie produces no hint. Of 258 hints in the integrated replay,
194 landed within the strict window and preceded confirmation by an average
10.21 µs. Thirteen were premature and 51 were late. All were followed by a
confirmation within 50 µs. This timing comparison uses ground truth only
for scoring. A live consumer cannot know which hints are premature.
