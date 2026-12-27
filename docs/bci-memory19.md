# Candidate 19 • Where does the delayed computation happen?

**Hold integrated physical testing.** The current simulation supports an
external nonlinear readout of stored light from two arrays. It does not
establish an autonomous photonic reservoir in one particle. No measurements
of an integrated article entered this report.

## Single-particle limit at the current operating point

The [earlier bound](bci-matched.md) used half power, 20% storage and an
empty start. This [new bound](../runs/bci_duplex/memory19.json) uses the
[Candidate 18](bci-joint18.md) full write, 60% storage, 11 µm spacing,
2,000 centers per unit and the current collection model. It allows arbitrary
initial occupancy independent of the new message, including residual
occupancy after the previous record. It covers one delayed observation of a
fresh, equiprobable pair of binary inputs. It excludes prompt samples,
future records, a known test sequence and alternate material models.

Grant an ideal observer the two waveform shapes, second bit, initial state
of every center and identity of the source of every detected photon. Deciding
parity then only requires the first bit. Each center has one opportunity for
a late detection. For probabilities p and q under the two first-bit choices,
the affinity is √(pq) + √((1−p)(1−q)). Take the smaller affinity of the two
possible starting states separately at each site. Raise their product to the
number of centers per site. This lower bound B on joint affinity gives an
accuracy ceiling of (1 + √(1−B²))/2. The unit test checks this bound against
exact enumeration of the two-center observation laws for all starting states.

Across 7,056 equally weighted held-out profile pairs the **mean ceiling is
65.05%** with one particle at each of two sites. The most favorable pair is
65.27%. Even collecting every radiated photon during the gate gives a mean
ceiling of 87.35%. Resetting between writes gives exactly 50%. At 16 units
per site the mean ceiling with modeled collection is 94.19%. These limits
apply to the stated delayed channel, independently of classifier design.
They are not measurements or a general limit on nanocomputing.

## Separating the material and the external gate

A least-squares linear readout sees one or both delayed counts. The second
method feeds a fixed linear difference into the external Mach–Zehnder gate.
Its gain and offset are frozen after training. Neither method sees prompt
samples or the true previous input at prediction time. The gate uses a
separate 128-record calibration check and declines uncertain readings.
No output is connected to this computational experiment.

Each row combines three runs of 1,024 attempts, after 384 training records
and 128 calibration checks per run. The linear readout always decides.
The last two columns count only confident decisions after calibration.

| Units per site | Linear correct, both ports | External gate correct | External gate wrong |
|---|---:|---:|---:|
| 1 | 1,557 | 0 | 0 |
| 16 | 1,541 | 0 | 0 |
| 64 | 1,558 | 0 | 0 |
| 144 | 1,617 | 2,665 | 40 |
| 256 | 1,685 | 3,012 | 0 |
| 400 | 1,736 | 3,063 | 0 |

No run at 64 or fewer units passed gate calibration. At 400 units,
shuffling the first write among held-out trials left 1,554 correct and
1,511 wrong confident decisions. Resetting the bank between writes
prevented calibration on all three seeds. The first input matters.
These checks do not establish useful nonlinear computation inside the
material. They also cannot exclude other learned readouts.

On the exact [archived record](../runs/bci_duplex/joint18/capture.npz),
the one-port linear fit classified 512 of 1,024 correctly, the two-port fit
589 and the new external gate 1,024 before abstention. It accepted 1,022.
The prior electronic check alone classified all 1,024 correctly.
External gate noise was redrawn for this comparison.

Without prompt information the isolated 400-unit gate accepted 878 blank
and 991 double first inputs in separate 3,072-attempt challenges. Thirty
percent signal loss caused three accepted errors. Keep the original
electronic checks in the integrated simulation.

## Reduced array in the guarded electrical simulation

[Paired runs](../runs/bci_duplex/scale19.json) keep the Candidate 18
receiver, digital veto, two dummy loads, edge monitor and shutdown behavior
unchanged. Each geometry uses its own projected area, intercepted energy,
detected flux, storage capacity, beam spill and expected charge. In the
shared case the pilot, local and return signals scale with intercepted
command power. Each row uses 3,072 attempts per condition.

| Units per site | Width | Charge per edge | Nominal correct | Correct after 30% loss |
|---|---:|---:|---:|---:|
| 256 | 3.50 µm | 32.11 fC | 3,007 | 2,700 |
| 324 | 3.94 µm | 39.01 fC | 2,242 | 2,831 |
| 400 | 4.38 µm | 46.06 fC | 3,063 | 2,867 |

All three 256-unit nominal runs passed with zero wrong outputs and 65 quiet
records in total. Two-site write energy fell from 2.815 to 1.802 nJ per
record. This excludes external sources, electronic control and conversion
losses. The site spacing remains 11 µm. No loss run passed. Crossed or
bridged loads still produced one wrong response before shutdown per run.
A stuck source stayed observable after shutdown on every later record.

On the same 256-unit traces a passive alternative retained only unsigned
prompt contrast for input validity and used the fixed external gate for
parity. It rejected every blank and double challenge. It made one confident
nominal error and 54 under 30% loss, including 38 disagreements with actual
dispatches. It never controlled either load. The independent trials above
with zero nominal errors were insufficient evidence for removing the veto.

### The 324-unit interruption

At row 722 of seed 191100 the active post-return was 0.64955 of nominal.
The threshold is 0.65. Both edges were correct. The run latched off after
210 sends. No threshold was changed. That interruption explains the lower
nominal total compared with the lossy case.

As a separate calculation, assume 1,024 correctly delivered commands and
independent noise. Sum the Poisson detector probabilities through the
Gaussian read-noise windows for both return ports. Multiply by the
Gaussian interval probabilities for both electrical edges at both ports,
including spill. The chance of at least one post-return or edge failure
is one minus the per-send survival probability raised to 1,024.
This gives 3.11% at 256 units, 0.41% at 324 and 0.18% at 400 for shared
signals. Holding tag strength fixed at 256 gives 0.15%. These conditional
estimates exclude input and routing errors, drift, correlated disturbances,
quiet periods, missing hardware and biological effects. Three successful
256-unit runs do not demonstrate greater reliability. Retain 400 as the
reference and 256 as a lower-write-energy candidate.

## Reproduction and limits

Run in the matching Franklin Everything environment. Both programs use
cached Franklin Bio waveforms and the Nano finite population simulation.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1
python -m scripts.bci_duplex.memory19
python -m scripts.bci_duplex.scale19
python -m pytest -q tests/unit/test_bci_memory19.py
```

The first study uses seeds 190000, 190100 and 190200. Add 1 for waveform
draws, 2 for the storage simulation, 3 for the external gate and 4 for
shuffling. The archived replay uses gate seed 190999. The paired study
uses schedule seed 180000 and simulation seeds 191000, 191100 and 191200.
Add 1 for its passive gate. The reports record input hashes and per-run
counts. Repeated schedules do not constitute independent physical trials.

The 256-unit numbers are simulations. The Candidate 18 calibration file
targets a different electrical load and cannot validate this geometry.
A complete integrated material, gain and noise data, thermal and timing
measurements, single-unit operation, concurrent reservoir and network
functions, physical stimulation, delivery and compatibility remain missing.
