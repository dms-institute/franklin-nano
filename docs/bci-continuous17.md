# Candidate 17 • continuous optical replay and two inert loads

**Hold integrated physical testing.** This package supports an offline
electrical isolation check. No article, amplifier, optical filter, hardware
clock or physical response was measured. The 400-unit result is per site,
with two separate sites. It does not apply to one 200 nm particle. The
[prior single-particle limit](bci-matched.md) still applies under its assumptions.

## What actually ran together

[Continuous replay](../runs/bci_duplex/continuous17.json) uses the frozen
Candidate 16 tile with 20% optical storage and a disjoint 80% direct path.
Each input consists of two writes drawn from cached Franklin Bio profiles.
Franklin Nano propagates finite occupied populations across calibration
and held-out records. For each write, an empty center finishes excited
with probability p0. An occupied center has probability p0 plus the
homogeneous survival factor. Composition across the two writes and intervening
dark gap yields two binomial draws conditional on the actual starting count.
The late gate removes every released excitation before sampling detections.
The next record starts from the remaining population after idle decay.

A 384-record training segment estimates the receiver thresholds and offset.
The next 128 examples check delayed parity before dispatch. The lower
one-sided binomial score must reach 75%. The subsequent 1,024 inputs use
different response profiles. The external nonlinear gate makes the parity
prediction. Ambiguous readings, invalid direct inputs and disagreement with
the electronic parity check inhibit output. The direct check retains the
earlier input. This does not show autonomous computation or an advantage over
electronics. The 96-node controller, cooperative material, 32-site timing,
and simulated biological response from earlier studies remain separate.

A two-slot token reaches an additional identity check at each inert load.
An independent return channel checks before and after dispatch. Electrical
monitoring then checks both integrated edge signs and amplitudes. Each edge
must exceed five times the assumed noise and lie within 25% of its expected
magnitude. The monitor latches after a mismatch. The offending record stays
in the scores. No part of this code connects to an instrument.

## Timing and energy

The 3 ms idle interval in the optical-only study cannot hold a 4 ms
dummy response. The [electrical replay](../runs/bci_duplex/checkout17.json)
uses 5 ms idle after the late read. The period is 7.64 ms, including 840 µs
of unallocated time. This is a modeled allocation. Software, drivers and
synchronization have no measured latency. A full run including calibration
covers 11.73504 s of model time. Each two-write record costs 2.815 nJ at
the two sites, twice Candidate 16's half-power write. Calibration alone
costs 1.441 µJ in writes. Nominal total intercepted writes and dummy commands
cost about 4.36 µJ per run. External gates, tags, return light, controller,
source efficiency and thermal losses are outside this partial total.
Each array load assumes linear addition to 46.06 fC per edge and 0.10 fC
independent noise. No evidence verifies the assumed contacts or isolation.

## Outcomes

Each condition uses three repeats of 1,024 events. Changing one condition
reuses the same input seed within each repeat. The table counts complete
electrical responses, with withheld trials retained in the denominator.

| Condition | Correct per repeat |
|---|---|
| Original background | 943, 924, 935 |
| Background divided by 16 with unchanged signal | 1,019, 1,023, 1,020 |
| Reduced background and 7% post-calibration signal loss | 1,015, 1,015, 1,008 |
| Reduced background and 30% post-calibration signal loss | 0, 0, 0 |
| Reduced background and opposite 1% gain shifts after calibration | 1,003, 1,016, 1,012 |
| One particle per site at reduced background | 0, 0, 0 |

Reduced background with no further disturbance gave 3,062 correct and
ten quiet responses. Direct parity was available as a veto. The one-sided
binomial limits in the reports are descriptive because carry and latching
can correlate errors. Blank and double first inputs produced no outputs.
With 30% loss after calibration, all requests were withheld. A constant
reduction before calibration is a different test.

A reversal after the pilot and before the final local check caused zero
wrong responses with that check and one per run without it. A reversal
beyond the final check or an electrical bridge still caused one wrong
response per run before latching. A missing edge or the estimated 20.81%
neighbor coupling made the first electrical response ambiguous. These
cases prevent any physical release claim. The local check assumes its own
independent identity and a correctly attached load.

## Inert isolation check

Use the [plan](../runs/bci_duplex/isolation17/fixture.json) and
[reference order](../runs/bci_duplex/isolation17/references.csv) with
a separately calibrated two-channel dummy fixture. This tests the proposed
measurement chain before considering an article. No stimulation or living
sample is part of this checkout. There are 64 blocks with one blank (−1)
and one reference for each load (0 and 1) in randomized order. Preserve the
original instrument records and independent calibration evidence.

The NPZ export uses numeric arrays and two Unicode scalars. N is 192.

* fixture_id identifies the fixture. manifest_sha256 is the hex SHA-256
  digest of the kit's manifest.json file.
* row_id and reference_port are length N and match the schedule exactly.
* dt_s is a scalar at 10 µs. sync_error_s, clipped and dropped are length N.
  Timing errors over one bin, clipping and missing records invalidate the run.
* reference_c has shape (N, 2) in coulombs, with blank rows zero and
  independently calibrated rising and falling references within 10% of
  the signed targets. Keep the reference separate from the load response.
* current_a has shape (N, 2, 2, 5) in amperes. Axes are record, load,
  rising or falling edge, and sample. Retain both channels on every row.

The analyzer checks individual events, nonzero blank variation, gain error
including five standard errors within 10%, and an unwanted-channel mean
plus five standard errors no greater than five assumed noise units. A
positive screen remains external and unverified. It cannot exclude a new
fault after the check. The [rehearsal](../runs/bci_duplex/isolation17.json)
accepted three nominal datasets and rejected all 21 negative controls.
It does not supply a measured calibration for the integrated simulation.

From the matching Franklin Everything checkout, using its Python environment:

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1
python -m scripts.bci_duplex.isolation17 analyse --raw fixture.npz
```

To regenerate the simulations and run the focused tests:

```sh
python -m scripts.bci_duplex.continuous17
python -m scripts.bci_duplex.checkout17
python -m scripts.bci_duplex.isolation17 rehearse
python -m pytest -q tests/unit/test_bci_continuous.py
```

Use the plan action with --kit and a new directory if regenerating the kit.
Simulation seeds for the continuous runs start at 170000 and 171000 with
steps of 100. The external gate adds one. Route seed offsets are recorded
in the replay scripts, with a paired late-swap ablation. Isolation uses
schedule seed 172000 and three independent streams starting at 172100.
