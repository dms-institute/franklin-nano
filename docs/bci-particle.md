# Single-particle optical and electrical checkout

This Franklin Nano experiment asks whether one immobilized test article on an
inert electrical fixture both reports a known voltage optically and produces
charge when illuminated. It tests those functions concurrently. A positive
result warrants independent inspection of the raw evidence. Memory, routing,
neural activation, delivery, and biological compatibility remain separate
questions.

## Integrated 200 nm design

Use `--duplex-unit` for Candidate 02 in all three commands below. The
[unit plan](../runs/bci_duplex/unit-particle-plan/report.json) records
the geometry and the effective optical model. The base microscope file
contains a legacy group reporter count. The unit design overrides that
count with 2,000 and reserves 25% of projected area for actuation.
It diverts 20% of light to the memory path. Only the direct receiver is
scored here. The assumed voltage is already settled before each gate.
Both endpoints of the illustrative calibration span 180 mV.

The proposed article is one immobilized object with individually accessible
actuator terminals and an independently referenced voltage-sensitive region.
A lab needs a drawing of the actual stack, contacts and return path plus
microscopy of an isolated article. Verify that the coating fits the available
area. Each reporter has at most 11.78 nm² on one flat face, or 47.12 nm² on
the sphere model. These are geometric ceilings before gaps, edge clearance
or contacts. Optical absorption cross section alone cannot establish fit.
The sphere and flat-face calculations bound different proposed layouts.
Actual component dimensions and interface chemistry remain missing.

### Electrical instrument checkout before consuming a particle

The [unit rehearsal](../runs/bci_duplex/unit-particle-rehearse/report.json)
predicts 0.496 fC per edge in the first 50 µs, conditional on retaining the
example RC and responsivity after patterning. The two optical contrasts are
39.61 and 45.09 electrons after averaging 300 paired blocks. The model
includes collection through the microscope and simulated detector noise.
A pass on those averages cannot establish single-event discrimination.

Use [dummy.csv](../runs/bci_duplex/unit-particle-plan/dummy.csv) to check
the acquisition chain with a calibrated charge reference on an inert,
impedance-matched fixture. Rows alternate on and off polarity within each
block. Replace each nominal injected charge with the independently measured
value in coulombs. Enter the integrated blank and response in coulombs in
`before_c` and `response_c`, and the clipping and loss flags. Keep the
calibration certificate and original records. Apply the same acquisition
settings as the particle run. The analyzer screens injections within 10%
of each target, asks whether mean gain plus or minus five standard errors
fits within 0.9 to 1.1, and estimates the noise of four independent gates
from twice the blank standard deviation. It requires a nonzero spread and
a charge contrast exceeding five standard errors. Under unity gain the
paired contrast standard deviation must be below 1.72 fC for 300 blocks.
These are proposed feasibility criteria. Drift and correlated interference
require raw record review.

```sh
python -m physical_agent nano-microscope particle-plan --duplex-unit --bench calibrated.json --out unit-plan
python -m physical_agent nano-microscope particle-rehearse --duplex-unit --bench unit-plan/bench.json --dummy completed-dummy.csv --out instrument-check
python -m physical_agent nano-microscope particle-analyse --duplex-unit --bench unit-plan/bench.json --dummy completed-dummy.csv --capture capture.csv --raw traces.npz --out unit-analysis
```

The dummy check reports independently from the simulated optical rehearsal.
A missing or unresolved check leaves electrical detectability open. The
integrated plan's [capture sheet](../runs/bci_duplex/unit-particle-plan/schedule.csv)
uses the same format as the original rehearsal below.

## Prepare the bench

Start from the generated [schedule](../runs/bci_duplex/particle-plan/schedule.csv)
and [configuration](../runs/bci_duplex/particle-plan/bench.json). The example is
for rehearsal. Set the two endpoints of the voltage calibration to independently
characterized reference levels within the fixture's range. Record the expected
polarity of charge and fluorescence using independent calibration data.
Specify reporter count per single particle. The bundled microscope example
uses a group total, so its photon budget is optimistic for a single particle.

Use a single identified particle and a matched empty site on the same
nonliving fixture. Archive microscopy evidence for the particle count,
position and registration before and after acquisition. A fluorescent spot
alone cannot establish a single particle. Retain the specimen log, independent
voltage reference, dark and gain calibration, current noise floor, timebase,
command pickup and raw instrument files. Document drift and any site changes.
The model uses direct actuator charge at the fixture terminals. It makes no
claim about the fraction transferred into a membrane.

The default camera integrates for 500 µs. This test needs a synchronized
fast optical detector and current acquisition at 10 µs per bin. Use the
microscope for registration and optical collection. A 500 µs frame cannot
be subdivided to create those measurements.

## Run from the Franklin checkout

Use the existing Franklin environment with Bio and Nano available.

```sh
python -m physical_agent nano-microscope particle-rehearse --out rehearsal
python -m physical_agent nano-microscope particle-plan --bench calibrated.json --out plan
python -m physical_agent nano-microscope particle-analyse --bench plan/bench.json --capture capture.csv --raw traces.npz --out analysis
```

Use fresh output directories. The plan gives one randomized block per
trial. Each block covers both sites, both voltage levels and all four
illumination combinations. Preserve the schedule text and order. Complete
the empty columns in a copy. Give the same article ID in every occupied
row and use `blank` for every empty row. Keep the electrical reference
steady within a trial. Use the existing 2 ms on and 6 ms off markers,
including equivalent markers when the command is absent. Integrate the
first 50 µs following each marker. Collect optical counts at the first
marker. Record the measured gate duration and signed synchronization
error in seconds. Mark clipped and dropped records with 1 and clean
records with 0. Retain failed runs.

Export a NumPy NPZ file with integer `row_id` from zero in schedule order,
scalar `sample_period_s` of 0.00001, and four numeric arrays of shape
(rows, 5). Each element represents one synchronized 10 µs bin.

| Array | Corresponding CSV field |
| --- | --- |
| `voltage_v` | Average of the five independent voltage samples in `reference_v` |
| `detected_e` | Sum of calibrated electron counts in `optical_e` |
| `on_current_a`, `off_current_a` | Sum of bin-average currents multiplied by 10 µs in `on_charge_c`, `off_charge_c` |

The analyzer verifies these totals and hashes both inputs. It rejects
schedule changes, mixed IDs, missed or clipped samples, timing errors over
one bin and reference errors over 1% of the voltage span. These tolerances
are proposed screening criteria. Records and hashes require independent
provenance review.

## Interpret the result

Each block subtracts the empty fixture. The optical contrast is the
high-minus-low voltage change in read-on minus read-off counts, evaluated
with and without command light. The electrical contrast is command-on
minus command-absent charge, evaluated at each voltage and read state
for each edge. The expected sign reverses on release. All ten contrasts
must exceed five standard errors in the specified direction with nonzero
observed spread. The test assumes independent blocks. Inspect serial
correlation and drift before interpreting the standard errors. Treat any
unresolved contrast as a reason to investigate before proceeding.

The rehearsal uses ideal charge integration and shot noise on fluorescence.
It resets reporter populations for each trial. An ideal deterministic charge
has zero observed spread and remains unresolved. This exercise cannot
establish a 50 µs response time, sensitivity to small voltage changes, or
a usable signal on a real particle. The report retains physical validation
as false for every source.

## Legacy full-aperture rehearsal and instrument requirements

The [rehearsal report](../runs/bci_duplex/particle-rehearse/report.json) uses
300 blocks and the bundled, unmeasured 200 nm example. The two optical
contrasts were 89.05 and 89.21 detected electrons across the entire 180 mV
calibration span. The ideal circuit predicts about 1.99 fC in the first
50 µs at each command edge, with opposite signs. All eight electrical
contrasts remain inconclusive because the model has no instrument noise.

For this particular prediction, a five-standard-error detection would
require a standard error below 0.397 fC on each paired charge contrast.
With 300 independent blocks, that corresponds to a block-to-block standard
deviation below 6.88 fC on the difference of differences. A lab can assess
that requirement with a calibrated electrical dummy before committing a
particle. Recalculate from measured device properties when available.
This criterion tests detectability of terminal charge. Biological usefulness
requires independent evidence of membrane coupling.
