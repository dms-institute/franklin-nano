# Candidate 04 — shared Nano and Bio simulation

## Result and decision

The calibrated hybrid simulation passed 1,013 of 1,024 held-out records.
It keeps the 100-unit, 2.36 µm tile per site at 5 µm spacing and uses the
external receiver for computation. The result is conditional on a dense
reporter proxy, stable site calibration, a known command clock and modeled
actuator coupling. Physical validation is false. There is no demonstrated
on-particle reservoir, delivery mechanism or clinical device.

## Combined test

The final run uses a 512-record training set and new noise and site draws
for 1,024 test records. The 80% timing and 20% computing branches consume
disjoint expected photon budgets from the same voltage-dependent source,
including resting light, bleaching, optical spill and command artifacts.
The computation branch pays the microscope collection loss before the
receiver. It integrates two consecutive 500 µs windows on a fixed clock,
subtracts the first from the second and retains the difference and its
positive excess over the training mean. A fitted linear readout decides
whether exactly one of two sites fired. This electronic nonlinearity is
simulated in software after digitization. The timing reader is offline.

| Condition | Joint successes | Trials |
|---|---:|---:|
| Artifact-only negative control | 256 | 256 |
| Single commanded site | 512 | 512 |
| Two commanded sites | 245 | 256 |

A trial must have the requested active sites, no false calls, no clipping,
and each timestamp within 25 µs of its simulated crossing. For dual trials
the electrical and recovered gaps must each be within 25 µs of the signed
50 µs request and within 25 µs of one another. There were ten timing
failures and one separate XOR error. The dual joint rate was 95.70% with a
one-sided exact 95% lower limit of 92.99% under independent trial sampling
conditional on this calibration. All 256 actual gaps met tolerance.
No detector clipped. The two-site result uses the actual evoked waveforms.
The blank control models command light without electrical drive. Spikes
occur after the light command ends, with recording spanning both periods.

## What changed

- The earlier decoder scored recovery of *actual* firing order. A correct
  measurement could conceal a reversed command response. A separate 384-block
  calibration uses noisy observed latencies, known site identities and no
  crossing labels. It estimates one response slope and stores an offset for
  each of 25 fixed site pairs. Offsets can reverse command order. Bio
  recomputes the response and cross-illumination for both sites. On a new
  384-block comparison, strict timing went from 91 to 369 successes and
  actual reversals from 111 to zero. Stable identity and gain are necessary.
  No unseen-site or long-term drift guarantee follows.
- A command-only monitor calibration costs 512 additional 10 µs samples
  (5.12 ms) with reporter light absent. The estimated shared scale was
  0.89974 in the joint run for a simulated 0.90. In a separate 256-trial
  comparison, correction raised independent pair recovery from 89.06% to
  97.66% at 0.90 and from 91.41% to 98.05% at 1.10.
- [Woodford et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4513930/)
  report VF2.1(OMe).Cl at 522/536 nm, 49% fluorescence change per 100 mV
  and solution yield 0.13. The proxy borrows absorption and lifetime from
  the older VF model and assumes the solution yield at rest, a 20 µs
  response, a linear slope and unchanged collection and bleaching. It needs
  12,000 reporters per unit here, six times the original population, or
  about 7.85 nm² available surface per reporter. Quenching, orientation,
  packing and coupling have not been established. Independent pair recovery
  at 2,000, 6,000 and 12,000 reporters was 37.5%, 86.25% and 98.13%
  respectively in the population screens. These are model assumptions and
  a finite sweep, not a measured loading threshold.

## Optical computing decision

The shared-light experiment tests a receiver-side two-pool bank after
image formation, with 512 centers per pool, hypothetical cooperative
kinetics, perfect absorption and perfect capture of output photons before
detector quantum efficiency. It includes 1 ms warm-up and 2 ms observation.
It reached 62.5% for independent probes and 67.3% for evoked signals with a
linear decoder. A direct electronic product and the simpler charge readout
both scored 100% in the initial held-out comparison. Removing voltage
contrast dropped the charge readout to 50%. Removing the tap entirely also
improved timing margins in the separate stress screen. No general optical
advantage was found.

A distinct synthetic delayed XOR task uses two 60 µs pulses separated by
20 µs. With only a late 60 µs observation, two optical bands achieved
90.42% adaptive accuracy across 24 seeds versus 49.91% for a late direct
product. Clearing the state between symbols gave 49.82%. Mixing 10% of
each input into the opposite pool gave 83.10%. A digital product sampling
both pulses reached 98.18%. Each integrated detector pays six bins of
background and one read. Only the external controller learns the reversal.
The late observation shows a restricted memory benefit, with no evidence
of a speed, energy or cost advantage over ordinary digital memory.

[Photon-avalanche synapse experiments](https://doi.org/10.1002/adma.202304390)
demonstrate optical history dependence using approximately 1060 nm input
and 800 nm output with millisecond pulse experiments. The 536 nm reporter
emission, required microsecond dynamics and two-band interaction here
remain unmatched. Neither this paper nor the dye study establishes a
working combination. Carbon dots have not been validated for this role.

## Reproduction

Run from the repository root. JSON outputs are in runs/bci_duplex. Each
stage stores its seed and script hash. The validation and joint runs also
hash their prerequisite report.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:. OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.bci_duplex.shared
.venv/bin/python -m scripts.bci_duplex.validation
.venv/bin/python -m scripts.bci_duplex.clock_check
.venv/bin/python -m scripts.bci_duplex.joint
.venv/bin/python -m pytest -q tests/unit/test_bci_{shared,cooperative,duplex,candidate,reservoir,stimulation}.py tests/unit/test_nano_module_boundary.py
```
