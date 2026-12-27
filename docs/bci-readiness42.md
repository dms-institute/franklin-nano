# Integrated receiver timing audit 42

**Hold integrated physical testing.** The workspace contains a digital fixture and assumed material responses. No assembly record, compatible bill of materials, or calibrated measurements identify the same complete copies across two groups. Membrane integration, functional actuation, thermal response and optional reservoir memory remain unverified.

## Reproduction

From Franklin with Nano and Bio installed, run
`python -m scripts.bci_duplex.readiness42` and
`python -m pytest -q tests/unit/test_bci_readiness42.py`.
The report in `runs/bci_duplex/readiness42.json` binds the frozen inputs and records the hash of the sibling research program. Preserve the original checkout files when reproducing the archived host results.

## Timing definition

Use the research program's 25 µs absolute error limit for each event on its own port. Require correct order, gap error at most 25 µs against the actual reference interval, and no extra calls for a clean pair. A late call counts as unmatched. The 90% provisional criterion applies to events. There is no agreed minimum pair success rate.

Report delivery time independently. The retrospective estimate uses the triggering exposure end minus 20 µs, from the existing timing36 calibration center of 25 µs including 5 µs modeled latency. It requires a synchronized acquisition clock. This audit adds a scoring path and leaves the receiver output and original causal deadline unchanged.

| Archived simulation | Calls within tolerance | Frame estimates within tolerance | Clean close pairs by estimate |
|---|---:|---:|---:|
| C39 modeled delay | 125/240 | 236/240 | 36/40 |
| C41 queued host execution | 168/240 | 236/240 | 36/40 |

C39 close events were about 48.8 µs apart after the commands. The host result uses measured execution durations and simulated arrivals. Transport delay remains unknown.

## Exact 50 µs synthetic optical challenge

At 5 µm modeled spacing, copy the first waveform five frames later on the opposite port. Reuse optical pickup from the second C34 command during both events. Hold voltage fixed across the three conditions to isolate optical interference. This excludes voltage changes caused by the additional command. Each condition uses ten source records, four phases and ten noise draws per combination with corresponding seeds across conditions. Shared source records limit generalization.

| Pickup | Calls within tolerance | Frame estimates within tolerance | Clean pairs by estimate |
|---|---:|---:|---:|
| Off | 455/800 | 782/800 | 363/400 |
| Earlier port | 500/800 | 766/800 | 340/400 |
| Later port | 510/800 | 775/800 | 351/400 |

During pickup, estimates matched 762/800 commanded events and 779/800 other events. The pair result fell from 90.75% to 86.375%. Further qualification needs independent waveforms and simultaneous reference measurements.

Each flat control condition (off, port zero, port one) uses 400 independently seeded noise records with 10,000 scored frames after preamble and filter warmup. Across 240 group-seconds there were zero false calls. For each port and condition the one-sided 95% binomial upper bound is 0.746% per 100 ms block under the assumed independent noise model. This is a pointwise bound. It excludes unmodeled drift, hardware faults and other backgrounds.
