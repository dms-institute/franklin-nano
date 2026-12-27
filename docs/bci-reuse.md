# Candidate 06 — one detector stream

## Decision

Use the event flags already produced by the timing reader for the present
two-site XOR task. Keep the optical processor as a separate research arm.
The shared receiver eliminates the additional detector branch and the
dedicated 20% computation tap. The timing reader is still external and
offline. Physical validation is false.

The simulation retains [Candidate 05](bci-photonic.md) geometry, dye proxy,
calibrated sites and electrical dynamics. Changing read-light attenuation
recomputes pump, turnover, bleaching and command-to-read ratio. Command
power, background and leakage are held fixed. All comparisons reuse the
same noisy corrected exposures. The event path XORs two detected-event
flags. The alternative paths integrate a fixed signed window per site, then
use either a digital product or a single pass of the stored difference
through the external lithium-niobate modulator. None sees true spike times.

## Independent checks

The pilot (seed 61010, 640 records per setting) covered 100%, 80%, 65% and
50% read illumination. We retained 65% and 80% for confirmation. A fresh
seed 62010 generated a 512-sample reference calibration, 384 dual clock
calibration records, 512 training records at 80% and 2,048 held-out records
per setting. The two settings share the test schedule. The 65% run uses a
known input attenuation correction with no refitting. Gain identities come
from the same discrete set used in calibration.

| Read setting | Intercepted read energy | Combined pass | Dual pass |
|---|---:|---:|---:|
| 80% | 140.74 nJ | 2,039 / 2,048 | 503 / 512 |
| 65% | 114.35 nJ | 2,033 / 2,048 | 499 / 512 |

All three methods got the XOR right on every record. All 512 dual responses
met the intended gap tolerance at both settings. No sensor clipped or
reported an event at a silent site. At 65% the one-sided 95% lower limit
on the dual joint rate is 95.99%, conditional on the catalog and calibration.
The fifteen failures were timing misses, two single and thirteen dual.
These are binary event-presence decisions on command-aligned records. The
experiment makes no claim about arbitrary delayed inputs or general computation.

## Energy boundary

The earlier full read setting intercepted 175.93 nJ across both simulated
tiles per 100 ms. The 35% saving applies to that quantity alone. Command
energy and the timing acquisition are common to each path. The simulation
does not measure electrical input or total system energy. Relative to
using the existing timing flags, the optional optical path adds a 10 fJ
carrier pulse, a driver and another detector. The carrier cost excludes
laser conversion and standby losses.

At 65%, the observed mean squared drive is 36.30 V². A hypothetical
capacitor driven from zero and discharged without energy recovery dissipates
C times this value per decision. A 100 fF load would cost 3.63 pJ. An
alternative 50 ohm termination held for the 10 µs gate would cost 7.26 µJ.
These are mutually exclusive electrical scenarios, not measured circuit
parameters. Neither a representative driver and detector measurement nor a
matched digital hardware measurement was available. No optical efficiency
advantage is established.

## Passive material screen

These are independent screens using Candidate 05 light, before removal of
the tap. They do not contribute photons to the Candidate 06 benchmark.

- The [80 nm gold switch](https://www.nature.com/articles/srep24293.pdf#page=2)
  fits geometrically. The paper reports nearly constant scattering below
  50,000 W/cm² of 592 nm control light. Even assigning the entire resting
  emission of both tiles to one idealized diffraction spot at that wavelength
  with lossless power conversion gives about 6,858 W/m², roughly 73,000
  times below that boundary. The reporter peak is 536 nm. This screens a
  far-field proposal, without modeling near-field enhancement.
- The [diarylethene study](https://d-nb.info/1151047554/34#page=2) measured
  0.65 fluorescence yield in an apolar solvent and an off-switching yield of
  0.0000069 at 488 nm. Applying those values to the artificial pulse is an
  optimistic proxy. For the earlier equal-prior bit task, one 60 µs pulse
  supplies about 4,301 photons to the memory before collection. If the only
  retained evidence is a change of state, the no-switch probability is at
  least exp(−photons × yield) for a Poisson source. Even perfect detection
  of a change gives at most 51.46% single-bit accuracy under that model.
  Reaching 90% needs effective yield of at least 0.000374, about 54 times
  higher, before read noise or state loss. This necessary condition alone
  cannot qualify a material.

The separate two-pulse simulation gives half the light to an unswitched
reference and half to independent fluorescent centers. It samples switch
times, fluorescent counts, background and read noise. Each record starts
bright. Ideal interception, immediate reinitialization between records,
unlimited cycling rate and no fatigue favor the switch. Four seeds test
1, 10, 100 and 400 centers and four off-yields. The best hypothetical case
reached 69.92% delayed XOR versus 49.63% with a reset between pulses.
The direct reference here means the late-only bound does not apply to this
classifier. Neither screened material qualifies for onboard computation.

## Reproduction

From the repository root with the prior photonic report present, run

```sh
export PYTHONPATH=modules/nano:modules/bio:src:. OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.bci_duplex.reuse
.venv/bin/python -m scripts.bci_duplex.limits
.venv/bin/python -m pytest -q tests/unit/test_bci_{reuse,photonic,shared,cooperative,duplex}.py tests/unit/test_nano_module_boundary.py
```

The pilot used the default arguments of reuse.run(). The module entry
point writes the held-out report. The limits report hashes its two inputs.
