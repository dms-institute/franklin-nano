# Candidate 05 — optical feedback at the receiver

This is a synthetic Franklin Nano and Bio experiment. Physical validation is
false. The nanostructures report voltage and model actuation. The nonlinear
element is a separate, powered optical receiver. It cannot establish
computation inside a particle, an autonomous device, or operation in tissue.

## Lower local reporter loading

The new tile has 20 × 20 units on 220 nm centers, a 4.38 µm span and 5 µm
site spacing. Loading is 2,000 reporters per unit, down from 12,000. Four
times as many units bring the site total to 800,000 from 1.2 million. The
larger area also intercepts four times the nominal read power, about 0.88 µW
per tile. The modeled actuator area fraction is adjusted to preserve the
old mean target drive. Spill and both membrane responses are recomputed.

The objective model uses NA 1.2 in water and 536 nm fluorescence. Such
[water objectives exist](https://www.microscope.healthcare.nikon.com/en_AOM/products/optics/selector/comparison/-1855).
The sensor bins span 4.8 µm each. Background and leakage scale with bin
area and collection solid angle. Resting direct signals are 688.35 and
4.46 electrons per 10 µs from the intended and adjacent sites. Collection
assumes a clear optical path. The [Candidate 04](bci-shared.md) dye proxy
still borrows absorption and lifetime and assumes solution yield at rest.
The [dye measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC4513930/)
do not demonstrate these properties in the proposed geometry. The 58.2 nm²
per reporter is a surface budget, not evidence of efficient packing.

## Where the computation happens

The existing split assigns 80% to timing and 20% to computation. At the
receiver, each channel supplies a linear difference of consecutive 500 µs
windows at a known clock. A blank offset and shared scale are fixed on
training data. The receiver serializes the two continuous measurements.
It modulates a separate 1550 nm carrier twice. The first measured output
feeds back with negative sign into the second drive. Only the second output
enters a trained linear classifier. There is no intermediate electronic
decision or electronic product in this path. Electronics retain the first
sample, and a final decision still converts the score to a class.

The Nano model uses sine-squared transmission, a nonzero extinction floor,
and shot and read noise in both passes. [Published lithium-niobate data,
Fig. 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC10018726/) supply the
8.6 V non-push-pull half-wave voltage, 19 dB extinction and 15 dB loss.
The reported modulation arm is 3 mm. This is a static approximation.
The assumed 1 nW carrier, 10 µs gates, 70% efficiency, 5-electron read
noise, 20-electron background and linear drive are independent hypotheses.
The nominal peak drive is 10.72 V. Two gates cost 20 fJ of optical input
energy per decision. This excludes laser overhead, detector, storage,
amplifier, feedback, drive and all illumination energy. No total energy or
speed advantage is established.

For a passive alternative the combined resting tap delivers about 14.3 pW.
Even concentrating that light into an idealized diffraction spot gives
about 225 W/m², 13% of the lowest reported MoS₂ saturation density in
[this 532 nm study](https://www.mdpi.com/2304-6732/10/5/543). Source extent,
different spectra, timing and the paper's quasi-continuous laser limit
this comparison. It provides no evidence for a useful passive gate here
and does not rule out unrelated mechanisms.

## Verification

A pilot used seed 52001. The held-out run starts at 53001. Clock calibration
uses 384 dual blocks and monitor calibration uses 512 samples. The reference
scale is 0.90. The linear decoder uses 512 training blocks. The 1,536 test
blocks have new detector noise and random draws from the same five fixed
site gains. Scoring uses [Candidate 04 intent checks](bci-shared.md) and
also requires correct XOR. All 384 actual dual gaps were within tolerance.
Their 5th, 50th and 95th percentiles were 46.2, 52.2 and 57.6 µs.

| Condition | Combined passes | Records |
|---|---:|---:|
| Blank with command artifact | 384 | 384 |
| Single site | 767 | 768 |
| Dual site | 375 | 384 |
| Total | 1,526 | 1,536 |

Both optical feedback and the direct digital product got every XOR decision
right. Timing accounts for the ten misses. Clearing feedback leaves only the
second channel and drops XOR to chance. Removing voltage-dependent light
gives 128/256 correct. The separate synthetic delayed XOR task uses 24 seeds,
two 60 µs input gates and a 20 µs gap. The loop and a digital product both
reached 100% with a fixed rule. Reset and late-only controls scored 50%.
No reward reversals are included in this test. These results concern one
binary task with a known clock. They cannot establish general intelligence
or a general-purpose reservoir advantage.

## Controls and decision

A single pass on the stored input difference matched the loop on every
joint metric. A stored sum passed 1,491/1,536. If both channels can be
buffered, the difference is the simpler optical choice for this task.
Feedback supplies temporal memory when only the last optical observation
is retained. The linear two-input classifier alone scored 824/1,536 XOR.

With training frozen, individual ±10% input gain, ±5% half-wave bias and
10% feedback attenuation tests preserved the nominal joint score. Detector
read noise of 100, 250 and 500 electrons RMS gave 1,526, 1,508 and 1,234
joint passes respectively. These stress tests reuse the same input records.
They do not establish reliability across independent physical devices.
The receiver and its power source are external. Autonomous on-particle
computing, a measured advantage over digital computation, actual emitter
performance, transport, anchoring and chronic operation remain unverified.

## Reproduction

From the repository root, run the following commands. The report includes
the seed, component assumptions, source script hash and scores.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:. OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.bci_duplex.photonic
.venv/bin/python -m pytest -q tests/unit/test_bci_{photonic,shared,cooperative,duplex,candidate,reservoir,stimulation}.py tests/unit/test_nano_module_boundary.py
```
