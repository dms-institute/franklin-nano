# Candidate 16 • integrated optical bench readiness

**Decision: hold the integrated device.** The offline acquisition kit is
ready for an inert instrument rehearsal. No physical article or calibration
data was supplied. The material assumptions, co-location of the components,
routing integrity, heating, delivery, biological response and long-term
compatibility are unverified. The archive contains no hardware controls.

## What changed

[Candidate 15](bci-integrated.md) passed 18 software checks in different
modes. Its single-article calculation used the older 25% actuator allocation
and a different reporter. Its afterglow branch used 80% of the light.
Candidate 16 reconstructs the 400-unit budget, checks every numeric field,
and holds the per-unit design fixed when changing site size. This retains
the proxy reporter, 522 nm read band, 536 nm emission, 7.406% actuator
area, 2,000 reporters per unit and 20% memory share. Each 200 nm unit also
assumes 2,000 independent storage centers. No measurements show that all
those components fit. The 4.38 µm array and an isolated particle are
separate test articles.

The [matched replay](../runs/bci_duplex/matched.json) sends the same optical
records through storage, a nonlinear external interferometer, a direct
digital veto and two tagged **dummy** outputs. The Bio waveforms come from
the cached reference catalog. The digital veto retains earlier bits.
The independent cooperative reservoir, 96-node external feedback controller,
32-site timing and Bio response simulations from Candidate 15 have not been
shown operating concurrently. No combined power or latency claim follows.

* One particle per site failed calibration twice. In the remaining original
  run it gave 56 correct, 58 wrong and 910 quiet outcomes. The new calibration
  uses 384 examples for fitting and 128 for a separate check. It requires a
  one-sided 95% lower accuracy bound of 75% before dispatch. All three new
  single-particle runs withheld all requests.
* With 400 units per site the fixed 20% tap yielded 2,264 correct of 3,072
  attempts. The 80% comparison yielded 3,038. No wrong outputs occurred
  under stable routing. Withholding counts against coverage.
* Reducing modeled background 16-fold and increasing the separate dark
  reference from 4,096 to 131,072 bins yielded 988, 999 and 983 correct of
  1,024. The last lower confidence limit was 94.84%, below the 95% criterion.
  The reference alone occupies 1.31072 s at 10 µs per bin. Neither the
  background suppression nor unchanged collection is demonstrated.
* A late reversal can cause a wrong output before shutdown. Reversing the
  labels with both paths defeats verification. A stable-route pass never
  overrides these fault results.

## Why the single-particle memory fails

The [delayed photon bound](../runs/bci_duplex/photon_limit.json) grants
the decoder both input waveforms, the second address and the true source
of every detected photon, eliminating spill ambiguity and read noise.
Given the second address, parity reduces to deciding the first address.
Under the independent-center model, each center has a probability p or q
of a late detection under the two hypotheses. Conditional emission times
have the same distribution after the write. The affinity of the Bernoulli
distributions is sqrt(pq) + sqrt((1−p)(1−q)). Multiply across both sites
and all centers to obtain B. By Cauchy–Schwarz on the difference of the
square roots times their sum, total variation is at most sqrt(1−B²).
Optimal equal-prior accuracy is therefore at most (1 + sqrt(1−B²))/2.

The calculation averages over 7,056 equally likely held-out waveform
pairs. At one unit per site the model gives 5.97 detections and a 58.12%
accuracy ceiling. Even collecting every radiated photon in that gate
gives a 72.15% ceiling. Resetting between inputs gives 50%. These are
model-specific upper bounds for one delayed read. They do not apply to
the prompt path, other materials, repeated stationary measurements or
the separate cooperative PPRC. Increasing site size also increases
intercepted light. A favorable bound is not evidence of performance.

## Instrument checkout

[Base file format](bci-fixture16.md) and [immutable plan](../runs/bci_duplex/fixture16/fixture.json).
The protocol scores blanks and stationary signals on the same article.
The model predicts 0.147 fC per edge and a 0.036 fC per-gate noise ceiling
for the dummy gain precision at ideal unity gain. With the original 50 µs
optical gate the single-unit model resolved only eight electrical contrasts.
The [longer rehearsal](../runs/bci_duplex/fixture16_rehearsal.json) integrates
320 optical bins over 3.2 ms within one stationary record. It retains both
50 µs edge measurements. All ten contrasts and both references passed three
simulations at 0.02 fC assumed noise. A 0.10 fC reference failed. Removing
the voltage dependence failed both optical contrasts. The optical window
cannot establish fast single-event performance.

### Same-article delayed-light extension

Use the same NPZ file and schedule for the [joint check](../runs/bci_duplex/joint16.json).
The last optical bin ends at the common end marker, including on blank rows.
Add delayed_e with shape (4800, 100) in electrons per 10 µs bin and delay_s
with shape (4800,) giving the interval from that marker to the first late
bin, nominally 20 µs. The simulator assumes an empty bank before each row.
The exported loss and saturation flags must cover all channels. Retain
original timing records to assess departures from the nominal clock.
The analyzer subtracts blank from present, then dark from read, averages
both reference levels within each block and checks each command condition
separately. The resulting contrast tests for delayed light associated with
a read. It cannot identify its physical origin or establish computation.

At the original background zero of three joint rehearsals passed. At
1/16 background zero passed and at 1/64 two passed. The [four-recording
test](../runs/bci_duplex/repeat16.json) fixes the sample size before
analysis. Each group uses the same stationary article, four complete
recordings and four independent reference tables. Reuse of an archive,
delayed trace or reference file, different identity or different plan
invalidates the group. All four front-end checks must pass. Each delayed
contrast must be positive in every recording and exceed five pooled
standard errors across 1,200 blocks. Pooling includes between-recording
variation and assumes independent blocks. Correlated drift is untested.

Across three new groups the original background failed every time.
At 1/16 background all three groups passed, with the weaker contrast
between 6.78 and 7.39 standard errors. Disabling storage failed every group.
These simulations assume unchanged signal transmission at reduced
background, 0.02 fC electronics and read-only bleaching over 15.36 s of
cumulative article illumination. The tests of reduced background reuse
the same front-end inputs within each group. There is no evidence for
a real detector meeting both the suppression and throughput assumptions.

### Commands from the Franklin checkout

Use the supplied fixture16 directory as the kit. Preserve its original
files. External data stays external and unverified even on a positive
screen. No real recordings were included in the rehearsal.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1
python -m scripts.bci_duplex.joint16 analyse --raw run1.npz --dummy ref1.csv
python -m scripts.bci_duplex.repeat16 analyse \
  --pair run1.npz ref1.csv --pair run2.npz ref2.csv \
  --pair run3.npz ref3.csv --pair run4.npz ref4.csv
```

Reproduce the simulations and regenerate a new kit in an empty location.

```sh
python -m scripts.bci_duplex.matched
python -m scripts.bci_duplex.photon_limit
python -m scripts.bci_duplex.fixture16 plan --kit runs/bci_duplex/fresh16
python -m scripts.bci_duplex.fixture16 rehearse
python -m scripts.bci_duplex.joint16 rehearse
python -m scripts.bci_duplex.repeat16 rehearse
python -m pytest -q tests/unit/test_bci_matched.py tests/unit/test_nano_thermal.py
```

The default rehearsals use the original kit. The plan reconstructs from
the archived Candidate 15 report, the reference profiles and fixture file.
Changing these inputs requires a new plan and new provenance.

## Environmental limits

The thermal screen uses a homogeneous water sphere and treats intercepted
light as absorbed. It estimates 0.054 K at the array surface during
simultaneous steady read and command, with a characteristic diffusion
time of 5.57 µs. Assigning the full command energy instantaneously without
cooling gives 0.158 K, above the illustrative 0.1 K pulse screen. Using
the duration-aware 4 ms surrogate gives a much smaller incremental surface
rise. Neither calculation covers local hot spots, neighboring arrays,
interfaces or thermal safety. The 417 s time to 75% survival follows
from a placeholder bleach yield. The simulated 100 s read-only survival
is 93.34%. No biological or in-body operating limit is inferred.
