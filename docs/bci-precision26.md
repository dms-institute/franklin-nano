# Candidate 26 • Can the inert fixture resolve read-induced current?

**Hold integrated physical testing.** The new offline calibration can resolve
a simulated read response after averaging independent repetitions. The nominal
64-repeat capture passed the average checks while every individual repeat
failed. A physical fixture still needs independent measurements of its pickup,
noise, timing and drift. The [simulation report](../runs/bci_duplex/precision26.json)
and [raw rehearsal](../runs/bci_duplex/precision26_synthetic.npz) are synthetic.

## Why the previous six cases failed

The six [original rehearsal conditions](../runs/bci_duplex/read_calibration24.json)
use noise per channel per 10 µs bin. The command replay specifies noise per
integrated 50 µs gate. For independent bins and channels the standard deviation
of the article-minus-blank, light-minus-dark gate is √20 times the single-bin
value. At 0.1 fC per bin this gives 0.447 fC against a 0.453 fC margin. The
old comparison screened the maximum across thousands of overlapping windows.
All six failed the residual check, including zero-gain controls.

The revised analyzer fits signed gain with an intercept but keeps the offset
in the measured charge and residual checks. It now charges the predicted
pickup and the unexplained charge against one common margin in each block.
An offset or a sign reversal cannot be cleared by a small mean alone.
The analysis still depends on the assumed time constant and intercepted
optical power. It does not certify material properties.

## What was tested

The new comparison starts at 0.1 fC per **single-channel gate**. Independent
noise per 10 µs bin is then 0.1/√5 fC. A four-channel difference has 0.2 fC
gate noise. For R repeats and shared variance fraction f, the standard
deviation of an average scales by √(f + (1−f)/R). That expression models
Gaussian noise with the same persistent component in every repetition.

Across 480 simulated averages, each condition used 16 seeds. The same noise
draws were reused across conditions to isolate the effects of gain and noise.
At half the conditional pickup limit, none of the single captures passed.
With 16 independent repeats, 16 of 16 simulated averages passed. With 10%
persistent variance, zero of 16 passed at 16 repeats and seven of 16 passed
at 256. Overload, alternating gain between blocks and persistent offset
controls all failed at every tested count.

A separate seed generated four full 64-repeat recordings. The nominal
average estimated 0.00050036 A/W for an injected 0.00050012 A/W. Both
interleaved and chronological halves passed. All 64 individual recordings
failed the conservative screen. The persistent-noise and mid-run sign reversal
recordings failed the split checks.

The fourth recording repeats the sequence +2, −2, −2, +2 times the gain
limit. All five averages passed despite **64 overloaded repeats**. Franklin
now checks each repeat’s mean gain and mean gate-equivalent offset before
accepting an average. For each estimate it adds a two-sided Student t
uncertainty bound to the absolute mean. The two bounds, divided by their
respective gain and charge limits, must sum to less than one. A Bonferroni
correction divides 5% across two estimates per repeat. This assumes
independent blocks and approximately normal block means. It does not
bound individual transient peaks. All 64 overloads were flagged. The
largest nominal fraction was 0.657. The separate single-capture peak
screen remains stricter and failed every nominal repeat.

Constant illumination now fails even when the initial switch-on produces
a measurable transient. Repeated recordings also require one bright and
one dim bin per pair in matching order across repeats. The threshold is
the midpoint of the two modeled powers. This checks code order only.
Absolute power and timing still require independent calibration.

These tests apply to offline calibration.
No repetition was added to live voltage estimates or stimulation.

## Capture format and replay

Use the [four-channel convention](bci-overlap24.md). The repeated NPZ has an
even number R of captures and B matched blocks of K samples. The sample
period is scalar. Block and repeat IDs are consecutive from zero. Store
`repeat_id` as R entries, `block_id` as B entries, `read_power_w` as
R × B × K and `charge_c`, `invalid` and `timing_error_s` as R × B × 4 × K.
Use the same waveform and time origin in corresponding blocks. Each repeat
is checked separately before averaging. Timing, power calibration and
independence of repetitions still need independent verification.

From the Franklin Everything project environment, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.read_calibration24
python -m scripts.bci_duplex.precision26
python -m scripts.bci_duplex.precision26 --capture runs/bci_duplex/precision26_synthetic.npz
python -m pytest -q tests/unit/test_bci_precision26.py
```

## Remaining scope

The [hardware preflight](../runs/bci_duplex/preflight23.json) still lists 24
unmeasured inputs and seven mismatched settings. No physical stack, matched
raw article measurement or detector demonstration has been verified.
[Camera timing](bci-recovery23.md), [source identity](bci-marked22.md) and
[unmeasured routing heat](bci-heat25.md) remain open. The two-site model
still relies on external memory and scheduled commands. Autonomous reservoir
operation, whole-volume resolution and compatibility with living systems
are unverified.
