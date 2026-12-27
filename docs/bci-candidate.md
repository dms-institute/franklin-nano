# Two-site optical candidate 01

This is a simulation specification for a synthetic bench. Each site has four
identical modeled units. Each unit combines a carbon-dot reporter, a passive
optical state and an optocapacitive actuator. A reader collects one intensity
per site and supplies light commands. The assumed external controller learns
from feedback. No onboard digital processor or navigation is modeled.

| Component | Representation | Missing evidence |
| --- | --- | --- |
| Voltage reporter | Nano carbon-dot curve, 50 µs lag, unit contrast multiplier | Single-unit calibration, polarity, bandwidth and drift |
| Optical state | Four saturable populations with fixed unequal illumination and nearest-neighbor exchange | Material that realizes the assumed 50 µs lifetime and exchange |
| Actuator | Existing Studio microscope fixture and Bio membrane solver | Measured actuator coupling and voltage response |
| Receiver | Two sites 5 µm apart, Gaussian mixing with 2.5 µm standard deviation, 1,000 resting electrons per site per 10 µs | Absolute collection, pitch, scattering, saturation and reference drift |
| Control | Two-action reward learner outside the bank | Generalization beyond the cue task, retained skills and live control latency |

The Studio reference has three actuators. The candidate sums four identical
actuator currents at the same per-unit illumination. Photon counts are normalized per group. No physical
size, power budget or measured link between optical states and photocurrent
has been established. The amount of light available per site is held
fixed for the comparison, so the model cannot show that this budget is attainable.

## Reproduce

From the Franklin root with NumPy, SciPy, Pillow and the Franklin dependencies installed, run

```sh
export PYTHONPATH=modules/bio:modules/nano:src:.
python -m scripts.bci_candidate > runs/bci_candidate.json
python -m scripts.bci_joint > runs/bci_joint.json
python -m pytest -q tests/unit/test_bci_candidate.py tests/unit/test_bci_stimulation.py tests/unit/test_bci_reservoir.py
```

Each optical timing condition has 200 blank, 200 single and 200 paired 100 ms
blocks. A matched filter searches the entire block for at most one event per
site. It uses a separate calibration waveform, an assumed exact background
and a six-standard-deviation threshold. Test voltages vary across four drives.
The pair check requires correct order, both timestamps and the gap within
25 µs. The project targets 90% sensitivity and at most 1% false calls per silent
site per block. A zero count in 200 blanks still permits a one-sided 95% upper
bound of about 1.49% per site. These are screening runs.

The joint test places the Bio actuator trace beside a synthetic
neighbor reference at 3.32 ms. An ideal sustained-current control checks
the detector if a target spike exists. This test fixes event order. The
reference is not evidence of off-target actuation. The reconstruction assumes
rest outside each finite waveform and exact removal of mean command leakage.

The delayed cue task switches the rewarded action after 400 trials and restores
it after another 400. The learner sees one post-cue intensity. Direct bypass
has no optical storage on this task. Compare coupled against independent nodes
to isolate the value of exchange. Ten seeds vary cues and photon noise.
