# Correcting interference during a repeated pulse

The [calibration evaluation](../runs/bci_duplex/repeat61.json) uses new
synthetic camera noise and four simulated command gains held out from
fitting. Both decoders see identical frames. The gains are interpolations
within the same model. The result cannot establish performance on a
physical article or an unfamiliar optical geometry.

## Receiver

The [Franklin Nano correction](../modules/nano/franklin_nano/simulation/optical_link/repeat_pickup.py)
uses the previous camera-only estimate through the first pulse. For each
camera and port it measures changes across the start and end of that pulse
using 24 complete frames on each side. A linear fit predicts the leakage
during the second pulse. A short gap, incomplete pulse or absent repeat
leaves the earlier correction in place. No later frame revises an earlier
output. The fit requires synchronized pulse times and constant camera
alignment.

Calibration uses three command gains (0.9, 1 and 1.1) and 192 examples
per detector. The inputs come from simulated neuron recordings. The
training targets use separate constant-voltage recordings with the same
commands and independent noise. The decoder requires no simultaneous
reference stream during evaluation. Producing a representative physical
calibration remains an open requirement.

## Paired tests

At gains 0.925, 0.975, 1.025 and 1.075, the previous receiver called 323
of 512 events on time. The new receiver called 449 on time, 35 early
and 28 late. Both had zero false calls across 512 constant-voltage controls
each. These are eight underlying response traces repeated at four camera
phases with 16 noise draws. The same-site test assumes exactly the
scheduled pulse spacing and stable intensity between pulses.

The [full replay](../runs/bci_duplex/joint62.json) reuses the original
catalog and noise seeds with the new coefficients fixed. Its gains
include calibration values. The comparison tests whether unrelated modes
changed and checks the complete command, response and decoding sequence.
A control must have both ports, no reference events and no detected
events. Every simulation must have a unique matching control.

The full replay recovered 1,807 of 1,920 spikes within 25 µs. There
were 45 early calls and 68 late calls. Of the 320 same-site overlap
events, 278 met the deadline. Calls in other modes were unchanged.
Both response and decoding passed in 1,199 of 1,312 records. Voltage RMS
error after calibration remained 4.13 mV. The projected two-site model
still lacks a verified parts list, assembly, calibrated fixture, identified
articles and measured recordings. Physical testing remains on hold.

## Reproduction

Run from Franklin Everything with the project environment active.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.pickup60
python -m scripts.bci_duplex.repeat61
python -m scripts.bci_duplex.joint62
python -m pytest -q tests/unit/test_bci_pickup60.py tests/unit/test_bci_repeat61.py
```
