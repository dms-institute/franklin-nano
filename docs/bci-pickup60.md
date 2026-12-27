# Timing with camera-only leakage correction

**Bench status remains on hold.** The [paired run](../runs/bci_duplex/pickup60.json)
reuses the same Franklin Bio responses, Franklin Nano optical simulation,
storage split and dual-camera noise draws as the [reference evaluation](bci-reference59.md).
It adds a receiver path that uses two existing views, their calibration
blanks and the nominal binary pulse schedule. No separate reference camera
is used by this decoder. The comparison paths run on the same captures.

## What the receiver knows

The transmitter schedule supplies the port and the start and end of each
pulse. Exposure times determine how much of a frame coincides with a pulse.
For each port and view the decoder starts with the difference between
illuminated and dark blank averages. After the first eight complete pulse
frames, it subtracts the preceding eight-frame baseline from their average.
A positive estimate replaces the initial value for subsequent frames.
It never revises earlier estimates. The first partial frame is excluded
from the estimate. The decoder sees neither actual light intensity nor
simulated membrane voltage.

The window is an engineering choice. A changing neuronal signal during
that window can bias the estimate. The method assumes known camera and
transmitter alignment, stable pickup for subsequent pulses and previously
calibrated blanks. The two site positions are supplied. This replay does
not establish unknown-site localization, a physical package or reliable
operation with drift over long recordings.

## Interpretation

Of 1,920 simulated spikes, 1,737 were called within 25 µs, 78 early and
105 late. Same-site overlap accounted for 112 of the 183 timing failures.
Across 320 such spikes the camera-only receiver obtained 208 timely calls.
The paired uncorrected and additional-reference paths obtained 0 and 289.
The 1,312 constant-voltage controls had no false calls. After the 1.8 ms
calibration interval, voltage RMS error was 4.13 mV overall and 4.65 mV
above −40 mV. These observations reuse 41 commands across four camera
phases and eight draws. They are not independent device trials.

The joint record score first checks the intended ports, required response
order for close pairs, and coincidence with the second pulse in overlap
cases. It also requires a clean decoder result. Constant-voltage controls
are scored separately. A command that should evoke a spike can no longer
earn joint credit for silence. All 1,312 simulated response records passed the actuation check and 1,129 passed both checks. The original receiver-only score remains
available for comparison.

## Reproduce

Run in Franklin Everything with the project environment active. This
regenerates the paired reference and camera-only reports.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.pickup60
(cd runs/bci_duplex && sha256sum -c reference59.sha256 pickup60.sha256)
python -m pytest -q tests/unit/test_bci_pickup60.py tests/unit/test_bci_reference59.py
```
