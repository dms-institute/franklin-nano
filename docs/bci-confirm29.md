# Candidate 29 • Timing errors and false calls

**Hold integrated physical testing.** None of six confirmation rules met the
50 µs event deadline for every simulated crossing. The rule with the most
on-time calls also produced the most unmatched calls under calibrated timing.

The [receiver replay](../runs/bci_duplex/confirm29.json) reconstructs all 54
[dispatch cases](bci-overlap24.md) and checks their voltage crossings against
the previous simulation. Four clock offsets per case give 216 distinct
camera noise streams. Each stream is seeded by the case and offset index,
independently of the illumination seed. This changes the noise, not the
underlying traces. The 444 crossing opportunities reuse 111 crossings across
four offsets. These are not independent biological observations.

## What changed

[Candidate 28](bci-phase28.md) checked the endpoints of a confirmation
interval. It could count two isolated highs separated by a return to rest.
The new rules require two to six consecutive estimates at or above zero
and the same number below −40 mV to rearm. Each estimate covers 50 µs
and updates every 10 µs. Consecutive estimates share four exposures.

A second scorer now independently matches each call to one earlier or
simultaneous crossing on the same site within 50 µs, including the endpoint.
An early call gets no credit. The previous 7.64 ms matching window is retained
for diagnostics. A late call is a miss for the deadline. The unmatched and
lost columns below use the longer window. Delays start at the simulated
voltage crossing and end at the last exposure used. Processing takes zero
time in the model.

| Rule with known clock | On time | Late | Lost | Unmatched calls | Median matched delay |
|---|---:|---:|---:|---:|---:|
| Two endpoints 50 µs apart | 34 | 409 | 1 | 1 | 93.1 µs |
| 2 consecutive | 196 | 220 | 28 | 33 | 53.2 µs |
| 3 consecutive | 127 | 307 | 10 | 10 | 68.4 µs |
| 4 consecutive | 83 | 356 | 5 | 5 | 80.6 µs |
| 5 consecutive | 46 | 396 | 2 | 2 | 91.9 µs |
| 6 consecutive | 24 | 419 | 1 | 1 | 104.3 µs |

In case 16 at a 5 µs offset, the earlier endpoint rule called at 9.195 ms.
The model crossed zero at 9.206687 ms. This counts as an unmatched call
and a lost crossing. No rule generated calls on the calibrated no-command
controls. This limited run cannot establish a false alarm rate in hardware.

For the 162 nonaligned captures the replay also passed the same counts to a
decoder assuming perfect alignment. The scorer retained the actual exposure
end times. Among 333 crossings the two-consecutive rule delivered 122 on
time, 188 late and lost 23. The six-consecutive rule delivered two on time,
330 late and lost one. This tests phase error in illumination normalization.
It does not test a drifting oscillator or an incorrect beam identity.

The detector is still hypothetical. The [proposed camera](bci-shutter27.md)
loses pulse orderings. The simulation assumes two stationary sites,
known beam codes and fixed dispatches. Neither autonomous feedback nor a
manufactured device is demonstrated. The [preflight](bci-recovery23.md)
and [calibration](bci-precision26.md) gaps remain open.

Run in the Franklin Everything project environment.

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.confirm29
python -m pytest -q tests/unit/test_bci_confirm29.py
```
