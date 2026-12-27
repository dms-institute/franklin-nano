# Receiver 49 · separating noise and delay

This is a synthetic detector study on the direct sensing path. The archived
command responses stay fixed. Neither physical sensing nor stimulation has
been verified. The study does not change hardware or trigger outputs.

## Controls

Train a 31-frame causal slope filter on noiseless interior gains from the
circular model. Center the call at 12.5 µs for the diagnostic and 23.5 µs
for the more conservative setting. Compare both with the original threshold.
The evaluation uses gains 0.9 and 1.1, including 16 integrated records and
four two-source records. Repeat noise and clock phases separately. Exact
pairs reuse an input delayed by five frames with simulated pickup. This is
a receiver stress test. The 512 trials per challenge share source waveforms.

A clean trial has exactly one call per reference event on the correct port,
no early calls, the correct order and at most 25 µs gap error. Report the
25 and 50 µs delivery deadlines separately, including 5 µs modeled processing.
The zero-processing diagnostic removes only this delay with calibration fixed.
It is not a bound on what a retrained receiver could achieve.

## What limits this receiver

For seed 490000, the centered filter recovered 299/512 exact pairs within
25 µs. Keeping photon noise alone also gave 299. Keeping electronic read
noise alone gave 512. The noiseless control gave 512, while removing only
processing delay gave 221. These model-specific results point to uncertainty
in the photon counts. A faster processor alone cannot correct that uncertainty.

The transmission comparison doubles the expected counts including detector
background and command pickup, representing a hypothetical change from 50%
to perfect transmission of the modeled optical path. It sums two independent
Poisson draws before a single electronic read. Signal calibration and blanks
change consistently. This is an optimistic diagnostic, not a claimed part.
It yielded 406/512 clean pairs in the strict window. No reading reached the
assumed 5,000 electron well. The control set also includes constant-voltage
replays and 320 quiet 100 ms blocks for each of three command conditions
for the conservative filter.

## Repeat with frozen calibration

Counts are clean records out of 512. Each cell lists the original receiver
followed by the conservative filter. Both runs reuse the same source traces.

| Seed | Integrated 25 µs | Integrated 50 µs | Pairs 25 µs | Pairs 50 µs |
|---|---|---|---|---|
| 490000 | 247 → 249 | 490 → 492 | 206 → 211 | 456 → 469 |
| 490001 | 221 → 220 | 489 → 493 | 199 → 213 | 456 → 472 |

Keep the original confirmation path. The conservative filter helped at
50 µs in both runs. Its small gain on the stricter integrated test reversed
on repeat, with early calls rising from eight to ten. Neither run establishes
a reliable 25 µs receiver. The conservative filter passed all 960 quiet
blocks in each run. Quiet blocks cannot assess timing during real events.

On repeat the centered filter recovered 313 strict pairs with both noise
sources, 315 with photon noise alone and 512 with read noise alone.
Perfect transmission gave 410. Removing processing delay alone gave 230.
These results isolate a limitation of the simulated receiver. They provide
no estimate of the noise distribution of a fabricated article.

## Material and assembly decision

[Woodford et al., Table 1](https://escholarship.org/content/qt2m61c635/qt2m61c635.pdf#page=18)
reports the methoxy reporter's voltage response in cells and its quantum
yield in solution. Those conditions differ. The [material audit](bci-geometry38.md)
also identifies borrowed absorption and lifetime inputs. The [inventory](bci-inventory45.md)
records only an equivalent population. No combination of those data verifies
the brightness, response, stability and actuator compatibility of a complete
copy. The memory branch remains bypassed. The device layout, material
identities and measured calibration remain open in the [bench review](bci-preflight44.md).

## Reproduce

From Franklin with Nano and Bio available run

```sh
python -c 'from scripts.bci_duplex.optics49 import run; run(); run(490001)'
python -m pytest -q tests/unit/test_bci_optics49.py
(cd runs/bci_duplex && sha256sum -c optics49.sha256 optics49_490001.sha256)
```
