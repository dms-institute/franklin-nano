# Candidate 27 • Can a different camera start time recover the signal?

**Hold integrated physical testing.** For the proposed 500 µs camera, changing
the start time always loses at least 14 of the 40 pulse orderings. With constant
brightness, at least 16,384 patterns then produce identical readings even if
each row could observe the full signal independently without noise.

The [replay](../runs/bci_duplex/shutter27.json) uses the 64 rows and 3.5312 µs
line interval from the [fixture](bci-recovery23.md). One isolated 800 µs write
has 80 bins. Each neighboring pair gets one bright and one dim bin. Swapping
their order preserves the recorded total if no row boundary falls strictly
inside the pair. Franklin Nano finds all gaps between row boundaries modulo
one frame, then counts the pairs that fit inside the gaps as the frame shifts.
It checks exact endpoint coincidences and every intervening interval. The
number of invisible pairs ranges from 14 to 26. Independent exhaustive tests
compare this method with integrated exposures on 40 small clock geometries.

## What the receiver could infer

The table uses aligned starts. The alternative detectors are ideal single
channels per site with continuous exposures and instantaneous readout.

| Exposure and period | Invisible pairs | Independent pair differences | 50 µs light totals available by window end |
|---|---:|---:|---:|
| Proposed rolling 500 µs | 16 | 24 / 40 | 8 / 16 |
| Hypothetical 50 µs | 32 | 8 / 40 | 16 / 16 |
| Hypothetical 10 µs | 0 | 40 / 40 | 16 / 16 |

For the last column the input can vary arbitrarily in every bin. A total is
recoverable if a weighted sum of the exposures reconstructs its five-bin
window. The numerical screen drops singular values below 1e−10 of the largest
and requires coefficient errors below 1e−8. The offline check also uses later
exposures. Neither check establishes accurate voltage decoding.

With a 2.5 µs offset on the 10 µs camera, all totals are recoverable offline.
Only three pass the numerical screen by their deadlines. With exact arithmetic
the causal inverse exists, but each available sample contains 25% current bin
and 75% previous bin. Subtracting the previous estimate multiplies its error
by three. An independent backward solve gives a final window read-noise
standard deviation about 7 × 10³⁷ times the aligned case, assuming equal
independent read noise and no prior information. This is instability of that
inverse. A delayed or biased decoder would need its own accuracy test.

This timing test excludes shot noise, background, optical mixing, neighboring
writes, exposure jitter and transfer latency. The physical stack, independent
timing and brightness references, 24 unmeasured inputs and seven mismatches
from [preflight](../runs/bci_duplex/preflight23.json) remain open.

Run from Franklin Everything with its Python environment active.

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.shutter27
python -m pytest -q tests/unit/test_bci_shutter27.py
```
