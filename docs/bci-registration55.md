# Two-camera alignment and timing

**Hold physical testing.** The [replay](../runs/bci_duplex/registration55.json)
kept the [two-camera receiver](bci-dual53.md) above its provisional 90%
event screen in four synthetic cases. No hardware tolerances were measured.

| Additional second-view error | Hits within 25 µs | Early | Late | Clean records |
|---|---:|---:|---:|---:|
| None | 751 | 12 | 5 | 495 |
| 310 nm lateral shift | 748 | 14 | 6 | 492 |
| 2.5 µs delay | 732 | 15 | 21 | 477 |
| Both | 732 | 16 | 20 | 477 |

Each row scores the same 768 reference events in 512 records. A clean
record requires every event on time, no extra calls and, for pairs, correct
order and gap error at most 25 µs. The 2,048 records reuse simulated voltage
traces, acquisition phases and random seeds. They are not independent
physical replicates.

The spatial perturbation is half the gap between modeled disk boundaries.
The second view uses a new optical integral with that added displacement.
The temporal perturbation is one quarter of an exposure. The second camera
integrates shifted signal and pickup before photon and read noise. The
decoder receives the mean pickup monitor and the later exposure end time
plus the existing 5 µs processing delay. A full-bin phase uses the final
source bin. The replay keeps both transmissions at 85% and reserves no
light for memory.

Franklin Nano checks the two frame sequences against expected IDs and
rejects missing, invalid or reordered frames, reversed port labels, cadence
errors and skew of a whole frame or more. These checks assume honest
metadata on a common clock. They cannot verify the actual wiring, optical
registration or latency. The synthetic replay uses complete frames and
checks saturation separately before summation. The [event export
reviewer](bci-paired51.md) alone cannot validate raw camera data.

The experiment covers one direction and magnitude of each error. It does
not establish allowable skew, drift, spatial resolution in a volume, or
simultaneous operation of a manufactured article. The [physical review](bci-preflight44.md)
still requires an identified assembly and calibrated equipment.

Run with the Franklin Everything environment active.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
python -m scripts.bci_duplex.registration55
python -m pytest -q tests/unit/test_bci_registration55.py
```
