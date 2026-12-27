# Two-camera records for the inert bench

The [frame reviewer](../scripts/bci_duplex/raw56.py) decodes both cameras
before scoring the [paired event export](bci-paired51.md). Run from Franklin
Everything with the project environment active.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
python -m scripts.bci_duplex.raw56 --export docs/bci-bench50/synthetic51.json --frames runs/bci_duplex/raw56/synthetic.npz
python -m pytest -q tests/unit/test_bci_raw56.py
```

The example intentionally exits 1. Its deterministic [test pattern](../runs/bci_duplex/raw56/synthetic.npz)
and the earlier event list disagree. The [review](../runs/bci_duplex/raw56/review.json)
reports calls 87.5 µs after the pair references. No pair fits the 25 µs
window. The separate positive control advances the pattern seven frames,
corrects the dummy monitor contrast and supplies matching calls. All six
pairs pass. These are software checks with constructed data. Neither result
measures device sensitivity. Use `--rehearse` to regenerate the example.

## Frame contract

Supply a numeric and Unicode NPZ without pickled objects. Store the lowercase
SHA-256 of the exact event JSON bytes in scalar string `export_sha256` and
two distinct names in `camera_ids`. For each of nine blocks prefix every
field below with the order and command, for example `AB_off_counts_e`.

| Field | Shape | Contents |
|---|---|---|
| cameras, clocks, ports | 2 each | Camera IDs in file order, common clock IDs and registered AB labels |
| ids | 2 × N | Frame IDs from zero, one row per camera |
| ends_s | 2 × N | Exposure end in seconds relative to block origin |
| counts_e | 2 × 2 × N | Electrons by camera, port and frame |
| invalid | Same as counts | Boolean loss, clipping or invalid sample flags |
| pickup | Same as counts | Nonnegative monitor relative to command blank |
| blank_e | 2 × 2 × 2 × 256 | Electrons by camera, off/on condition, port and sample |
| blank_invalid | Same as blank | Boolean invalid flags |

N is 10,211. The decoder discards the prefix sample, checks 180 quiet
frames and uses the frozen 31-frame filter. Frame 211 ends near zero.
The later end plus 5 µs must lie in the first 10 µs interval. This gives
10,000 decision times over 100 ms. Both streams must use the fixed 10 µs
period with less than one frame of relative skew. The reviewer subtracts
each camera's measured leakage before combining counts. It separately
checks the resting gain of each camera within the model's 10% tolerance.

Exit 0 means the submitted and recomputed calls agree within 1e−8 µs
and the paired timing, quiet and monitor screens pass. Preserve full
precision during export. Exit 1 indicates a failed screen and exit 2 an
input error. Even a consistent export stays on hold. Clock names, IDs
and flags cannot authenticate the physical equipment or prove placement.
The [dual-view model](bci-registration55.md) assumes 85% transmission per
view, no memory diversion and a fixed processing delay. These parameters
and the [article records](bci-preflight44.md) still need physical evidence.

## Linking the same articles across records

For a documented replay, add `--manifest path/to/manifest.json` to the
export and frames command. Each event export needs four extra top-level
fields. Set `manifest_sha256` to the digest of the exact reviewed manifest,
`revision` to its article revision, and `fixture_calibration_sha256` to
the digest of the linked calibration file. Map A and B in `port_groups`
to the two distinct group IDs. Each port's article ID must occur in its
assigned group. The frames bind to that exact export via `export_sha256`.

The check rejects byte-identical archived rehearsal inputs. It checks
identity and file consistency only. The decoder still uses its archived
model parameters. A digest cannot establish measurement authenticity or
verify calibration contents. Replays without a manifest remain unlinked.
