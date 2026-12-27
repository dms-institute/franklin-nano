# Revision-specific bench review packet (Candidate 69)

**Physical review remains on hold.** The earlier bench dossier in
[bci-bench50](bci-bench50/plan.md) remained anchored to Candidate 39 and marked
optical storage as excluded, whereas the current simulated design
([layout57](bci-layout57.md) through [timing67 / quiet68](bci-timing67.md)) uses
two 250-copy groups and sends 20% of emitted light to optical storage.

## What Franklin now checks before a lab run

The [review packet validator](../modules/nano/franklin_nano/simulation/optical_link/review_packet.py)
and [packet generator](../scripts/bci_duplex/packet69.py) lock a bench dossier
to the exact SHA-256 digests of the current simulation archive
(`layout57.json`, `layout57.csv`, `reference59.json`, `timing67.json`,
`quiet68.json`, and `coupled72.json`):

- **Two 250-copy groups**: Rejects missing groups, duplicate IDs, or mismatched
  copy counts (for example, 256 copies instead of 250).
- **80% direct / 20% storage optical split**: Rejects packets that mark storage
  `excluded` or claim `100%/0%` direct readout. Requires either
  `on_copy_storage` (with positive per-copy storage area and `optical_storage`
  document coverage) or `bench_attenuated_split` (an explicit bench-side 80/20
  splitter or attenuator surrogate).
- **Per-copy 200 nm area budget**: Enforces the `31,415.9 nm²` projected circle
  ceiling against the `8,832.0 nm²` (`28.11%`) modeled sensing + stimulation
  floor (`2,048` reporters + `32` channels per copy at `50 fS` from
  [coupled72](bci-coupled72.md)), leaving `22,583.9 nm²` for support, routing,
  insulation, and any on-copy optical storage.
- **Non-archived physical evidence**: Requires six non-empty dossier documents
  (`assembly_drawing`, `bill_of_materials`, `article_record`,
  `fixture_calibration`, `optical_split_record`, `test_plan`) with matching
  digests, revision, and all 500 copy IDs, rejecting any reused simulation or
  template file.

## Blank packet templates and validator self-test

Blank revision-anchored templates are stored in [docs/bci-packet69](bci-packet69/plan.md):

- [manifest.template.json](bci-packet69/manifest.template.json)
- [bom.csv](bci-packet69/bom.csv)
- [copy_budget.csv](bci-packet69/copy_budget.csv)
- [fixture.csv](bci-packet69/fixture.csv)
- [plan.md](bci-packet69/plan.md)

The [archive record](../runs/bci_duplex/packet69.json) verifies all 7 automated
validator self-checks (rejecting the blank template, Candidate 39 anchor +
excluded storage, 256-copy count mismatch, 200 nm area overflow,
`on_copy_storage` with zero storage area, and reused template files; accepting
only a structurally complete temporary synthetic dossier while keeping
`physical_validation: false` and `physical_test_ready: false`).

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.packet69
(cd runs/bci_duplex && sha256sum -c packet69.sha256)
python -m pytest -q tests/unit/test_bci_packet69.py
```

To validate a real bench dossier once physical measurements and drawings exist:

```sh
python -m scripts.bci_duplex.packet69 --review /path/to/dossier/manifest.json
```
