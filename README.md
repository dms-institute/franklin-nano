# Franklin Nano · BCI Nanobot Hardware & Optical-Link Design (WIP)

> **Status: Work in Progress — Simulation & Design Tooling Only**
> `physical_validation: false` · `physical_test_ready: false`
> Passing software checks do not establish physical hardware performance, safety,
> or suitability for biological use.

Part of [PhysIDE](https://physide.org) and the
[Dynamical Motif Systems Institute (DMSI)](https://dmsinstitute.org).

## General nanoengineering tools

Start with the [editable planar layout example](docs/planar-layout.md) for SVG previews, geometry checks and tolerance studies. The [materials guide](docs/nano-materials.md) covers optional ASE metal simulations, thin-film process models and literature comparisons.

## What is in this repository

- **Franklin Nano library** (`modules/nano/franklin_nano/`): Optical-link physics,
  dual-view receiver modeling, 200 nm per-copy physical area floorplan & SVG
  generator (`copy_floorplan.py`), revision-anchored preflight & acceptance gates
  (`review_packet.py`, `bench_gate.py`, `bench_ingest.py`), and the published
  Circulatronics / SWED stimulation benchmark (`circulatronics.py`).
- **BCI duplex simulation & bench scripts** (`scripts/bci_duplex/`): Coupled
  neuron + dual-camera optical receiver scaling (`coupled72.py`), 200 nm copy
  floorplan & lab commissioning auditor (`floorplan73.py`), cooperative two-pool
  optical PPRC evaluation (`pprc74.py`), preflight/timing checkers
  (`packet69.py`, `bench70.py`, `preflight75.py`, `frames76.py`), and the
  Circulatronics gap comparison (`circulatronics77.py`).
- **Design docs, drawings & bench templates** (`docs/`):
  - [Coupled 32-channel scaling (`coupled72`)](docs/bci-coupled72.md)
  - [200 nm copy floorplans & commissioning guide (`floorplan73`)](docs/bci-bench-commissioning.md)
    ([16-ch SVG](docs/bci-packet69/copy_floorplan_16ch.svg),
    [32-ch on-copy storage SVG](docs/bci-packet69/copy_floorplan_32ch_storage.svg))
  - [COTS optical bench rig procurement BOM (budgetary)](docs/bci-cots-bench-bom.md)
  - [Cooperative optical PPRC evaluation (`pprc74`)](docs/bci-pprc74.md)
  - [Published Circulatronics / SWED benchmark (`circulatronics77`)](docs/bci-circulatronics77.md)
  - [Blank revision-anchored bench dossier templates](docs/bci-packet69/plan.md)
- **Unit tests** (`tests/unit/`): Standalone `franklin_nano` tests and BCI
  verification tests.

## Release archives (GitHub Releases)

Large binary simulation archives are distributed via **GitHub Releases** (not
committed to git history) alongside `REVIEWED.sha256`:

1. `franklin-two-port-preview.zip` (`19.6 KB`) — Standalone stdlib offline
   two-port timing & camera-metadata checkers (`paired51`, `frames76`).
2. `franklin-nano-preview.zip` (`219.0 KB`) — Standalone `franklin_nano` Python
   package (including `circulatronics.py`).
3. `franklin-bci-research-release.zip` (`59.0 MB`) — Full reproducibility
   snapshot with Bio/Core dependencies and all checksummed `runs/bci_duplex/`
   archives through `circulatronics77`.

## Quick start (standalone `franklin_nano`)

```sh
python3 -m venv .venv
.venv/bin/pip install '.[test]'
.venv/bin/python -c 'from franklin_nano import capabilities; print(capabilities())'
.venv/bin/pytest -q tests/unit/test_nano_*.py
```

## Updating & re-running the full coupled BCI nanobot simulations

To edit and re-run the coupled Bio + Nano scripts (`coupled72`, `floorplan73`,
`pprc74`, `circulatronics77`, `packet69`, `bench70`, and `test_bci_*.py`)
directly inside this repo without bloating git history:

```sh
.venv/bin/pip install '.[bci]'
.venv/bin/python scripts/fetch_bci_deps.py
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/pytest -q tests/unit/test_bci_{packet69,bench70,jitter71,coupled72,floorplan73,pprc74,preflight75,frames76,circulatronics77}.py
```

`scripts/fetch_bci_deps.py` downloads `franklin-bci-research-release.zip` from
Releases, verifies its SHA-256 against `REVIEWED.sha256`, and unpacks
`modules/bio/`, `src/`, and `runs/bci_duplex/` into gitignored local paths.

## License

Copyright 2026 Dynamical Motif Systems Institute (DMSI).

- **Software** (Python/C++ source, scripts, tests, build configs):
  [Apache-2.0](LICENSE).
- **Hardware designs, drawings, and BOMs** (SVG floorplans, BOM/budget/fixture
  templates, hardware design specs): [CERN-OHL-P-2.0](LICENSE-HARDWARE).

See [NOTICE](NOTICE) for the full artifact split and third-party notices.
