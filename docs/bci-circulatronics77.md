# Published Circulatronics / SWED stimulation benchmark (Candidate 77)

**Benchmark comparison only (`franklin_physical_validation: false`,
`physical_test_ready: false`, `circulatronics_replaces_franklin_spec: false`).**
Encodes the peer-reviewed preclinical stimulation-only device parameters from
Yadav, Sarkar et al., *"A nonsurgical brain implant enabled through a
cell–electronics hybrid for focal neuromodulation"*, *Nature Biotechnology*
(2025), DOI [`10.1038/s41587-025-02809-3`](https://doi.org/10.1038/s41587-025-02809-3),
and anchors exact gap ratios against Franklin's locked `200 nm` / `250`-copy /
`32`-channel design ([coupled72](bci-coupled72.md), [pprc74](bci-pprc74.md)).

## Published SWED profile (`literature_reference`)

| Parameter | Published value |
| --- | --- |
| Device class / stack | Organic semiconductor photovoltaic heterostructure (e.g., PEDOT:PSS) |
| Delivery mechanism | IV-injected monocyte–electronics hybrids homing to focal inflammation |
| Tested diameter × thickness | `10 µm` × `~200 nm` (`78.5 µm²` projected area) |
| NIR activation | `792 nm`, `15 mW/mm²` (`10 ms` pulses at `20 Hz`, `20%` duty cycle → `3.0 mW/mm²` avg) |
| Incident optical power / energy per `10 µm` disc | `1,178.1 nW` peak (`11.78 nJ` / `10 ms` pulse) |
| Focal neuromodulation precision | `~30 µm` (preclinical mouse, inflamed region) |
| Simultaneous voltage sensing | **Not demonstrated** (future work) |
| On-copy optical PPRC memory | **Not present** |
| Non-inflammatory targeting | **Not demonstrated** |
| Human clinical validation | **False** |

## Quantitative gap vs. Franklin's locked `200 nm` / `250`-copy model

| Metric | SWED (`10 µm`) | Franklin model (`200 nm` copy) | Gap ratio (SWED / Franklin) |
| --- | ---: | ---: | ---: |
| Lateral diameter | `10 µm` | `200 nm` | **`50×`** |
| Projected area (single device) | `78.54 µm²` | `31,415.9 nm²` | **`2,500×`** |
| Projected area vs. `250`-copy site sum | `78.54 µm²` | `7.85 µm²` | **`10.0×`** |
| Spatial precision / site spacing | `30 µm` | `5.0 µm` | **`6×`** |
| Pulse width / paired target gap | `10 ms` | `50 µs` | **`200×`** |
| Pulse width / camera frame period | `10 ms` | `10 µs` | **`1,000×`** |

## What this changes for Franklin

- **What literature supports today**: A `~200 nm`-thick organic photovoltaic
  disc delivered via immune-cell hitchhiking (monocytes) can self-implant in
  inflamed mouse brain and deliver `~30 µm` wireless focal stimulation under
  `792 nm` NIR (`15 mW/mm²`).
- **What remains unverified for Franklin's target**: Same-node voltage sensing,
  `50×` lateral miniaturization, `200×` faster actuation timing, `6×` finer
  two-site selectivity, non-inflammatory arbitrary targeting, and any physical
  cooperative pair-emission PPRC material.

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.circulatronics77
(cd runs/bci_duplex && sha256sum -c circulatronics77.sha256)
python -m pytest -q tests/unit/test_bci_circulatronics77.py
```
