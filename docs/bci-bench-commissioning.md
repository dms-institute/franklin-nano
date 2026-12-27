# Physical floorplan and bench commissioning guide (Candidate 73)

**Physical review remains on hold (`physical_validation: false`,
`physical_test_ready: false`).** See the [first physical test review](bci-preflight75.md) for open design and
measurement requirements. This guide covers three planning tools.

1. Deterministic `200 nm` per-copy physical area floorplans and scaled SVG
   engineering drawings ([copy_floorplan.py](../modules/nano/franklin_nano/simulation/optical_link/copy_floorplan.py)).
2. Concrete commissioning targets for all `8` BOM roles (`bom.csv`) and all
   `11` fixture channels (`fixture.csv`).
3. An automated commissioning auditor and `packet69` manifest builder
   ([bench_ingest.py](../modules/nano/franklin_nano/simulation/optical_link/bench_ingest.py),
   [floorplan73.py](../scripts/bci_duplex/floorplan73.py)).

## 1. Per-copy `200 nm` circle floorplan (`31,415.9 nm²`)

All four variants fit inside the `200 nm` diameter circle (`249.96 nm` lattice
pitch, `49.96 nm` edge-to-edge neighbor gap) and pass
`review_packet.check_area_budget`:

| Variant | Active (`rep + ch`) | Routing | On-copy storage | Support (`8 nm` ring) | Insulation (`8 nm` rim) | Unallocated margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `16 ch`, `bench_attenuated_split` | `8,512.0 nm²` (`27.1%`) | `3,600.0 nm²` | `0.0 nm²` | `4,423.4 nm²` | `4,825.5 nm²` | `10,055.1 nm²` (`32.0%`) |
| `16 ch`, `on_copy_storage` | `8,512.0 nm²` (`27.1%`) | `3,600.0 nm²` | `4,200.0 nm²` | `4,423.4 nm²` | `4,825.5 nm²` | `5,855.1 nm²` (`18.6%`) |
| `32 ch`, `bench_attenuated_split` | `8,832.0 nm²` (`28.1%`) | `3,600.0 nm²` | `0.0 nm²` | `4,423.4 nm²` | `4,825.5 nm²` | `9,735.1 nm²` (`31.0%`) |
| `32 ch`, `on_copy_storage` | `8,832.0 nm²` (`28.1%`) | `3,600.0 nm²` | `4,200.0 nm²` | `4,423.4 nm²` | `4,825.5 nm²` | `5,535.1 nm²` (`17.6%`) |

Scaled model drawings (stamped `PHYSICAL VALIDATION: FALSE`):
- [copy_floorplan_16ch.svg](bci-packet69/copy_floorplan_16ch.svg)
- [copy_floorplan_32ch_storage.svg](bci-packet69/copy_floorplan_32ch_storage.svg)

## 2. Bench fixture commissioning checklist (`11` channels in `fixture.csv`)

Perform inert calibration in this order before introducing any active article:

1. **Common timebase (`clock_id`, `relative_time_bound_us`)**: Lock both
   cameras, command laser drivers, and independent output monitor to a shared
   hardware trigger/PPS clock; verify relative skew `2u` leaves the `25–75 µs`
   delivery-gap window intact (target `u <= 1.0 µs`).
2. **Dual-view receiver (`receiver_A`, `receiver_B`)**: Two `10 µs`
   global-shutter sCMOS/high-speed cameras (`>= 85%` path transmission)
   calibrated for conversion gain, read noise, full-well capacity, and
   inter-camera phase skew.
3. **Matched stray-light reference (`reference_A`, `reference_B`)**:
   Simultaneous zero-reporter optical reference channel per port and view with
   measured spectral/spatial isolation and independent dark/noise calibration.
4. **Command & input paths (`input_A`, `input_B`, `command_A`, `command_B`)**:
   Calibrate irradiance at the `5.0 µm` two-site focal plane, beam-waist
   crosstalk, and `80%` direct / `20%` optical-storage split (or external
   calibrated attenuator surrogate).
5. **Independent output monitor & thermometry (`output_A`, `output_B`,
   `temperature`)**: Independent electrical/optical probe confirming
   dummy-subtracted stimulation selectivity (`±4v_bound`) and steady-state
   temperature rise (`< 0.1 K` modeled target).

## 3. Running the automated commissioning & acceptance gates

Once real lab files replace the blank templates in a separate dossier folder:

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 1. Audit BOM (8 roles), fixture calibration (11 channels), and manifest digests
python -m scripts.bci_duplex.preflight75 /path/to/lab_dossier --on 2026-12-26

# 2. Run revision-anchored preflight review
python -m scripts.bci_duplex.packet69 --review /path/to/lab_dossier/manifest.json

# 3. Score offline bench acquisition (timing67 + quiet68 + output monitor)
python -m scripts.bci_duplex.bench70 --manifest /path/to/lab_dossier/manifest.json --run /path/to/acquisition.json
```

## Reproduce self-checks

```sh
python -m scripts.bci_duplex.floorplan73
(cd runs/bci_duplex && sha256sum -c floorplan73.sha256)
python -m pytest -q tests/unit/test_bci_floorplan73.py
```
