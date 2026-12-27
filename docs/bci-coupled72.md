# Full coupled neuron + dual-camera receiver replay across channel counts (Candidate 72)

**Physical review remains on hold.** [Candidate 71](bci-jitter71.md) only
simulated neuron-side actuation (`80` stochastic trajectories). This study
replays all `320` paired command captures (`10` paired cases × `8` stochastic
trajectories × `4` camera phases) plus `32` quiet controls through the full
frozen dual-camera optical receiver and [timing67](bci-timing67.md) strict
`25–75 µs` delivery-gap gate ([coupled72.json](../runs/bci_duplex/coupled72.json)).

## End-to-end coupled results (`320` paired captures, `32` quiet controls)

| Channels / copy (`250` copies/site) | Single-channel `g` | Active area of `200 nm` circle | Strict `25–75 µs` pass | Original pass | Neuron gap fail | Receiver latency fail | Delivery-gap-only fail | Quiet controls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` (`timing67` baseline) | `100.0 fS` | `27.09%` | `239 / 320` (`74.7%`) | `254 / 320` | `40` | `26` | `15` | `32 / 32` |
| **`32` (recommended knee)** | **`50.0 fS`** | **`28.11%`** | **`275 / 320` (`85.9%`)** | **`285 / 320`** | **`8`** | **`27`** | **`10`** | **`32 / 32`** |
| `64` | `25.0 fS` | `30.15%` | `280 / 320` (`87.5%`) | `284 / 320` | `4` | `32` | `4` | `32 / 32` |

## Pre-fabrication design conclusion

- At `16` channels/copy (`100 fS`), `coupled72` reproduces `timing67` exactly
  (`239/320` strict, `254/320` original, `40` neuron / `26` receiver / `15` gap).
- Doubling to **`32` channels/copy (`50 fS`)** adds `1.02%` of the `200 nm`
  circle (`+320 nm²`), cuts neuron-side jitter failures `5×` (`40 → 8`), and
  raises end-to-end strict paired delivery by **`+11.2` percentage points**
  (`239/320 → 275/320`, `85.9%`) with `32/32` clean quiet controls.
- Moving to `64` channels/copy (`25 fS`) adds only `+5` strict pairs (`87.5%`)
  because receiver-side `25 µs` latency/event-count failures plateau at
  `27–32` records. `32` channels/copy is the clear knee of the curve, subject
  to identifying a real physical `~50 fS` channel molecule
  (`assumed_material: true`, `physical_validation: false`).

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.coupled72
(cd runs/bci_duplex && sha256sum -c coupled72.sha256)
python -m pytest -q tests/unit/test_bci_coupled72.py
```
