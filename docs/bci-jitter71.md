# Paired-jitter failure breakdown and channel-count scaling (Candidate 71)

**Physical review remains on hold.** This simulation study diagnoses the
`81 / 320` paired command failures in [timing67](bci-timing67.md) and quantifies
how neuron-side stochastic channel jitter scales inside the same 250-copy,
200 nm circle layout ([layout57](bci-layout57.md)).

## Failure breakdown of `timing67` (`320` paired records)

| Disjoint category | Records | Share of `320` | Share of `81` failures |
| --- | ---: | ---: | ---: |
| Passed stricter delivery-gap check (`25–75 µs`) | `239` | `74.7%` | — |
| **1. Neuron spike gap outside `25–75 µs`** (channel switching) | **`40`** | **`12.5%`** | **`49.4%`** |
| **2. Neuron OK, receiver missed `25 µs` latency / event count** | **`26`** | **`8.1%`** | **`32.1%`** |
| **3. Original OK, receiver delivery gap outside `25–75 µs`** | **`15`** | **`4.7%`** | **`18.5%`** |

Nearly half (`40 / 81`) of the stricter paired failures originate in stochastic
channel switching before the optical receiver observes the membrane.

## Channel-count scaling at matched total conductance

Sweeping `channels_per_copy` across `{16, 32, 64}` while scaling single-channel
conductance inversely (`{100, 50, 25} fS`) preserves total membrane conductance
and quiet-control stability (`8/8` zero-spike controls at every setting) while
reducing stochastic open-channel shot noise ([jitter71.json](../runs/bci_duplex/jitter71.json)):

| Channels / copy (`250` copies/site) | Single-channel `g` | Active area of `200 nm` circle | Quiet controls | Paired actuation (`25–75 µs`) | Gap range (`µs`) | Pooled gap SD (`µs`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` (`4,000` / site, `noise65` baseline) | `100.0 fS` | `27.09%` | `8 / 8` | `70 / 80` (`87.5%`) | `17.18 – 82.46` | `14.55` (`1.00×`) |
| **`32` (`8,000` / site)** | **`50.0 fS`** | **`28.11%`** | **`8 / 8`** | **`78 / 80` (`97.5%`)** | **`22.52 – 79.36`** | **`10.22` (`0.70×`)** |
| `64` (`16,000` / site) | `25.0 fS` | `30.15%` | `8 / 8` | `79 / 80` (`98.8%`) | `27.45 – 79.62` | `9.16` (`0.63×`) |

Doubling to `32` channels/copy adds `1.02%` of the 200 nm projected circle and
cuts neuron-side paired failures by `5×` (`10/80` down to `2/80`), matching
`1/sqrt(2)` shot-noise scaling (`0.702`). Moving to `64` shows diminishing
returns (`9.16 µs` pooled SD) because deterministic gain variation across
`0.90–1.10` sets a residual floor. Both `50 fS` and `25 fS` points assume an
unverified physical channel molecule (`assumed_material: true`,
`physical_validation: false`).

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.jitter71
(cd runs/bci_duplex && sha256sum -c jitter71.sha256)
python -m pytest -q tests/unit/test_bci_jitter71.py
```
