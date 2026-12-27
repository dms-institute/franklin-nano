# Candidate 31 • Realistic EDL capacitance and fast causal receiver

**Simulation only (`physical_validation: false`, `physical_test_ready: false`).**
Candidate 31 closes both simulated bottlenecks surfaced by Candidates 27–30
by updating the actuator capacitance/drive point and replacing the 50%
Manchester + 50 µs boxcar receiver with a continuous aligned 10 µs
global-shutter read and an illumination-weighted causal EWMA estimator
(`franklin_nano.simulation.optical_link.fast_receiver`).

No physical article, textured electrode, 5 µs voltage reporter, or 10 µs
global-shutter detector has been built or measured.

## 1. Realistic EDL Capacitance (`100 fF`, `8×` command power)

[Candidate 30](bci-fixture30.md) showed the assumed `500 fF` planar capacitance
was `5,951×` (`1 mM` KCl) to `486×` (`150 mM` saline) above the bare actuator
face EDL capacitance and `220×` to `18×` above half a 200 nm sphere.

Trading capacitance against command power inside Franklin Bio HH preserves
full selectivity and sharpens the dual-site gap to `49.8 µs`:

| Parameter | Candidate 30 target | Candidate 31 target |
| --- | ---: | ---: |
| Actuator capacitance | `500 fF` | **`100 fF`** (`tau = 10 µs`) |
| Command power multiplier | `1×` (`3.01 nW`) | **`8×`** (`24.1 nW`) |
| Roughness vs. half-sphere EDL (`150 mM`, `310 K`) | `18.0×` | **`3.60×`** |
| Selectivity (`gain = 0.90–1.10`) | `[True, False]` | **`[True, False]`** (all 5 gains) |
| Dual-site electrical gap | `32.7 µs` | **`49.8 µs`** (all 5 gains) |
| Steady tile heating (`4×` cont. read + `8×` cmd) | `0.054 K` | **`0.0882 K`** (limit `1.0 K`, `r = 1.75 µm`) |
| Quasi-steady 4 ms command pulse heating | — | **`0.00183 K`** (limit `0.1 K`, `tau_diff = 3.56 µs`) |
| Photobleaching lifetime (to `75%` survival) | `417 s` | **`206.17 s`** (continuous `4×` read) |
| Single-unit terminal charge (`50 µs` gate) | `-0.147 fC` | **`-0.370 fC`** (`2.51×` larger signal; dummy SD ceiling **`0.0906 fC`** vs. `0.0360 fC`) |
| Read-induced AC pickup (`±0.02857 A/W`) | Interlock trip in Candidate 24 | **`0` spurious spikes**, **all 5 commands `[3, 2]` pass** (later spikes invariant to `0.00 ms`) |

*(A `50 fF` / `16×` option also fires selectively with `49.8 µs` dual gap at
only `1.80×` roughness vs. half-sphere EDL at `150 mM`, `310 K`.)*

## 2. Fast Causal Receiver (`fast_receiver.py`)

Diagnosis of [Candidate 29](bci-confirm29.md) uncovered two root causes:

1. **Dark-bin noise amplification**: During modulated Manchester reads (`drive`
   alternating between `0.506` and `0.001`), dividing pure background noise on
   dark bins by `0.001` exploded voltage estimates to `±3,800 mV`.
2. **Intrinsic lag of 50% duty-cycle + 20 µs reporter**: Even with **zero
   noise**, Manchester 50% reads plus a `20 µs` reporter lag could only reach
   `275 / 444` crossings within `50 µs` (`p50 = 47.6 µs`, `max = 76.0 µs`).

Switching to an illumination-weighted causal EWMA estimator (completed bins
only, zero future samples, causal bleaching tracking) on a `10 µs` global
shutter (`0` blind pairs in [Candidate 27](bci-shutter27.md)) clears the 90%
`50 µs` deadline screen with zero control false calls and zero clipping
(`max_raw_e = 1,926 e` vs. `well_e = 5,000 e`) on the exact 216 `confirm29`
noise streams (`runs/bci_duplex/candidate31.json`, **9/9 simulation checks
passed**):

| Mode | On time (`≤ 50 µs`) | Late | Lost | Extra | Control FP | Clip | `p50` / `p95` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate 29 baseline (`50 µs` boxcar, `k=2`) | `196 / 444` (`44.1%`) | `220` | `28` | `33` | `0` | `0` | `53.2 / 96.9 µs` |
| Manchester `20 µs` + causal EWMA | `199 / 444` (`44.8%`) | `202` | `43` | `47` | `0` | `0` | `50.2 / 96.9 µs` |
| **Continuous `4×`, `5 µs` lag, EWMA `0 mV`** | **`413 / 444` (`93.0%`)** | **`16`** | **`15`** | **`15`** | **`0`** | **`0`** | **`29.6 / 48.3 µs`** |
| Continuous `4×`, `5 µs` lag, EWMA `+3 mV` | `363 / 444` (`81.8%`) | `79` | `2` | `2` | `0` | `0` | `38.4 / 59.7 µs` |

## Reproduce

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.candidate31
python -m pytest -q tests/unit/test_bci_candidate31.py
```

## Remaining Physical Requirements (Outside Simulation)

- Physical 200 nm unit with `≥ 3.6×` effective electrode area (or equivalent
  high-κ dielectric) realizing `100 fF` at `150 mM` saline.
- Physical voltage reporter achieving `≤ 5 µs` response time and the modeled
  contrast/brightness without excessive bleaching.
- Synchronized `10 µs` aligned global-shutter optical receiver and real
  hardware capture/calibration covering all 24 unmeasured entries in
  `bench.json`.
