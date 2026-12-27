# Candidate 15 — historical subsystem simulation

**Superseded for integration claims by [Candidate 16](bci-matched.md).** The 18 checks below used different actuator allocations, reporter models and optical splits. The tile has 400 units per site. The original water-path check used the 488 nm fixture setting while the proxy budget uses 522 nm. These results are preserved as separate software benchmarks.

No physical material, biological response, delivery system, thermal safety, or
in-vivo compatibility is validated here. Hypothetical inputs (`vf_ome_cl_proxy`
reporter, cooperative pair-emission rate `k = 2 × 10⁵ s⁻¹`, Bio HH actuator
RC/responsivity, external MZM carrier, and independent return witness path)
are explicitly flagged (`assumed_material: true`).

## Scorecard (`runs/bci_duplex/integrated.json`)

**18 / 18 simulation checks passed** (`seed = 150000`, `113.07 s`, SHA-256
`5dde6668d3b10ec36602ca21c726d04facf5dabb9f4b4701bbe4f4aa11fa89d0`).

| Subsystem | Result | Key Metrics | Status |
| --- | --- | --- | --- |
| Geometry & spacing | `4.38 µm` span < `5 µm` | `400` units/site, `2,000` reporters/unit, `direct_e = [688.35, 4.46]`, `spill = 20.8%` | PASS |
| Pure-water path (2 mm) | `< 0.1%` loss at all 3 bands | `488 nm`: `0.0029%`; `536 nm`: `0.0092%`; `660 nm`: `0.0820%` | PASS |
| Selective Bio HH actuation | `gain = 0.90–1.10` | Target fires `6.82–7.00 ms`; neighbor strictly silent (`0` off-target spikes) | PASS |
| Ordered dual Bio HH firing | `gain = 0.90–1.10` | Equal-gain gap `32.7 µs` (all pairs within `25–75 µs`) | PASS |
| Blind timing (all 6 conditions) | `n = 200`, `ref_scale = 0.9` | `100%` sens on single/actuated; pair recovery `98.0%` (`pair`), `98.5%` (`dual`), `99.0%` (`matched`); `0` false calls, `0` clipping; `p50 = 4.5–6.1 µs`, `p95 = 13.1–18.0 µs` | PASS |
| Cooperative PPRC (20% shared tap) | 12 seeds, 3 phases w/ reversal | `integrated`: **`90.76%`** (`[92.9, 89.0, 90.4]`), `history`: `90.22%`, `leak_10`: `85.46%`, `merged`: `79.36%`, ledger err `8.4 × 10⁻¹²`, substep L2 `1.7 × 10⁻⁴` | PASS |
| PPRC negative controls | All fail as expected | `reset`: `49.3%`, `disabled`: `49.9%`, `passive_exchange`: `50.1%`, `replay`: `50.1%`, `candidate02_passive`: `50.7%`, `dark_pairs`: `60.8%` | PASS |
| Closed-loop 96-node MZM → Bio HH | `1,024` 6-tick episodes | `nominal`: **`1,016/1,024` (`99.22%`, 95% lo `98.59%`)**; `swapped`: `767/1,024` (`74.90%`); `adaptive`: `1,009/1,024` (`98.54%`, rerouted at `[346, 687]`) | PASS |
| History ablation controls | `reset` & `shuffled_history` | Both `< 35%` on `both_actions` | PASS |
| Live fixed-slot return witness | Wired onto Bio HH commands | `stable`: `768/768`, `0` wrong; `crossed`/`common`/`duplicated`: **`512/512` manifested faults blocked, `0` wrong**; `lost`: `768/768` blocked; `late`: `1` wrong caught at ep `512` then latched; `weak_32x` (70% tx): `768/768`, `0` wrong | PASS |
| Guarded shared-budget afterglow | `1,024` episodes + `512` invalid | `afterglow_corrected`: `1,024/1,024`; `stable`: `1,013` ok / `11` quiet / `0` wrong; `reversed`/`blocked`: `1,024` quiet / `0` wrong; `invalid`: `0/256` silent, `0/256` pair | PASS |
| 32-site parallel readout (`±2%` step) | `1,024` records, buffered track | `1,024/1,024` flags; `1,002/1,024` exact timing (`96.95%` 95% lower limit) | PASS |
| Noisy single-particle checkout | `300` blocks, `0.10 fC` gate SD | **10/10 contrasts resolved** + dummy gain check resolved (`0.9977 ± 0.0156`, `1.0141 ± 0.0160`) | PASS |
| Honest validation flag | Required | `physical_validation: false` | PASS |

## Key Engineering Finding: Dummy-Check vs. Particle-Contrast Noise Floor

On the single 200 nm unit (`0.496 fC` predicted charge per 50 µs edge, `n = 300`
blocks):

- To resolve **10 / 10 particle contrasts** at 5σ requires a paired contrast SD
  `< 1.72 fC` (`< 0.86 fC` single-gate SD). At `0.50 fC` single-gate SD, all
  10/10 particle contrasts resolve in simulation.
- To ALSO certify the **instrument gain to ±10% at 5σ** via the paired dummy
  check (`|gain - 1| + 5 * sem <= 0.10`) requires a tighter single-gate SD:
  **`≤ 0.122 fC`** (`max_dummy_gate_sd_c`). At `0.10 fC` both the dummy check
  and all 10/10 particle contrasts resolve cleanly.

## Optical estimates for separate operating modes

| Item | Energy / Power |
| --- | --- |
| Read power per tile | `8.80 × 10⁻⁷ W` (`88.0 nJ` per `100 ms` block) |
| Command pulse peak | `7.29 × 10⁻⁹ W` (`29.1 pJ` per `4 ms` pulse) |
| Cooperative memory tap (max input) | `3.27 fJ` per `320 µs` record |
| External 96-node MZM carrier | `5.76 pJ` per 6-tick episode |
| Return witness (nominal, `1×`) | `2.92 fJ` per active episode |
| Return witness (`70%` tx, `32×`) | `93.6 fJ` per active episode |
| Guarded afterglow writes | `1.41 nJ` per record |
| 32-site parallel readout (`400 µs`, `16×`) | `11.26 nJ` per record |

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -m scripts.bci_duplex.integrated
.venv/bin/python -m pytest -q tests/unit/test_bci_integrated.py
```

## Remaining Physical Gaps (Not Solvable in Simulation Alone)

1. A real voltage reporter matching the `vf_ome_cl_proxy` contrast and
   brightness inside a 200 nm particle.
2. A real material realizing the hypothetical cooperative pair-emission band
   (`k = 2 × 10⁵ s⁻¹`, `pair_yield = 0.6`).
3. Measured actuator RC, responsivity, membrane coupling, return path, and
   amplifier noise floor (`≤ 0.122 fC` single-gate SD for 300-block ±10% dummy
   gain certification).
4. Tissue scattering, thermal heating, photobleaching over chronic runs,
   delivery/anchoring, immune compatibility, and in-vivo validation.
