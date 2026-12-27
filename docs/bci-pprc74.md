# Cooperative two-pool optical PPRC on the locked 250-copy / 32-ch design (Candidate 74)

**Physical review remains on hold (`assumed_material: true`,
`physical_validation: false`, `physical_test_ready: false`).** This study wires
the hypothetical cooperative two-pool optical PPRC directly onto the locked
`250`-copy × `2,048`-reporter (`512,000` reporters/site, `32` channels/copy,
`80%` direct / `20%` storage split) photon budget from [layout57](bci-layout57.md),
[reference59](bci-reference59.md), and [coupled72](bci-coupled72.md)
([pprc74.json](../runs/bci_duplex/pprc74.json)).

## Results on the locked `250`-copy `20%` storage tap (`4,000` centers/pool, `1,667.8` ph/bin)

| Mode (12 seeds × 3 phases w/ reversal) | `0.85×` dual-view mean | `0.85×` phases `[P1, P2, P3]` | `1.00×` nominal mean | Status |
| --- | ---: | --- | ---: | --- |
| **`integrated` (2-band cooperative)** | **`88.89%`** | `[91.5%, 86.6%, 88.5%]` | **`92.09%`** | **PASS (`>= 85%` all phases)** |
| **`history` (continuous carry-over)** | **`87.76%`** | `[88.7%, 86.6%, 87.9%]` | `91.22%` | **PASS** |
| `resolved` (time-resolved) | `86.70%` | `[89.3%, 84.4%, 86.4%]` | `90.26%` | PASS (mean) |
| `leak_10` (`10%` cross-pool pump leak) | `82.93%` | `[84.1%, 81.9%, 82.8%]` | `87.21%` | Degraded |
| `merged` (single-band, no pair separation) | `75.97%` | `[76.8%, 75.6%, 75.6%]` | `78.57%` | Degraded |
| `dark_pairs` (`pair_yield = 0`) | `60.08%` | `[60.4%, 59.8%, 60.1%]` | `60.53%` | Control (low) |
| `reset` (state wiped between pulses) | `49.85%` | `[50.8%, 48.7%, 50.0%]` | `50.10%` | Control (chance) |
| `disabled` (`pair_rate = 0`) | `49.69%` | `[50.1%, 49.8%, 49.2%]` | `49.82%` | Control (chance) |
| `passive_exchange` (`k_ex = 2×10⁴ s⁻¹`) | `50.80%` | `[50.7%, 51.5%, 50.2%]` | `50.26%` | Control (chance) |
| `replay` (shuffled feedback) | `50.56%` | `[51.4%, 49.1%, 51.2%]` | `50.45%` | Control (chance) |
| `candidate02_passive_control` | `49.59%` | `[50.7%, 49.1%, 49.0%]` | `49.85%` | Control (chance) |

## Optical throughput sweep (`250`-copy `20%` tap)

| Detection throughput scale | Mean 3-phase XOR | Worst phase | Cooperative pair `e⁻` (code `11`) | Clears `>= 85%` all phases |
| ---: | ---: | ---: | ---: | --- |
| `0.50×` | `76.65%` | `74.84%` | `52.1` | No |
| **`0.85×` (locked dual-view)** | **`88.89%`** | **`86.59%`** | **`88.6`** | **Yes** |
| **`1.00×` (nominal)** | **`92.09%`** | **`90.85%`** | **`104.2`** | **Yes** |
| `1.50×` | `96.79%` | `95.44%` | `156.4` | Yes |
| `2.00×` | `98.03%` | `97.04%` | `208.5` | Yes |

## Interpretation

The simulated two-band reservoir met the 85% XOR target in each phase at
0.85× nominal detection throughput. Its weakest phase cleared the target
by 1.59 percentage points. Five designated negative controls scored near
chance. The separate dark-pair ablation retained 60.08% accuracy.

The lowest passing **tested** scale was 0.85×. No intermediate value between
0.50× and 0.85× was tested. The sweep scales detection probability and
cannot establish a minimum physical transmission. At 0.85×, merging the
two bands reduced mean accuracy to 75.97%.

This calculation shares a photon budget with the sensing design. It does
not demonstrate simultaneous operation of sensing, stimulation and memory
on the same copy. The cooperative material remains hypothetical. The
[coupled timing study](bci-coupled72.md) recorded 45 failures in 320 paired
trials. Physical testing remains on hold.

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.pprc74
(cd runs/bci_duplex && sha256sum -c pprc74.sha256)
python -m pytest -q tests/unit/test_bci_pprc74.py
```
