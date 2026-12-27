# COTS Optical Bench Rig Procurement BOM (Budgetary Reference)

**Status: `unverified` (`physical_validation: false`, `physical_test_ready: false`).**
Prices below are **budgetary USD estimates** for scoping and ordering — not
binding vendor quotes. Every item must be calibrated on the assembled bench and
recorded with its actual serial number, certificate, and uncertainty in
[fixture.csv](bci-packet69/fixture.csv) and [bom.csv](bci-packet69/bom.csv).

## Subsystem-to-Fixture Channel Mapping

| Subsystem | `fixture.csv` / `bom.csv` mapping | Representative COTS part(s) | Key spec to verify | Qty | Est. unit USD | Est. total USD |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **1. Dual `10 µs` global-shutter cameras** | `receiver_A`, `receiver_B` (`dual_view_receiver`) | Photron FASTCAM Mini AX200 / Phantom VEO 410L (or dual high-speed ROI sCMOS, e.g., Hamamatsu ORCA-Lightning / Kinetix at `100 kfps` small-ROI) | `10 µs` (`100 kHz`) global shutter, calibrated QE, read noise, full-well capacity, hardware sync trigger | 2 | $18,000–$45,000 | $36,000–$90,000 |
| **2. High-NA dual-view microscope optics** | `receiver_A`, `receiver_B` (`dual_view_receiver`) | Nikon CFI Plan Apo Lambda `60× / 1.4 NA` oil (or `60× / 1.2 NA` water) + dual-port relay tube lenses (`f = 200 mm`, broadband AR) | `>= 85%` per-view transmission at reporter emission band, `5.0 µm` two-site field flatness | 1 set | $8,000–$14,000 | $8,000–$14,000 |
| **3. Calibrated `80/20` optical split & dichroics** | `optical_storage_split` (`bench_attenuated_split`) | Thorlabs `BSN10R` / `BSW29R` 80:20 non-polarizing plate/cube beamsplitter + Semrock/Chroma custom dichroic & emission filter set | Measured `80% ± 2%` direct / `20% ± 2%` storage branch ratio at emission wavelength | 2 | $450–$1,200 | $900–$2,400 |
| **4. Matched zero-reporter stray-light reference** | `reference_A`, `reference_B` (`matched_reference_path`) | Dual-channel fiber-coupled Si APD / PMT reference detectors (e.g., Thorlabs `APD430A` or Hamamatsu `H10721`) + matched bandpass filters & pick-off optics | Simultaneous per-port zero-reporter background/stray-light monitoring with `>= 10 MHz` bandwidth | 2 | $1,500–$2,800 | $3,000–$5,600 |
| **5. Command & readout excitation lasers + fast modulators** | `input_A`, `input_B`, `command_A`, `command_B` | Coherent OBIS / Omicron LuxX diode lasers (separate read & command wavelengths) + dual AOMs (Gooch & Housego `3200-121`) + RF drivers | `< 1 µs` optical rise/fall time, independent `A`/`B` site beam steering (`5.0 µm` spacing) | 2–3 | $4,500–$9,000 | $12,000–$24,000 |
| **6. Master hardware clock & pulse/delay generator** | `clock_id`, `relative_time_bound_us` (`temperature_and_clock`) | Stanford Research Systems `DG645` (or Quantum Composers `9528`) 8-channel digital delay/pulse generator + 10 MHz OCXO reference | `< 25 ps` jitter, `< 0.5 µs` inter-channel skew across cameras, AOMs, and output monitor | 1 | $4,500–$6,500 | $4,500–$6,500 |
| **7. Independent stimulation output monitor** | `output_A`, `output_B` (`output_monitor`) | Patch-clamp amplifier / low-noise headstage (e.g., Molecular Devices MultiClamp `700B` or HEKA `EPC 10`) + `>= 1 MHz` digitizer (Digidata `1550B` / NI `PCIe-6363`) | Independent electrical readout resolving `25–75 µs` paired gaps and dummy-subtracted `±4v_bound` selectivity | 1 | $12,000–$22,000 | $12,000–$22,000 |
| **8. Micro-thermometry & stage stabilization** | `temperature` (`temperature_and_clock`) | High-resolution NTC/RTD micro-probe + Lakeshore/Thorlabs `TC300` controller + piezo Z-drift stage (Mad City Labs `Nano-Z100`) | `<= 0.01 K` thermal resolution (`< 0.1 K` steady heating check), `< 50 nm` RMS drift | 1 set | $5,000–$9,500 | $5,000–$9,500 |
| **9. Optical table, cage mechanics & dark enclosure** | Fixture mechanical envelope | Newport / Thorlabs damped breadboard (`4'×6'`), 30 mm cage optics, kinematic mounts, light-tight blackout enclosure | Stray ambient background `< 1 e-/px/10 µs` | 1 set | $6,000–$12,000 | $6,000–$12,000 |

**Total estimated COTS bench rig budget**: **~$87,400 – $186,000** (primarily driven by the two `100 kfps` global-shutter cameras).

## Phased ordering recommendation (de-risk before buying dual cameras)

1. **Phase A — Inert optical & timing checkout (~$18k–$35k)**: Order items `3`, `4`, `5`, `6`, `8`, `9` plus a single borrowed/demo high-speed camera. Verify `< 1 µs` AOM pulse timing, `80/20` split ratio, stray-light reference isolation, and common-clock skew (`u <= 1.0 µs`).
2. **Phase B — Dual-view full-rate capture**: Add the second synchronized `100 kfps` camera (`1`) and high-NA dual-port optics (`2`), then complete all `11` rows of [fixture.csv](bci-packet69/fixture.csv).
3. **Phase C — Active material & article tests**: Add item `7` (independent electrical monitor) only once candidate reporter/channel materials (`sensing` + `stimulation` roles in [bom.csv](bci-packet69/bom.csv), targeting `32` channels/copy at `~50 fS` per [bci-coupled72.md](bci-coupled72.md)) exist for single-unit characterization.
