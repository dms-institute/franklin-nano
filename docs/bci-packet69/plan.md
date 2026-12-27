# Revision-specific inert bench review sheet (Candidate 69)

Draft template only. Keep these template files unchanged and fill actual measured
values into a separate dossier directory before calling:

```sh
python -m scripts.bci_duplex.packet69 --review /path/to/dossier/manifest.json
```

## Locked simulation basis

- Two sites spaced `5.0 um` apart, `250` identical `200 nm` copies per group (`pitch = 249.96 nm`, radial clearance `24.98 nm`).
- Per copy: `2048` reporters and `32` channels occupying `28.11%` (`8832.0 nm^2` of `31415.9 nm^2`), leaving `22583.9 nm^2` for support, routing, insulation, and any on-copy optical storage.
- Optical split: `80%` direct readout / `20%` optical storage (`storage_mode` must be `on_copy_storage` with positive `storage_area_m2`, or `bench_attenuated_split` with an external calibrated 80/20 split record).
- Timing & quiet benchmarks: `25-75 us` paired delivery gap (`timing67`: `275/320` simulated pairs), `100 ms` quiet controls (`quiet68`: `0/512` per condition, upper limit `0.931%`).

No physical approvals or measured values are recorded here. `physical_validation` remains `false`.
