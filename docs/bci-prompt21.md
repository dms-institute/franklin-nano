# Candidate 21 • External memory and a two-site inert checkout

**Hold integrated physical testing.** The [replay](../runs/bci_duplex/prompt21.json)
uses synthetic optical counts and charge measurements. There is no physical
article, measured microscope calibration or validated electrical interface.
The receiver stores two frames externally. All light goes to prompt detection.
This changes the architecture in [Candidate 20](bci-envelope20.md) and
removes particle memory and autonomous reservoir computing.

## What the receiver can distinguish

At 5 µm center spacing a single 200 nm particle per site scored 2,091 of
3,072 forced parity decisions. Parity indicates whether two events occurred
at different sites. Even with the shape of each event supplied to the
decoder the estimated upper bound is 74.55% at the modeled background.
For each waveform let a and b be the two expected electron traces. Swapping
the event exchanges the ports. The Poisson affinity is
B = exp(−Σ(√a − √b)²), so total variation is at most √(1 − B²).
The difference between the two parity mixtures factors into the product
of the two bit differences divided by two. For independent uniform bits
and independently drawn held-out profiles the accuracy ceiling is
(1 + mean(√(1 − B²))²)/2. This floating-point calculation ignores read
noise and clipping. It applies to fresh inputs without schedule information.

## Integrated replay

The selected simulated site is 16 × 16 copies on 220 nm centers, spanning
3.50 µm. The two sites use 512 particles together. Each uses the prior
2,000-reporter proxy and actuator area allocation. The command beam standard
deviation was scaled by 5/11 from 2.5 µm to 1.136 µm at fixed peak intensity.
The model integrates over the actual grid. Routing signal scales with
intercepted command power relative to the reference array. Longer detector
exposures increase both background and signal with one read per exposure.
A 40 µs exposure consumes another 300 µs of reserved idle time across ten
routing windows. The assumed isolation of those windows from the actuator
requires measurement.

| Center spacing | Beam standard deviation | Routing exposure | Correct dummy responses / 3,072 |
|---|---|---|---|
| 11 µm | 2.5 µm | 10 µs | 3,072 |
| 5 µm | 2.5 µm | 10 µs | 0 |
| 5 µm | 1.136 µm | 10 µs | 28 |
| 5 µm | 1.136 µm | 40 µs | 3,072 |
| 5 µm | 1.136 µm | 80 µs | 3,072 |

All rows use 256 particles per site. Each seed has 384 training examples,
128 independent qualification checks and 1,024 held-out attempts. Qualification
requires ≥95% dispatch, agreement with the observed dummy edges and no alarm.
An electrical fault stops subsequent requests. Target charge at the narrower
setting is ±19.06 fC per edge with assumed 0.1 fC noise. Both are model inputs
or predictions. Selection used these same runs, so results are exploratory.

At 40 µs, blank and double events were refused. A 30% reduction in input
light left all nominal decisions correct. A missing falling edge stopped
each run after the first request. Matching frame numbers and a CRC recorded
at acquisition detect reordered records and changed payloads in storage.
Swapping the first input **before** acquisition still gives 1,540 wrong
outputs. Independent source synchronization remains unresolved.

## Timing and voltage

Each decision uses two 800 µs events separated by 20 µs in a 7.64 ms
serial cycle. A separate voltage test generates simultaneous independent
uniform steps from −65 to +35 mV at both sites, applies the Franklin reporter
response, optical mixing, Poisson noise, clipping and read noise, then
uses an affine fit from settled reference levels. Five 10 µs bins per
estimate give 50 µs sampling and about 12.2 mV root mean square error
across three seeds. This is a two-site step test. Spatial resolution,
continuous stimulation during recording, motion, tissue transport and
whole-brain scaling remain unverified.

## Offline reproduction and capture

Run from Franklin Everything with its Python environment.

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.prompt21
python -m scripts.bci_duplex.capture21 --help
python -m pytest -q tests/unit/test_bci_prompt21.py
```

The analyzer accepts a numeric NPZ from an inert fixture with independent
signed edge references and positive measured charge noise in coulombs.
Keep the article ID, calibration, original frames and independent timing
record with each file. Use the seed-specific memory19.schedule ordering.
For N = 1,536 records, export these arrays.

| Key | Shape | Meaning |
|---|---|---|
| counts_e | N × 2 × 2 × 80 | Record, slot, port, bin in electrons |
| clipped | Same | Boolean hardware flags |
| frame_id | N × 2 | Zero-based record number on each slot |
| crc32 | N × 2 | At acquisition, CRC32 of little-endian float64 slot bytes followed by boolean clip bytes in C order |
| start_s | N × 2 | Slot starts in seconds on one clock |
| sent_port | N | Signed integer −1 when quiet, otherwise 0 or 1 |
| edges_c | N × 2 × 2 | Coulombs on each port, rising then falling |

Training must remain quiet. The analyzer checks every dispatch and quiet
window, including records after faults. It rejects missing IDs, altered
frames and slot timing errors over half a bin. Its review flag requires
no clipping or output faults and a descriptive lower coverage limit of
95%. It cannot establish provenance, validate routing internals or authorize
hardware. The [single-unit checkout](bci-fixture16.md) still needs measured
controls before an array comparison is meaningful.
