# Candidate 39 · coupled circular replay

**Integrated physical testing remains on hold.** This run replaces the reused
voltage records in the circular optical audit with newly computed Franklin Bio
records. It retains the inherited channel, reporter, timing and detector
assumptions. The new numerical solver evaluates voltage-dependent current at
each integration stage using conductance samples at boundaries and midpoints.
The older solver used an iterated voltage estimate with nearest-bin lookup.
Consequently the effects of geometry and numerical integration are confounded
when comparing with earlier reports.

## Scope and evidence

The disk mean field from Geometry 38 is applied to the existing two-port
command catalog and the read field. The model uses independent, spatially
uniform membrane voltages and applies nonlinear channel kinetics to the mean
field. Local occupation, a distributed membrane and electrode interaction
are unmodeled. The weighted point-emitter image is applied to all emitted
light, including the small pickup component. Detector leakage retains its
original reference scale. This run uses stable illumination without an
upstream monitor. The noisy blank calibration, quiet prefix, frozen timing
threshold, 5 µs processing delay and 20% memory allocation are retained.

The two numerical time steps gave the same crossing counts, a maximum
crossing difference of 9.3 ns and a maximum bin-mean difference of 3.74 µV.
This checks discretization only. The independent adaptive solver test checks
the fixed-conductance case. All 41 numerical records met the expected
actuation and control criteria. Twenty overlap records had their first
crossing during the later command. Same-site repetition expects one response.

| Condition | Clean trials | Failure breakdown |
| --- | ---: | --- |
| Single | 39/40 | One missed event and one unmatched call |
| Close pair | 36/40 | Four gap failures with both calls on time |
| Same-site overlap | 40/40 | None |
| Neighbor overlap | 37/40 | Two late events, one missed event and one unmatched call |
| Quiet | 4/4 | None |
| Frozen voltage | 164/164 | None |

The active total is 152/160. Four phase replays per record share the same
reference waveform. A trial must meet the requested site count and ordering,
the 50 µs causal deadline, and for close pairs a 50 ± 25 µs gap.
The total cannot be interpreted as a physical success probability.

The same signal drives a hypothetical optical bank. Its absolute photon
balance residual was below 0.000001 photon. The first-site classifier after
input cutoff scored 577/1024 with retained state and 533/1024 after reset.
These are repeated noise samples on four held-out traces. This does not
establish useful PPRC performance.

Material co-characterization, physical routing and packing, stability under
local changes, measured processing latency, thermal evidence and independent
integrated captures remain missing. No hardware was accessed.

## Reproduce

From the Franklin root with the preceding simulation artifacts available, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.traces39
python -m scripts.bci_duplex.candidate39
python -m pytest -q tests/unit/test_bci_candidate39.py
(cd runs/bci_duplex && sha256sum -c traces39.sha256 candidate39.sha256)
```

Detector seeds combine 390000, record index, frozen-voltage flag and phase
index. Both memory conditions reuse seed [390000, 999].
