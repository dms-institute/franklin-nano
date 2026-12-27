# Candidate 23 • Repeated requests and instrument checks

**Hold integrated physical testing.** A longer delay resolves the missed
response in the nominal model. It does not meet the desired 50 µs response
time. The [preflight report](../runs/bci_duplex/preflight23.json) identifies
seven settings that differ between the simulated detector or reporter and the
proposed fixture, 24 unmeasured fixture inputs and six missing evidence groups.

## Repeated commands

The [recovery run](../runs/bci_duplex/recovery23.json) checks the source hashes
of [Candidate 22](bci-marked22.md) and reproduces its five-request membrane
crossing times to within 1 µs. The new comparison covers all 32 binary sequences
of five requests with two independent virtual membranes. There is no state
reset within a sequence. Symmetric sequences use reflected voltage traces with
independent detector noise. These are deterministic model cases, not biological
replicates. Correct upstream routing is assumed. A request succeeds if exactly
one target spike and no opposite spike occur in the following 7.64 ms.

| Minimum interval at the same site | Successful responses | Extra spikes |
|---|---|---|
| 7.64 ms | 82 / 160 | 0 |
| 15.28 ms | 102 / 160 | 0 |
| 22.92 ms | 160 / 160 | 0 |

The queue keeps request order and adds idle slots. At 22.92 ms spacing the
last request was delayed an average of 34.86 ms, up to 61.12 ms. Only the
original five-command sequence was also checked at zero and ±10% actuator
gain changes. Zero gain produced no spikes. Both nonzero variants produced
five. The queue cannot sustain an arbitrary input rate.

A single above-zero optical sample produced false calls. The receiver now
requires two consecutive estimates at or above zero and two below −40 mV
to rearm. Both fresh noise draws matched the virtual responses in each
nominal sequence. At the longest spacing their median detection delays were
125 and 115 µs relative to modeled voltage crossings. These are offline
decisions with a hypothetical fast detector. Continuous 50 µs voltage samples
do not imply 50 µs spike timing or closed-loop control.

## Instrument and article checks

- The [camera replay](../runs/bci_duplex/camera23.json) integrates each 10 µs
  source bin over all rolling rows, including frames that began before the
  aligned write. Even granting all rows independent noiseless observations,
  the resulting matrix has rank 48 for 80 unknowns. Sixteen of 40 adjacent
  pairs have identical columns. Exchanging their complementary illumination
  order at constant brightness leaves every integrated reading unchanged.
  The idealized 10 µs detector has rank 80. Real timing, bandwidth, clipping
  and switching remain unmeasured.
- A 200 nm unit on 220 nm centers leaves at most 10 nm radial clearance per
  side for additional layers before tolerances. Assuming the modeled 0.5 pF
  occupies only the actuator face implies 215 F/m². The equivalent plate
  calculation is a dimensional check. Neither the capacitor nor an alternative
  interface has a demonstrated physical stack.
- The [read-beam pickup calculation](../runs/bci_duplex/pickup23.json) uses
  the assumed exponential current response. It bounds charge over five aligned
  bins for a balanced illumination burst with either starting phase and a
  possible dark tail. The read beam delivers seven times the command beam's
  peak power at the actuator. In this model an absolute read responsivity
  below about 0.001 A/W suffices to keep deterministic neighbor pickup below
  the dummy threshold. Random noise consumes additional margin. There is no
  measured read responsivity. The neuron simulation still assumes zero pickup.
  This conditional calculation is neither an exposure limit nor evidence of
  compatibility with cells.

No integrated article, measured detector configuration or independent source
reference is available. The tests leave upstream source substitutions,
three-dimensional coverage, thermal and biological compatibility, autonomous
optical memory and continuous whole-brain operation unresolved.

## Reproduction

From Franklin Everything with the project environment active, run the following.

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.recovery23
python -m scripts.bci_duplex.camera23
python -m scripts.bci_duplex.preflight23
python -m scripts.bci_duplex.pickup23
python -m pytest -q tests/unit/test_bci_recovery23.py
```
