# Candidate 09 — a synthetic read, decide and respond loop

This simulation joins Franklin Bio reference events, Franklin Nano optical
detection, an external clocked optoelectronic reservoir and an independently
scored synthetic response. There is no instrument output. Physical validation
is false.

## What the controller knows

Each episode starts with six independent 100 ms records, each containing a
single simulated event at A or B. The existing full-brightness two-channel
reader searches each entire record. Only which site it called is passed to
the controller. A missing, duplicate or clipped input inhibits the response
and fails the episode. The scoring path alone sees the intended bits and
crossing times. All 64 six-bit histories occur 16 times in randomized order.
This tests fresh noise and waveform draws within a finite task family.
The classifier is trained on 4,096 random six-bit histories with ideal site
flags and independent noisy optical features. Training can cover the same
binary patterns as testing.

A fixed ring of 96 simulated nodes receives the same new signed site bit
through different input masks. Node j receives the noisy, centered detector
observation from node j−1 at the **previous** tick. Every node uses the
[Candidate 05 transfer and noise model](bci-photonic.md). A pair of
electronic buffers stores the ring state between updates. Only the final
96 readings reach a linear ridge readout. No digitized feedback decisions
are inserted inside the ring. A preliminary comparison of 16, 32, 64 and
96 nodes used schedule seed 90100 and controller seed 90200. I retained 96
for the gain and retention stresses. The mask seed stayed fixed at 91001.

The two output flags compare the most recent site bit to the bits two and
one ticks earlier using XOR. Both flags independently control the next
record, giving silence, A, B or both. A separate clock selects lead order
for pairs. Other readouts recover the bit two steps back and the parity
of the last three bits. A direct digital history buffer solves these same
small tasks exactly. No general intelligence or optical advantage follows.

The synthetic response uses the previous gain-indexed pair calibration.
The requested site now controls the trial generator explicitly. A blank
still includes an optical artifact. Joint success requires a valid input
sequence, correct command, intended simulated response sites, no clipping,
no silent-site calls, and each timestamp within 25 µs of the Bio crossing.
For pairs both the actual and observed signed gaps must be within 25 µs
of the 50 µs request and within 25 µs of each other. Input timing is scored
separately because the computation consumes only site identity.

## Results

The [report](../runs/bci_duplex/closed_loop.json) uses root seed 92001.
Schedule, input detector, lead order and output detector seeds are root
plus 1, 2, 3 and 4. The controller seed is root plus 10. Training uses
controller seed and its successor, shuffling adds 2, and optical test noise
adds 10 through 15 in the order recorded. The input decoder correctly
located 6,144 events. All 1,024 episodes selected the right command, the
independent tasks passed on every episode and 1,022 complete responses
passed. One of 256 pairs missed. The nominal run had zero unintended sites.
One-sided 95% lower limits were 99.39% for complete episodes and 98.16%
for pairs, conditional on the simulation.

| History control | Correct two-flag decisions out of 1,024 |
|---|---:|
| Ring | 1,024 |
| Reset each tick with retrained readout | 249 |
| Shuffle past bits, preserve current bit | 268 |
| Feedback retention 85% per tick | 1,024 |
| Drive gain +5% | 1,024 |
| Bias offset +0.25 V | 1,024 |
| Digital history buffer | 1,024 |

In a symmetric-channel replay, the plant swaps routing during episodes
341 through 681 (zero-indexed). Its permutation applies to both the actual
response and measured traces. The policy sees only the issued command and
the returned site calls. After two contradictory unambiguous single-site
returns it flips routing for the next episode. The first changes take
effect at episodes 344 and 684. An uncompensated replay passed 764/1,024.
Compensation passed 1,018/1,024, **including four wrong-site activations
among the six failures**. This fails a zero-unintended-response requirement.
The adaptation check in the JSON tests aggregate recovery only. There is
no claim of safe fault handling. This replay assumes symmetric sites and
cannot establish performance with asymmetric wiring, lost sensors or drift.

The modeled carrier costs 5.76 pJ per six-tick episode. Serializing 96
optical gates takes 0.96 ms per tick before electronics. Actual elapsed
time includes at least seven 100 ms records. Source, detector, electronic
state storage, control and driver power are unmeasured. The peak nominal
drive is 13.29 V in the static transfer model. The receiver is external,
and every episode and Bio waveform starts anew. No continuous physiological
trajectory or real-time operation was tested.

## Reproduction

Run from the Franklin checkout with the existing virtual environment.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1
python -m scripts.bci_duplex.closed_loop
python -m pytest -q tests/unit/test_bci_history.py
```

The run writes a JSON report and a SHA-256 sidecar under runs/bci_duplex.
The prior clock calibration and model source files are hashed in the report.

## Can the receiver check routing before returning a command?

A separate [dummy-load routing screen](../runs/bci_duplex/route_check.json)
uses two hypothetical monitor exposures and tests 65,536 random two-port
permutations per condition. Each pilot is observed on both outputs. The
detector must see two distinct winning ports, adequate signal, adequate
separation and no clipping. Pilot brightness is borrowed from the existing
leakage model as a scale assumption. The extra taps, isolated test load and
their calibrated relationship to the output path do not yet exist.

The model accepted all stable routes without a wrong mapping. It rejected
all dim, blocked, shorted and saturated controls. With a 1% probability of
a switch *after* the pilot, it missed 637 swaps. A swap entirely beyond
the taps fooled it on every trial. This separate receiver diagnostic does
not change the joint scores or close the response fault. Reproduce with
`python -m scripts.bci_duplex.route_check`.
