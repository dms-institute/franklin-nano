# Candidate 28 • Does waiting one frame improve voltage readout?

**Hold integrated physical testing.** With synchronized clocks the new rolling
receiver detected all 111 simulated crossings with no extra calls when it
required two separate 50 µs windows for confirmation. The median delay was
94.8 µs. Only 10 of 111 arrived within 50 µs. Updating an estimate every
10 µs does not establish 10 µs resolution.

The [results](../runs/bci_duplex/phase28.json) include 378 fixed-window and
432 rolling-window scores on the same 54 [dispatch cases](bci-overlap24.md).
The cases reuse three seeds, signed pickup levels and controls. They are
neither independent biological trials nor 810 distinct experiments. The
111 crossings include responses after actual modeled dispatches. Commands
already suppressed by the prior interlock do not become missed detections.

## Fixed windows

The detector integrates the displaced two-site signal over 10 µs exposures.
An exposure starting 2.5 µs into a bin collects 75% of that bin and 25% of the
next. The simulation continues illumination and membrane dynamics one bin
past the scored interval. Before the first bin the signal is dark. Background
is present throughout. Photon counting, clipping and read noise follow
integration. The receiver sums five complete exposures, removes background
and uses a fixed optical calibration and the known integrated beam pattern.
No command or voltage truth enters that estimate. This avoids the unstable
exact inverse in [Candidate 27](bci-shutter27.md) by estimating a weighted
mean over a shifted interval. It cannot reconstruct arbitrary original bins.

For each offset the two receivers share raw frames. The first uses the latest
five exposures finished by the nominal deadline. The second waits for the
next frame. Both compare against the original unshifted voltage averages.
Across the seven settings the mean of the per-case RMS errors was 9.30–9.44 mV.
No frames clipped. The aligned replay reproduced every earlier displaced
voltage error and crossing call. Waiting one frame gave no consistent advantage.

## Rolling windows

Every 10 µs the receiver updates a five-frame estimate. It confirms a crossing
with two estimates at or above zero and rearms with two below −40 mV.
The timestamps are the actual ends of the confirming exposures with zero
additional processing latency. A call can match one earlier
crossing on the same side within one 7.64 ms dispatch period. Earlier
calls count as unmatched even if close to a crossing.

| Clock offset | Confirmation separation | Matched | Within 50 µs | Unmatched calls | Median delay |
|---|---|---|---|---|---|
| 0 µs | 10 µs | 103/111 | 48 | 8 | 56.4 µs |
| 0 µs | 50 µs | 111/111 | 10 | 0 | 94.8 µs |
| 2.5 µs | 10 µs | 107/111 | 54 | 4 | 49.6 µs |
| 2.5 µs | 50 µs | 111/111 | 5 | 0 | 85.6 µs |
| 5 µs | 10 µs | 103/111 | 36 | 8 | 57.2 µs |
| 5 µs | 50 µs | 111/111 | 12 | 0 | 92.7 µs |
| 7.5 µs | 10 µs | 101/111 | 31 | 13 | 60.7 µs |
| 7.5 µs | 50 µs | 111/111 | 12 | 0 | 99.6 µs |

The 10 µs separation shares four of five exposures. A median below 50 µs in
one setting excludes missed crossings. The separate-window rule is the more
reliable choice in this replay. Neither rule meets a 50 µs deadline for every
crossing. Sampling cadence and detection latency are different requirements.

The receiver assumes a hypothetical fast detector, known fixed offset and
correct beam identities. It does not verify pulse order or operate the
feedback loop. The proposed 500 µs camera still fails the pulse-order test.
The [preflight](bci-recovery23.md) and [calibration](bci-precision26.md)
limitations remain. No measured stack, volume-scale coverage, autonomous
reservoir, or compatibility with living systems is established.

Run from Franklin Everything in the project environment.

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.phase28
python -m pytest -q tests/unit/test_bci_phase28.py
```
