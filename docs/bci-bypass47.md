# Candidate 47 · direct sensing with optional memory bypass

Use the direct optical receiver as the reference for future integrated simulations.
Keep Candidate 39 as the comparison for reservoir experiments. The change affects
the optical split and receiver gain only. It retains the recorded Franklin Bio
responses and makes no claim about improving stimulation. Physical testing is on hold.

## Two paths for the same input

Candidate 39 diverts 20% of the emission to an assumed optical memory bank.
The bypass directs all emission to sensing. It assumes lossless redirection
and gives 1/0.8 = 1.25 times the direct signal. Recompute the receiver mixing
matrix at this gain. Leave background, command leakage, read noise, threshold,
clock and external illumination fixed. The bypass has no local reservoir.
This simulation assigns no switching hardware or physical routing.

For each archived noise draw, use the original direct counts plus an independent
Poisson draw for the recovered signal. Share the blank calibration and read noise.
Reject saturation before read noise. The original arm reproduced all 328 archived
call records and the timing scores from audit 42. The largest raw count in the
bypass was 1,845 electrons against the assumed 5,000 electron well.

## Decision evidence

| Synthetic endpoint | 20% memory | Direct |
|---|---:|---:|
| Integrated trials meeting the original 50 µs causal screen | 152/160 | 153/160 |
| Integrated estimated event times within 25 µs | 236/240 | 236/240 |
| Exact pairs with pickup, estimated timestamps | 691/800 | 718/800 |
| Exact pairs with pickup, reported call times | 305/800 | 331/800 |
| Exact pairs without pickup, estimated timestamps | 363/400 | 376/400 |

The direct path gained four integrated trials and lost three. In the exact
pair challenge it gained 46 and lost 19 during pickup. Both arms recorded
zero false events over 240 simulated group-seconds each. The arms share
noise and source records. Repeated draws are not independent devices.

The exact pair test uses ten source records with a delayed copy at 50 µs,
5 µm modeled group spacing and fixed voltage during injected optical pickup.
The integrated replay preserves the original response timings. Neither test
demonstrates simultaneous physical recording and stimulation. The frame
estimate subtracts 20 µs from exposure end. The call clock includes 5 µs
modeled processing. Faster delivery remains unresolved.

A future reservoir must show value beyond the direct receiver on unseen
waveforms while accounting for optical loss, area, heat and readout costs.
The physical reporter count, material compatibility, device layout and
measured calibration remain unknown.

Run from Franklin with Nano and Bio available.

```sh
python -m scripts.bci_duplex.bypass47
python -m pytest -q tests/unit/test_bci_bypass47.py
(cd runs/bci_duplex && sha256sum -c bypass47.sha256)
```
