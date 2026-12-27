# Candidate 24 • Does the read light affect the actuator?

**Integrated physical testing remains on hold.** The [replay](../runs/bci_duplex/overlap24.json)
now propagates currents from both beams into the same actuator model. Its most
important unknown is the signed current per watt that the actual actuator
produces at the 522 nm read wavelength. No measured value or integrated
article is available.

## Conditional simulation results

The replay uses [Candidate 23](bci-recovery23.md)'s delayed five-request sequence
and continuous patterned illumination. Three seeds, nine assumed read responses
and two command states give 54 cases. The ± values bracket both current
polarities. They are sensitivity tests derived from the earlier deterministic
headroom and equal-current calculations. They are not material measurements.

- All 21 commanded runs through approximately ±0.002 A/W gave five correct
  virtual responses each. Three seeds do not establish reliability or a limit.
- At ±0.02857 A/W, read and command light have the same modeled peak current
  magnitude. All six commanded runs tripped the dummy interlock on the first
  request and suppressed every later request. The first pulse had already
  been sent. With positive pickup the first spike came after its assigned
  response window. With negative pickup it was inside the window.
- All 27 read-only controls produced zero virtual spikes. The strongest
  read-only cases still generated electrical alarms. This is a model of an
  inert detector, with no independent hardware protection verified.

Franklin Nano now integrates the exponential current exactly within each
constant-power bin, including the previous capacitor state. Franklin Bio
uses the same rate equations as its existing isolated-membrane solver with
two RK4 substeps per 10 µs exposure. Halving the step changed the bin-start
voltage by at most 4.96 µV in this sweep. At zero pickup all modeled spike
times agreed with the earlier adaptive solution to within 1 µs. The receiver
uses the same illumination sequence as the electrical calculation. Its
estimates are still sampled every 50 µs. The recording includes 40 µs of
padding to finish both the modulation pairs and the five-bin readout.

This replay starts with known requests. It assumes correct upstream routing,
linear superposition, a single time constant, fixed geometry and no thermal
feedback. It does not establish complete autonomous operation, source identity,
whole-brain coverage, or compatibility with living tissue.

## Inert capture analysis

The [calibration rehearsal](../runs/bci_duplex/read_calibration24.json) tests
whether a dataset could resolve the missing read response. At the simulated
half-limit, increasing charge noise tenfold made the 95% interval extend
outside the conditional limit. That interval describes independent block
variation only. It omits power calibration error, time constant uncertainty,
model error and systematic drift.

The offline analyzer accepts numeric NPZ data, with B independent blocks and
K bins per block, both at least four. Each block begins at dark equilibrium.
The four matched channels must be in this order.

1. Article with read illumination only
2. Article in darkness
3. Blank with the same illumination
4. Blank in darkness

| Field | Shape | Meaning |
|---|---|---|
| period_s | scalar | Positive sample period in seconds |
| block_id | B | Consecutive integers from zero |
| read_power_w | B × K | Independent optical power at the actuator, watts |
| charge_c | B × 4 × K | Signed charge integrated in each bin, coulombs |
| invalid | B × 4 × K | Boolean flags for lost, clipped or invalid measurements |
| timing_error_s | B × 4 × K | Signed clock error, seconds |

Retain the independent power calibration, raw traces, article identity and
timing records for review. The analyzer subtracts both dark traces and the
blank response and fits the signed gain with a per-block intercept using
the assumed time constant. The charge screen retains steady offsets. The [updated calibration screen](bci-heat25.md) checks individual blocks, timing and residuals. A small fitted gain alone cannot qualify a fixture.
Inspect residuals and verify the device time constant independently.

## Reproduction

From the Franklin Everything root in its project environment, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.overlap24
python -m scripts.bci_duplex.read_calibration24
python -m pytest -q tests/unit/test_bci_overlap24.py
```

For an existing inert measurement file use
`python -m scripts.bci_duplex.read_calibration24 --capture capture.npz`.
No driver or physical actuation is included.
