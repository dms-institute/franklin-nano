# Candidate 25 • Heat from simultaneous reading and commands

**Hold integrated physical testing.** The [thermal replay](../runs/bci_duplex/heat25.json)
covers the two stationary arrays in the [Candidate 24 simulation](bci-overlap24.md).
The calculation is conditional on a water fixture. It cannot establish a safe
exposure or a temperature in brain tissue.

## What was replayed

Franklin Nano loads the 54 signed-response and control cases, regenerates the
same seeded 10 µs illumination pairs, and applies only the commands actually
sent. The simulation includes all idle intervals and 40 µs of final padding.
Both read and command light have Gaussian spatial profiles evaluated at
512 particle centers. The model converts all power intercepted by each
projected particle disk to heat, including the inactive area. This is a
geometric scenario. The absorption cross section of the article is unknown.

The first 68.8 ms trace contains 40.70 nJ incident in the modeled beams.
The particles intercept 19.65 nJ from reading and 0.82 nJ from five
commands. Reading continues after an electrical shutdown. The [time series](../runs/bci_duplex/heat25.csv)
contains the first run's illumination flags and temperature rises at four
probes. It is a simulation export.

## Numerical checks

For a step in absorbed power P at distance r and elapsed time t the model
uses P erfc(r / √(4αt)) / (4πkr). Here k and the volumetric heat capacity
come from the existing Franklin water model, and α is their ratio. Self
heating is evaluated at one particle radius. Differences of that step
response give the causal convolution kernel. The medium starts at uniform
temperature and extends to infinity.

Across all 54 runs, the highest sampled rise at the two inner and two corner
probes was **0.05024 K**. Sampling every 5 µs gave the same sampled maximum
as every 10 µs. For each particle the larger power from either read direction
was added to the larger power from either command direction, continuously.
The resulting steady solution bounds the modeled rises at all 512 evaluated
locations by **0.06244 K** because the diffusion response is nonnegative.
This bound excludes other heat sources. The modeled lowest reporter survival
fraction was 0.9999765 over the short recording, using the unmeasured
bleaching coefficient. No long-duration reliability is inferred.

The model does not include absolute routing or pilot power, absorption in
the surrounding medium, interfaces, aggregation, material-dependent thermal
resistance, through-volume propagation, or temperature feedback into the
electronics and neurons. Detector counts alone cannot determine all of those
energy inputs. The power from routing remains explicitly unknown.

## Scoring corrections

The electrical replay now scores actual dispatches. It retains spikes before
and after the scoring windows and during inhibited slots. The revised optical
test shifts the detector image by the fixture's assumed 20 nm while retaining
the original inverse calibration. The largest absolute change in voltage
RMS error was 0.31 mV. This checks one static displacement only.

The read calibration analyzer separately reports the mean interval,
individual block excursions, clock compatibility and peak residual charge
over five consecutive bins. Its conservative review screen requires all
four checks. None of the six synthetic rehearsals cleared it. The residual
check compares the largest observed mismodeling plus noise against the
remaining deterministic charge margin. It is sensitive to record length.
A failing result alone cannot identify the physical cause.

## Reproduce

From Franklin Everything in its project environment, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.overlap24
python -m scripts.bci_duplex.read_calibration24
python -m scripts.bci_duplex.heat25
python -m pytest -q tests/unit/test_bci_heat25.py tests/unit/test_bci_overlap24.py
```

The [physical preflight](../runs/bci_duplex/preflight23.json) still lacks the
integrated article, material and electrical measurements, suitable detector
timing, and independent capture evidence. The two-site exercise does not
establish full-volume operation or 50 µs feedback.
