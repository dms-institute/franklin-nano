# Independent channel switching

**Physical review remains on hold.** In the [channel trials](../runs/bci_duplex/noise65.json),
10 of 80 commanded pairs failed the spacing check. Every pair arrived
in the requested order. Four intervals were shorter than 25 µs and six
exceeded 75 µs. The full range was 17.18 to 82.46 µs. The target was 50 µs.

## What Franklin computes

The [Nano solver](../modules/nano/franklin_nano/simulation/optical_link/channel_noise.py)
samples the next opening or closing time for each of 16 modeled channels on
each of 250 copies per site. Every channel starts closed. Each uses its
copy's local exposure, with independent exponentially distributed waiting
times at the existing two-state model rates. The count of open channels
determines the shared membrane conductance on each of two virtual neurons.

The [trial generator](../scripts/bci_duplex/noise65.py) saves open counts
and voltages in [a numerical archive](../runs/bci_duplex/noise65.npz).
Sampling the same paths on two integration grids gave identical event
counts and a maximum difference of 0.116 µs between corresponding crossings.
This measures numerical sensitivity only. The material rates and channel
independence have no physical calibration.

## How to count the results

Eight independent channel histories per command gave 328 trials across
41 conditions. The requested response occurred in 318 trials, including
all eight quiet controls. Across the 480 spikes, the median absolute time
shift from the deterministic model was 7.79 µs and 11 shifts exceeded
25 µs. A difference from the expected time of one spike and an error in
the interval between two spikes are different quantities.

The [receiver replay](../runs/bci_duplex/switch66.json) used four camera
phases for each history with frozen calibration. These repetitions share
the same neuron trajectory. They produce 1,312 records, not 1,312
independent actuation trials.

* The receiver called 1,814 of 1,920 events within 25 µs of their actual
  simulated crossing. It called 39 early and 67 late.
* Both the response and the decoder passed for 1,173 of 1,312 records.
  Of 320 paired-command records, 254 passed both checks.
* The 1,312 constant-voltage controls produced no false calls. RMS voltage
  error on simulated responses was 4.13 mV after calibration.
* If one port produces multiple spikes in this single-event test, Franklin
  retains that record as failed, with unscored events counted separately.

These tests still use two known sites, shared voltage within each site,
fixed optical geometry and assumed material parameters. They cannot
verify a buildable 200 nm assembly or replace measurements. The
[article dossier](bci-preflight44.md) remains empty.

## Reproduce from Franklin Everything

Run with the project environment active.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.noise65
(cd runs/bci_duplex && sha256sum noise65.npz > noise65.npz.sha256)
python -m scripts.bci_duplex.readout64 --stochastic
python -m scripts.bci_duplex.readout64
(cd runs/bci_duplex && sha256sum -c noise65.sha256 noise65.npz.sha256 switch66.sha256 readout64.sha256)
python -m pytest -q tests/unit/test_bci_noise65.py tests/unit/test_bci_readout64.py
```
