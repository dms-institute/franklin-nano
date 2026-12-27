# Per-copy illumination and two-site readout

**Physical testing remains on hold.** All 60 simulated crossings occurred
49.76–55.85 µs later than in the earlier mean-field model. This is a
difference between models, not a measured device delay. It is comparable
to the 50 µs timing target. An experiment would need an independent
voltage reference to determine which prediction, if either, is accurate.

## What changed

The [actuation replay](../runs/bci_duplex/local63.json) recovers the
two incident command beams, integrates their Gaussian profiles over each
of 250 circular projections per site and checks that the site averages
reproduce the archived drive. The addressed copies receive between 19.2%
and 99.2% of the beam peak. The model distributes the read field with
the same Gaussian profile while preserving the previous mean read power.

[Franklin Nano](../modules/nano/franklin_nano/simulation/optical_link/copy_response.py)
solves the channel opening equation at each copy before summing the
expected conductances. Franklin Bio receives the resulting two conductance
traces. The 41 command cases retained the intended responses. The maximum
difference in crossing time between two and four solver steps per exposure
was 0.00843 µs. This checks numerical convergence only.

The [receiver replay](../runs/bci_duplex/readout64.json) resolves local
excitation, bleaching and collection before adding detector counts.
The same receiver calibration, pulse schedule, 20% storage diversion,
camera offsets and random seed scheme are used as in the
[previous replay](bci-repeat61.md). The maximum absolute change in
collection probability across the two integration grids was 0.000538.
The decoder is scored against the newly calculated crossings.

Of 1,920 events, 1,804 met the 25 µs deadline, 45 were early and 71 late.
Both stimulation and decoding passed in 1,196 of 1,312 records. There
were zero false calls in 1,312 constant-voltage controls. RMS voltage
error after calibration was 4.13 mV. Repeated camera phases and noise
draws reuse the same underlying 60 events.

## Limits

Each site still has a single shared voltage. Channel occupancy is an
expected fraction, without the random switching of individual channels.
The projected disks have no independently verified physical assembly.
Emission within each disk is uniform, and the assumed material constants
and optical alignment have no instrument calibration. The two known
positions cannot establish unknown-position localization or whole-brain
coverage. The [article review](bci-preflight44.md) still lacks identified
articles, an assembly drawing, a parts list, a fixture calibration and
a test plan tied to a revision.

## Reproduce in Franklin Everything

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.local63
python -m scripts.bci_duplex.readout64
(cd runs/bci_duplex && sha256sum -c local63.sha256 readout64.sha256)
python -m pytest -q tests/unit/test_bci_local63.py tests/unit/test_bci_readout64.py
```
