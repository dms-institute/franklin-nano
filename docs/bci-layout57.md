# Identical copies and two-camera readout

**Physical review remains on hold.** This is a two-site numerical comparison.
The [coordinates](../runs/bci_duplex/layout57.csv) describe projected
circles. They do not specify an assembly or show that a 200 nm device
can implement the functions.

## What changed

The [inventory](bci-inventory45.md) has two conflicting reporter counts.
This branch preserves the 512,000 implied by emitted light. The inherited
800,000 packing count remains unresolved. Dividing 4,000 stimulation
channels among 256 identical copies would require fractional channels.
The nearest common divisor to 256 is 250, giving 2,048 reporters and
16 channels per copy. Their assigned footprints use 27.1% of each
projected circle. Support, routing, optical storage and insulation have
no verified area allocation.

A centered 16 by 16 square at 220 nm pitch extends 243 nm beyond the
circular site. The [alternative layout](../runs/bci_duplex/layout57.json)
uses antipodal pairs from a triangular grid. Scaling this fixed pattern
until the edge margin equals half the nearest surface gap gives 249.96 nm
pitch and 24.98 nm radial clearance. This bound covers center displacement
at fixed size only. Other arrangements could give different margins.

Franklin Nano integrated the Gaussian command over each copy. Relative
to the continuous disk, the addressed mean increased 6.97% and the adjacent
mean fell 18.06%. Franklin Bio replayed 82 traces with the previous mean
read illumination. All 60 events shifted more than 25 µs. Multiplying the
command field by the old addressed mean divided by the new one preserved
event counts and reduced the largest shift to 2.34 µs. This is a
model-to-model comparison on the same catalog.

## What the cameras recovered

The [receiver replay](../runs/bci_duplex/discrete58.json) uses the adjusted
field, recomputed voltages, emission and bleaching, discrete source
collection, noisy cameras and the archived timing filter. The model uses
85% transmission per view, no diversion to storage, 310 nm registration
offset and 2.5 µs clock skew. The two sites are 5 µm apart. The decoder
knows their positions. It does not infer unknown positions.

Across the two extreme command gains and quiet control, four frame phases
and eight noise repetitions produced 544 records. The decoder called 731
of 768 events within 25 µs after the simulated crossing. It called 15
early and 22 late with no extra calls. The voltage error was 3.64 mV RMS
over 1,739,712 port samples, including quiet periods. The
[example waveforms](../runs/bci_duplex/discrete58.csv) retain the first
phase and repetition for every included case. Each row compares the raw
voltage estimate with the average of the two simulated exposure voltages.
The timestamp marks the later frame end. The partial first frame is omitted.

All copies within each site share a voltage and mean excitation history.
Individual channel fluctuations, independent motion, fabrication variation,
storage operation during readout and whole-brain propagation remain outside
this replay. A known two-site spacing cannot establish whole-brain resolution.
The [bench review](bci-raw56.md) still needs independently documented
articles, calibrated recordings and a test plan.

## Reproduce in Franklin Everything

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.layout57
python -m scripts.bci_duplex.discrete58
(cd runs/bci_duplex && sha256sum -c layout57.sha256 discrete58.sha256)
python -m pytest -q tests/unit/test_bci_layout57.py tests/unit/test_bci_discrete58.py
```
