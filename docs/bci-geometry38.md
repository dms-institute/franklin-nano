# Circular patch audit 38

**Physical decision — hold.** The integrated simulation has used a circular
area for packing and a square array of spherical emitters for imaging. Of
256 centers, four lie outside the 2.19 µm radius. Twelve projected spheres
extend past the edge, including those four. These are surrogate optical
sample locations. They are not observations of fabricated components.

## Optical calculation

Franklin Nano now integrates a point-emitter image over a flat disk with
uniform reporter density. The disk uses 32 Gauss nodes in squared radius and
128 angular samples. The detector integral uses a 20 nm grid. The corresponding
16-node, 64-angle and 40 nm calculation differs by at most 0.000021 in
uniform collection fraction. The on-axis Gaussian mean is independently
checked against (1 − exp(−u))/u where u is radius squared divided by twice
the beam variance. Both collection models retain the microscope's freely
rotating dipole assumption. Fixed orientations and curved surfaces are untested.

The mean optical field factor on the intended site changes from 0.5061 to
0.4544 and on the neighboring site from 0.00124 to 0.00221. Consequently the
previous actuation result cannot establish performance on a circular patch.

The replay changes the optical mapping of the archived electronic targets.
It undoes the original two-channel image mixing and applies the planar mixing
matrix with the same drift. A centered Gaussian read profile weights emission
by local brightness and scales the prompt total by 0.89783. A separate control
keeps the original mean and uniform disk weighting. Treating the whole prompt
as proportional to read intensity also scales its small command-induced
component. The voltage records, event times, pickup and bleaching history stay
fixed. This is an optical sensitivity test only.

| Calibration and illumination | Rejected before decoding | Clean event trials | Clean flat controls |
| --- | ---: | ---: | ---: |
| Original, Gaussian disk | 122/128 | 5/64 | 1/64 |
| Disk matched, Gaussian disk | 0/128 | 58/64 | 64/64 |
| Original, uniform disk with original mean | 0/128 | 59/64 | 64/64 |

The first two rows share identical simulated counts, including detector noise
seeded by [380000, row index]. The new calibration changes expected mean read
and image mixing. The threshold, 5 µs assumed processing delay and ±10%
preamble tolerance remain fixed. Four of the six remaining failures are
close pairs. Each active waveform is reused at four phases. The 64 trials
do not represent 64 independent devices. The model calibration is not
measured. No upstream source monitor is used in this test.

## Material evidence

[Woodford et al., Table 1](https://escholarship.org/content/qt2m61c635/qt2m61c635.pdf#page=18)
reports a 49% response per 100 mV in voltage-clamped cells and a 0.13
fluorescence yield in a separate solution measurement for the methoxy dye.
Franklin uses that solution yield at rest and borrows an extinction coefficient
of 98,000 from the different VF2.1.Cl reporter described by
[Miller et al.](https://www.tsienlab.ucsd.edu/Publications/Miller%202012%20PNAS%20-%20Optically%20monitoring%20voltage%20through%20molecular%20wires.pdf#page=3).
These reports do not verify brightness, timing and contrast together on the
proposed article. The channel model declares engineering assumptions rather
than a calibrated material. There is no measured integrated geometry,
memory footprint, thermal response or detector capture in this report.

## Reproduce

From the Franklin root with the archived receiver inputs present, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.geometry38
python -m pytest -q tests/unit/test_bci_geometry38.py
(cd runs/bci_duplex && sha256sum -c geometry38.sha256)
```
