# Candidate 10 — does the optical signal persist after the source stops?

**Result.** Delayed emission could support a short clocked read under
specified assumptions. No material or integrated particle has been shown
to meet them. Physical validation is false. This uses the separate 20%
light allocation from Candidate 05. Candidate 09 already uses the full
receiver budget. Their reported scores cannot be combined.

## Finite storage under a clocked input

Two hypothetical banks start empty, each with 800,000 independent storage
centers. The count is an assumption, additional to the existing reporters.
Each site receives about 1,434 tap photons per resting 10 µs bin modulated
by the [Candidate 08 profiles](bci-bench-results.md). A clock opens the
input for 0.8 ms around a known event window, with uniform event offsets
of −100 to +100 µs in 10 µs steps. It then completely blocks input through
the gap and 0.6 ms observation. There is no second probe. Only spontaneously
released photons after the gap reach the decoder. The shutter, independent
emission band and capture efficiency are unresolved design assumptions.
The model does not include continued illumination or temporal overlap.

For incident photons W in a bin, N centers and capture fraction f, set
u = Wf/N and d = bin duration / lifetime. Occupation moves exponentially
toward u/(u+d) with residual fraction exp(−u−d). Hits on full centers
are lost. Every center still excited after the gap can release at most one
photon. The assumed radiative yield is 60% and the nominal lifetime is
400 µs. The read model uses the prior detection fraction and image mixing
as proxies for an unknown emission spectrum. The screen uses independent
Poisson excitation and background, binomial decays, collection and routing,
and Gaussian electronic noise. The actual material, loading, quenching,
emission spectrum, efficiency, bleaching and spatial coupling are unknown.

## What changed when silence was allowed

In the [storage report](../runs/bci_duplex/storage.json) the first sweep
asks which of two sites was active, forcing one choice. At 25% capture it
recovered 99.91% after 20 µs but only 83.98% after 500 µs and 50.42% after
100 ms. Resetting the memory gave 49.66%. Keeping the same input and only
2,000 centers gave 52.11%. This forced-choice screen uses integrated
counts and assumes adequate dynamic range.

The four-way test also permits silence and paired activity. It samples
individual read bins, rejects clipping and splits the eight optical
profiles into four calibration and four held-out shapes. It fits thresholds
on 512 independent calibration records. A pass requires the exact one-sided
95% lower limit for joint recovery to be at least 95%, each silent-site
upper false-call limit at most 1%, and no clipping. Limits are per metric.
At 25% capture the midpoint decision passed 97.44% of 4,096 records but
failed the false-call limit. At 40% it passed 99.95% but failed the
false-call check when the two channel gains drifted by ±2%.

The revised decoder weights bins by the assumed exponential decay. Each
threshold is at least 2.8 calibration standard deviations above the silent
mean. A separate known pedestal over 4,096 bins per run estimates the
changed gain, assumed stable for that run. The report records the test
seed for each row. The pedestal uses the same seed with stream key 55.

| Capture assumption with ±2% gain change | Joint accuracy, three new runs of 4,096 | Worst upper false-call limit |
|---|---|---:|
| 25% | 96.41%, 96.31%, 97.63% | 0.89% |
| 40% | 99.95%, 99.93%, 99.90% | 0.31% |

The higher threshold trades some sensitivity for fewer false positives.
Neither decoder bridges the 100 ms tick used by Candidate 09. Short
afterglow cannot replace its electronic buffers.

## Scaling and communication

The [array simulation](../runs/bci_duplex/array_check.json) assembles
independently calibrated pairs with 40% capture and the corrected decoder.
After reading the flags, a digital receiver computes each site's XOR with
the next site in a ring. A global complement preserves XOR, so all site
flags are graded separately. No inter-pair spill, shared bandwidth
restriction or extra optical communication loss is modeled. Each pair
has its own detectors and calibration. Only the write light is scaled.
This is a receiver simulation, with no demonstrated interparticle link.

| Sites | Relative total write light | All flags correct out of 1,024 | All neighbor XORs correct |
|---:|---:|---:|---:|
| 2 | 1× | 1,023 | 1,023 |
| 8 | 4× | 1,021 | 1,021 |
| 32 | 16× | 1,013 | 1,013 |
| 8 | 1× | 13 | 14 |
| 32 | 1× | 0 | 0 |

## Separate bistable material screen

[Conour et al., preprint](https://arxiv.org/abs/2610.32032) report room
temperature hysteresis in nanocrystal films. The [paper, Fig. 3 and
preceding text](https://arxiv.org/pdf/2610.32032) reports an average
1.1 mW switch threshold for the indium host at 976 nm. Its 206 kW/cm²
threshold and 46 kW/cm² hysteresis width are film measurements. The
largest headline contrast belongs to another host.

Even with ideal energy conversion of the full Candidate 07 write into
976 nm light, the added power is 26.6 pW, about 2.4 × 10⁻⁸ of that
threshold. A midpoint bias cannot switch the scalar intensity model.
Just below threshold, the favorable 60 µs photon-count model gives a
50.27% upper bound for balanced bits. This follows by coupling Poisson
background counts and bounding total variation by the expected added
photons times the peak background probability. This applies only to
additive light in the same detected mode with no separate seed pathway.
It does not bound other avalanche mechanisms, imitate measured switching
dynamics or establish a threshold for an individual particle.

## Reproduction

Use the [Candidate 09 environment](bci-history.md) and run the following
from the repository root. Each report has a SHA-256 sidecar.

```sh
python -m scripts.bci_duplex.storage
python -m scripts.bci_duplex.array_check
```
