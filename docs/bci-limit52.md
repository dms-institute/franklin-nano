# Can a receiver meet the 25 µs delivery window?

**Decision: keep the integrated bench hold.** With the direct optical model
and the timing uncertainty challenge defined below, a receiver has at most
88.97% first-call success on average. Even instantaneous processing gives
an upper bound of 89.76%. Both bounds are rounded up. Further threshold
tuning alone cannot meet 90% on this challenge. The provisional event
screen and the stricter first-call task have different definitions.

## Scope

This is a new synthetic stress test. For each outer-gain single-event
record and each of four clock phases, give the observer the gain, waveform,
site, command, phase and ten equally probable arrival hypotheses. Delay the
voltage samples by multiples of 25.1 µs using linear interpolation and label
each hypothesis with the corresponding shifted reference time. Recompute
the direct optical means with command pickup and bleaching held on their
original clock. Each observation consists of independent Poisson counts
from both ports. The observer gets perfect calibration and no read noise.
Only completed frames available by the deadline count. Additional side
information about the actual arrival would change this problem.

The shifted inputs are constructed signals. Franklin Bio did not generate
ten distinct responses to the same command. The bound concerns the first
call on the reference port between arrival and 25 µs later. It does not
constrain a retrospective estimate, an observer with known event times,
or performance on a different arrival distribution. It does not estimate
the physical device's accuracy. No physical article, assembly records,
measured response or calibrated timestamps were added.

## Why the bound applies

At the deadline for arrival i, classify an adjacent pair by whether the
first call has already occurred. Under i a missing call by then is late.
Under i+1 a call by then is early. Their error probabilities sum to at
least the overlap of the two prefix distributions. For an interior arrival
the early and late failures used by adjacent comparisons are disjoint.
Summing the nine overlaps and dividing by ten therefore lower-bounds the
failure probability. Using both ports and granting the observer the
hypothesis pair can only help classification.

For Poisson means a and b, the normalized geometric mean of the two laws
is Poisson with means m = sqrt(ab). Its normalizer is
H = exp(−sum((sqrt(a) − sqrt(b))²)/2). With L the log likelihood ratio,
overlap equals H times the expectation of exp(−|L|/2) under this middle
law. Jensen's inequality gives the first lower bound in the implementation.

For the second bound let d = log(a/b), μ = E[L], V = sum(m d²) and
C = sum(m |d|³)/6. The Fourier integral for the expectation has integrand
Re E[exp(itL)] / (π(t² + 1/4)) on the positive half-line. The characteristic
function has modulus at least exp(−Vt²/2) and phase magnitude bounded by
|μ|t + Ct³. Up to the chosen stop where this bound remains at most sqrt(2),
use cos(x) ≥ 1 − x²/2. Integrating the Gaussian alone gives
exp(V/8) erfc(sqrt(V/8)). Subtract a conservative phase allowance by
integrating the squared phase bound against the Gaussian with denominator
πt² over the full positive half-line. This doubles the needed allowance.
Also subtract the Gaussian tail and a bound on the true tail. Until
π/max|d| the modulus is at most exp(−2Vt²/π²), and afterwards at most one.
The code uses the better available overlap bound. Computation uses ordinary
floating point. Tests compare scalar examples with direct Poisson summation,
identical hypotheses with chance performance and late observations with a
prefix that cannot see them.

## Reproduce

From Franklin with Nano and Bio available run

```sh
python -m scripts.bci_duplex.limit52
python -m pytest -q tests/unit/test_bci_limit52.py
(cd runs/bci_duplex && sha256sum -c limit52.sha256)
```

See the [noise study](bci-optics49.md) for observed simulation scores and
the [bench review](bci-preflight44.md) for outstanding physical evidence.
