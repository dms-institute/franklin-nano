# Candidate 20 • Can timing or light allocation rescue the single-particle design?

**Hold integrated physical testing.** The answer is no for the current
two-state delayed channel and 95% correct-per-attempt target. Even with
time-varying storage allocation and all available time assigned to the late
read, expected accuracy is bounded above by 93%. This is an exclusion result
for a model. It makes no claim that a device attains the ceiling.

The [machine-readable report](../runs/bci_duplex/envelope20.json) checks
the [Candidate 19](bci-memory19.md) input hashes and reproduces its fixed
operating point of 65.05% mean upper accuracy across 7,056 profile pairs.
The new checks cover continuous ranges. They are deliberately more generous
to the receiver. They apply to fresh uniform bits with no information about
the new message encoded in the initial state, clock or prior schedule.

## Scope and results

The two input slots last 800 µs each. Each of two sites has one 200 nm
unit with 2,000 hypothetical independent storage centers. The event waveform
is between 1 and 1.518 times the rest waveform. The largest held-out factor
is 1.517019. Each center receives at most 0.72 expected rest pump events
during the first write, even granting the full photon budget and perfect
capture. Franklin's proxy gives 0.716822. Emission yield times collection
is at most 0.074 in the nominal cases. The proxy gives 0.073841.

| Scenario | Maximum read | Upper bound on correct attempts |
|---|---:|---:|
| Fixed split, same rest pump in both writes | 1 ms | 70% |
| Fixed split, all serial slack reclaimed | 1.88 ms | 74.5% |
| Fixed split, perfect collection at 60% radiative yield | 1 ms | 94.4% |
| Input-independent time-varying split | 1 ms | 89% |
| Time-varying split, all serial slack reclaimed | 1.88 ms | 93% |
| Time-varying split, perfect radiative yield at modeled collection | 1 ms | 94.9% |

Each number is a conservative upper bound, rounded up. The extended
case adds 840 µs of unallocated time and two 20 µs gaps to the original
1 ms. This consumes every spare interval in the [serial schedule](bci-continuous17.md).
A realizable reader would also need time for switching and synchronization.
The ideal yield and collection rows each change one assumption in isolation.

A decoder can decline ambiguous records. Counting withheld requests against
coverage means even an optimal forced choice cannot perform worse in
expectation than that selective rule. These bounds concern expected
performance, not a deterministic cap on the accuracy of a finite sample.

## Material evidence

[Woodford et al., Table 1](https://escholarship.org/content/qt2m61c635/qt2m61c635.pdf#page=18)
report 522 nm absorption, 536 nm emission, a solution fluorescence quantum
yield of 0.13 and a separate voltage-response measurement for VF2.1(OMe).Cl.
The Franklin proxy borrows absorption strength and lifetime from a different
dye, VF2.1.Cl. The [brightness calculation](../modules/nano/franklin_nano/simulation/optical_link/duplex.py)
and cached Bio contrast profiles are model inputs. Those measurements do
not specify an integrated delayed storage bank.

For comparison, put each reported lifetime into a single-exponential
decay law. The fraction released during a 1 ms gate after 20 µs is
exp(−20 µs/τ) × (1 − exp(−1 ms/τ)). At the Candidate 19 fixed point,
substitute only that lifetime and grant perfect radiative yield and
collection. Keep the original storage and capture assumptions.

| Published aqueous example | Reported lifetime | Fraction released in gate | Mean accuracy ceiling in proxy |
|---|---:|---:|---:|
| [M-CDs](https://pubs.acs.org/doi/abs/10.1021/acs.chemmater.9b02176) | 664 ms | 0.1505% | 55.46% |
| [Silica-confined carbon nanodots](https://www.sciencedirect.com/science/article/pii/S1748013220300694) | 1.86 s | 0.0537% | 53.27% |

These are sensitivity checks using published abstract values. The articles
do not provide these parity scores. A reported effective lifetime may
represent multiple decay components. M-CDs were reported at 468 nm
excitation. Absorption of the 536 nm reporter signal, transfer efficiency,
site count and a coupled decay curve remain unverified for both examples.
The reported quantum yields were not substituted for conditional release
probabilities. No measured calibration was promoted from these comparisons.

## Why the bound covers the whole parameter range

The [verifier](../modules/nano/franklin_nano/simulation/optical_link/storage_envelope.py)
grants both input shapes, the second address, initial center states and
the source of each late photon. Inferring parity reduces to inferring
the first address. After the writes, the conditional time of a detection
contains no additional bit information for the assumed exponential release.

Let h be the duration of a write divided by lifetime, a the integrated
rest pump per center, and m = 1.518. The probability of filling an empty
center under constant illumination is

    F(a,h) = a (1 − exp(−a−h)) / (a+h)

with zero at a = h = 0. The first-write difference is at most
D(a,h) = F(ma,h) − F(a,h). An initially occupied center reduces this
difference because the carry factor drops with increasing pump.
The same bound applies to a weaker event at any point of the write.

One can represent a center by independent Poisson pump and decay clocks.
A pump sets it to occupied and a decay sets it to empty. Redundant events
have no effect. Let T be the time since the final decay clock, capped at
one write duration, in units of that duration. Then F is the expectation
of 1 − exp(−aT). The difference exp(−aT) − exp(−maT) increases in aT
throughout this domain because aT ≤ 0.72 < log(m)/(m−1). Thus D increases
with a and decreases with h. This justifies bounding D at a rectangle corner.

### Equal rest illumination in both writes

Let b₀ be the chance of late detection from an occupied center immediately
after write two, r the dark survival between writes, and q and q+d the two
detection probabilities. The baseline is bounded below by
q ≥ b₀ r F(2a,2h). The difference is bounded above by
d ≤ b₀ r exp(−a−h) D(a,h). A second event can only raise the baseline
and attenuate the first-write difference. Set u = F(2a,2h),
x = exp(−a−h) D(a,h) and b = η (1 − exp(−gh)) where g is maximum
read duration divided by write duration and η bounds yield times collection.
Then b₀ ≤ b and 1−q−d ≥ 1−b.

### Input-independent time-varying allocation

Reveal the last decay clock during the first write. Conditional on that
clock, a is the remaining integrated baseline dose, still between zero
and 0.72. A surviving initially occupied center carries no first-bit
information if there was no decay. Otherwise u = F(a,0) and x = D(a,0)
bound the occupancy and its increment. Also reveal whether a pump occurred
during the second write, whose input is known. Any such pump erases
dependence on the first bit. If there was none, the state must survive
the entire second write. Use b = η exp(−h) (1 − exp(−gh)). The revealed
variables have the same distribution under both hypotheses. The uniform
conditional bound therefore applies after averaging. This includes a
different allocation in each write, but excludes feedback carrying the
first bit outside the modeled storage.

### Accuracy and numerical checks

For R(v,w) = (√(v+w) − √v)², R decreases with v and increases with w.
The squared Hellinger distance between the Bernoulli observations is at most

    H² ≤ [ b R(u,x) + R(1−b,bx) ] / 2

using homogeneity in the first term. Product affinity across the two
sites is at least (1−H²) raised to 4,000. The resulting accuracy ceiling is

    (1 + √(1 − (1−H²)^8000)) / 2.

For h ≥ 24, a first-write difference survives with probability at most
exp(−24) per center. The union bound gives accuracy at most
0.5 + 2,000 exp(−24). For the remaining domain, recursively split the
longer axis of each closed rectangle until its upper endpoint passes the
requested bound. Outward-rounded integer arithmetic uses a scale of 10²⁰.
Exponential bounds use alternating Taylor sums through orders 17 and 18
after dividing the argument by 256, followed by eight squarings. Integer
square roots and powers round in the conservative direction. Incomplete
coverage returns no certified bound. The tests check high-precision
exponentials, independent population calculations, budget exhaustion,
parameter rejection and agreement with the archived operating point.

## Reproduction

From the matching Franklin checkout with its environment active,

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1
python -m scripts.bci_duplex.envelope20
python -m pytest -q tests/unit/test_bci_envelope20.py
```

The report is deterministic. The randomized regression check uses seed
200001. The fixture has 24 uncertain, 12 specified and 10 literature
parameters with zero measured entries. There is no experimental evidence
of a complete device. A materially different storage mechanism, a
separate prompt path or a different photon budget needs its own analysis.
This result does not cover cooperative reservoirs, multiple particles,
a general BCI, physical actuation or delivery. The earlier electrical
faults and missing integration evidence remain open.
