# Candidate 07 — reading passive molecular memory

A synthetic one-bit test isolates the first requirement of delayed XOR. A
balanced bit controls whether a 60 µs write pulse is present. After a 20 µs
gap, a separate 60 µs probe is always present. Only its integrated count
reaches the classifier. Every record starts bright and assumes perfect
retention in the gap. The midpoint threshold is fixed from the model means.
This test uses the earlier Candidate 05 optical allocation separately from
Candidate 06. No claim of an integrated or physically validated device follows.

## Data and assumptions

[Table 1 of the carboxylated diarylethene study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5132007/)
reports free dyes in buffer. Dyes 1 and 2 have respective off yields of
0.0012 and 0.0020 at 470 nm, peak molar extinction coefficients of 35,000
and 45,000 at 450 and 448 nm, and fluorescence yields of 0.48 and 0.57.
These yields per absorption exceed the earlier necessary threshold per
incident photon. The two denominators matter.

The model generously applies peak extinction at 470 nm, with 4,301 photons
per nonzero pulse and wavelength-independent collection. The actual reporter
peaks at 536 nm. No wavelength conversion, molecular attachment, reactivation,
fatigue or integration with the reporter is demonstrated. Each count includes
355.11 expected background electrons and 1.2 electrons RMS read noise.
The loading cases substitute hypothetical switch counts for reporter counts.
They do not use the same molecules twice.

## Model and results

A maximum single-center fraction p is the absorption cross section divided
by the assumed focus area λ²/(π NA²). For N centers the model shares
1 − exp(−Np) equally. A dark center stops emitting and its unused light is
lost. The aggregate simulator samples surviving centers, then the subset
that switches during probing and their truncated exponential switch times.
It was checked against the earlier independent-center simulation.

A single unit with 2,000 dye 2 centers intercepts 0.0704% of the incident
light in this model. Concentrating all 800,000 hypothetical centers into
one focus raises interception to 24.56%. This latter case is an optimistic
bound scenario, incompatible with the normal distributed tile geometry.
Even there, perfect access to the state gives an upper limit of 93.96%,
while the actual simulated observation gives 49.85%. The probe means differ
by only 0.000191 detected electrons. The same case with dye 1 gave 49.68%.

For a Poisson write of mean W and switching probability q, the expected
number of changed centers is at most Wq. A changed center removes at most
Rp times fluorescence yield times detection efficiency in expected detected
counts for probe photon number R. Couple the two histories through identical
unaffected centers. Each removed electron shifts the independent Poisson
background distribution by one, changing total variation by at most its
peak probability. The triangle inequality and equal-prior decision rule
therefore limit the accuracy to half plus half the expected missing counts
times that peak probability, capped at one. Extra independent read noise
cannot improve the bound. This argument assumes fixed independent absorption
and a single integrated count, without correlated quenching or optical gain.

For dye 2 the resulting loading-independent limit is 50.00095% at the
modeled detector. Even with perfect collection, zero background and the
reported off yield increased by one quoted uncertainty it is 50.43%.
Under this coupling a 90% result needs at least 37.79 electrons of mean
contrast, about 198,000 times the concentrated dye 2 result. This is
necessary only, and is not a prescription for raising illumination.

## Collective response control

As a separate thought experiment, any successful write switch dims a
specified fraction of the entire concentrated ensemble. The probe cannot
trigger that response. The simulations use eight seeds and 8,192 records
per seed. At 90% dimming, dye 2 reached 89.41% accuracy. Complete dimming
reached 90.85%. This control assumes a selective, nondestructive probe and
an unmeasured collective response. It does not validate either assumption.
[Collective quenching in other diarylethene particles](https://pmc.ncbi.nlm.nih.gov/articles/PMC6641326/)
was observed with percent-level conversion. That paper does not establish
whole-particle quenching from a single switch for these dyes.

## Reproduction

Use the saved photonic report. The output includes seed scores and hashes.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:. OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.bci_duplex.late_probe
.venv/bin/python -m pytest -q tests/unit/test_bci_late_probe.py tests/unit/test_bci_reuse.py tests/unit/test_nano_module_boundary.py
```
