# Candidate 39 model inventory

**Hold assembly release.** This is a reconciliation of two simulation inputs. No physical component count has been verified. Use the optical equivalent for reproducing Candidate 39. Keep the older packing assumption separate until there is an identified article.

The legacy packing code counts 800,000 reporters per site. The optical source instead uses 256 numerical units times 2,000 reporters. Dividing emitted photons per bin by absorption rate, exposure time and resting yield independently recovers 512,000 equivalent reporters from the same model. The 288,000 difference cannot be attributed to inactive reporters without evidence. The 20% memory allocation occurs after emission and cannot explain the difference.

The disk diameter is 4.38 µm and center separation is 5 µm, leaving a nominal 0.62 µm between modeled boundaries. No tolerance or placement distribution is established. The disk represents a population. It supplies no individual device outline or membrane cross-section.

| Function | Simulation representation | Missing physical information |
|---|---|---|
| Sensing | Optical equivalent population and proxy brightness | Reporter identity, population, active fraction and response on one article |
| Stimulation | Assumed aggregate channel response | Component identity, integration and measured transfer function |
| Optional memory | Fraction of emitted light and numerical state | Component, occupied area, coupling and reset behavior |
| Support and routing | Unspecified | Geometry, connections and tolerances |

The projected reporter and channel areas sum to 14.12% using the optical equivalent and 21.77% under the legacy assumption. Both omit support, routing and memory. Neither establishes usable free area or fit. A fabrication drawing or orderable bill of materials cannot be derived from those fractions.

Run `python -m scripts.bci_duplex.inventory45` from Franklin with Nano and Bio installed. The generated inventory preserves unknown values as null. The [bench review](bci-preflight44.md) remains separate.

## Receiver calibration cross-check

The two stored mixing coefficients in the checkout 41 binary both imply 512,000 equivalent reporters per site. The check divides each stored coefficient by the modeled per-reporter contribution at the corresponding detector, using the circular collection integral before drift. It separately checks the Gaussian read gain, threshold and detector capacity. The receiver therefore uses the same population as the simulated light source. The discrepancy with the legacy packing estimate does not require rescaling the archived receiver scores.

Run `python -m pytest -q tests/unit/test_bci_calibration46.py` from Franklin. The regression also rejects a one-percent mismatch between the two inferred populations and a nonfinite coefficient. Agreement is internal to the simulation and cannot identify an actual material or establish measured calibration.
