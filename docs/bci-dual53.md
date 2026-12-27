# Receiver 53 · opposed optical views on an inert fixture

The [single-view bound](bci-limit52.md) concerns the photons reaching the
original detector. This study changes collection outside the simulated
article. It assumes transparent access from both sides of a planar target.
It gives no evidence of access through tissue or of a fabricated device.

## Optical accounting

The Franklin Nano microscope model assigns 0.2809 of isotropic emission to
one collection cone. An identical opposing cone uses a disjoint solid angle.
Each detector draws independently from a Poisson emission model and adds
its own electronic read noise. Each well is checked before summation.
Both signals use the same exposure clock, orientation after registration,
point spread function, efficiency, voltage trace and command. Background
and pickup scale with the assumed optical transmission on each path.

The reference uses one view at 50% transmission. Two views at an assumed
85% each pass 3.4 times as much signal at unchanged emission. The third
configuration diverts 20% of each collected signal, leaving 2.72 times the
reference. The diversion is a budget only. It does not simulate reservoir
computation. The 85% value is an engineering hypothesis without a verified
optical stack. The script reports fractions before quantum efficiency,
medium losses and detector aperture cropping.

Keep Receiver 49's centered weights, threshold, preamble and 5 µs delay
fixed. Scale the mixing calibration by the known collection ratio. No
threshold fitting uses these trials. Each view must be available within
the delay budget. No measured latency supports that assumption.

## Evaluation

Each seed uses the same underlying source records with fresh detector noise.
The integrated replay retains archived responses including their original
command effects. The exact 50 µs pair and the ten equally likely shifted
arrival cases use constructed waveforms. Neither is a new Bio response.
The flat controls retain command pickup at constant voltage. Each two-view
arm also sees 320 quiet 100 ms blocks under each of three command conditions
per seed. Only the first phase is used in those long controls.

Score the first call on each port with no backdating. The provisional 90%
screen applies to event hits. Clean records additionally exclude extra
calls and require order and gap agreement when both ports have events.
No physical pair acceptance threshold has been set. Repetitions do not
represent independent specimens. The simplified model omits obstruction,
common-mode source fluctuations, relative clock skew and registration error.

## Verified results

The [first run](../runs/bci_duplex/dual53_530000.json) and
[second run](../runs/bci_duplex/dual53_530001.json) used the archived
receiver calibration. Across both runs the original detector reported
1,247 of 1,536 integrated events within 25 µs. The opposed views reported
1,469, and the reserved-light configuration reported 1,436. With both views
and no diversion, 43 calls were early and 24 late. The constructed 50 µs
pair challenge yielded 937 clean records out of 1,024 for opposed views
with the 25 µs scoring window. Both two-view configurations had zero
additional calls in each of their 1,920 long quiet records.

## Separating transmission from view count

[Study 54](../runs/bci_duplex/factor54.json) keeps the first camera frames
and blank measurements fixed while adding an independent second view.
Each transmission setting uses a fresh noise stream. Each configuration
uses 512 integrated records and 768 events. No light is reserved here.

| Views | Transmission per view | Within 25 µs | Early | Late | Clean records |
|---|---:|---:|---:|---:|---:|
| One | 50% | 603 | 92 | 73 | 361 |
| Two | 50% | 709 | 35 | 24 | 456 |
| One | 85% | 699 | 36 | 33 | 445 |
| Two | 85% | 751 | 12 | 5 | 495 |

At 50% transmission the second view improved event sensitivity by 13.8
percentage points. The 92.3% event score clears the provisional 90%
screen, while only 89.1% of records were clean. This comparison uses
archived responses and perfect registration. The single-view timing bound
concerns the shifted arrival challenge, a different input distribution.
Physical transmission, alignment and latency remain unmeasured.

## Reproduce

Run from Franklin with Nano and Bio available.

```sh
python -m scripts.bci_duplex.dual53
python -m scripts.bci_duplex.factor54
python -m pytest -q tests/unit/test_bci_dual53.py tests/unit/test_bci_factor54.py
(cd runs/bci_duplex && sha256sum -c dual53_530000.sha256 dual53_530001.sha256 factor54.sha256)
```

The [bench review](bci-preflight44.md) remains on hold. Two optical views
would also need a common clock, measured transmissions and independent
registration evidence. Both views refer to the same two site IDs.
