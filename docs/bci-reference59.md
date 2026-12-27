# Simultaneous stimulation and readout

The [full replay](../runs/bci_duplex/reference59.json) tests the
[two-site layout](bci-layout57.md) with 20% of emitted light assigned to
the modeled memory bank. The decoder no longer receives the waveform
used to generate optical interference. Both receiver paths use the same
camera frames. One subtracts only the calibrated background. The other
subtracts a separate, independently noisy observation of background and
stray light for each port and view.

The reference is a hypothetical extra optical measurement. It assumes
identical stray light, simultaneous exposures and zero reporter light in
the reference. Its physical isolation, alignment and collection budget
are unverified. Both paths assume the same two known positions and
85% transmission per view. The memory model tracks photons including
losses and retained excitation. No memory output is used for decoding.

## Results

All 41 command cases ran with four phases and eight noise draws each.
The 1,920 events are repeated synthetic observations of 60 modeled spikes.
Some command gains also appear in receiver training. This measures catalog
coverage, not independent generalization. The 25 µs window begins at the
simulated voltage crossing. A detection before the crossing fails.

| Condition | No reference | Matched reference |
|---|---:|---:|
| On time, all modes | 1,525 / 1,920 | 1,805 / 1,920 |
| On time, same-site overlap | 0 / 320 | 289 / 320 |
| Voltage RMS error after calibration | 6.88 mV | 4.25 mV |
| Voltage RMS error above −40 mV | 6.89 mV | 4.76 mV |
| False calls in 1,312 constant-voltage controls | 0 | 0 |

All 320 uncorrected same-site calls were early. The matched reference
slightly reduced on-time counts in the other three modes. The constant
voltage control alone would miss this timing failure. The voltage scores
exclude the partial first exposure and 180 calibration frames. The −40 mV
split is a descriptive subset of the simulated waveform.

Physical review stays on hold. The [article manifest](../runs/bci_duplex/article44.template.json)
is blank. There is no measured evidence that the assumed reference can
be collected together with the two views on the same article.

## Reproduce from Franklin Everything

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.discrete58
python -m scripts.bci_duplex.reference59
(cd runs/bci_duplex && sha256sum -c discrete58.sha256 reference59.sha256)
python -m pytest -q tests/unit/test_bci_discrete58.py tests/unit/test_bci_reference59.py
```
