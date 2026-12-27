# Paired timing and 100 ms false-call checks

**Physical review remains on hold.** The revised timing check found
15 records where both the simulated gap and the individual receiver
delays passed, yet the gap between the delivered calls fell outside
25–75 µs. This is an additional diagnostic for the 50 µs target.
The archived score still measures accuracy against the actual simulated
response and has been preserved.

## What passed

The [timing replay](../runs/bci_duplex/timing67.json) reproduced all 320
paired command records from [the switching study](bci-noise65.md), including
exact delivery times. Of those, 254 passed the existing combined check
and 239 also met the additional delivery-gap condition. Across the full
catalog, 1,158 of 1,312 records passed the stricter check. Only 219 of
328 channel histories passed at every tested phase. Each phase also uses
a different detector noise draw. The four checks are correlated repeat
observations, and this experiment cannot isolate phase effects.

[Crossing interpolation](../modules/nano/franklin_nano/simulation/optical_link/interval_timing.py)
uses the two completed samples around a detected rising edge. It leaves
the time the receiver can deliver the result unchanged. If the *estimated*
gap replaces the delivery-gap condition, 240 paired records pass. That one
additional pass does not resolve the delivery issue.

## Longer constant-voltage controls

[Quiet controls](../runs/bci_duplex/quiet68.json) extend the modeled light
history beyond the 16 ms command catalog. Each block starts from fresh
reporter and detector conditions with 211 initialization frames and 10,000
scored frames at 10 µs. The receiver sees a fixed −65 mV source, modeled
bleaching, detector noise, image shift and camera skew. Each block uses
a random phase and fresh camera noise. Three conditions cover both commands
off and the nominal repeated command on either A or B.

Neither port reported a false event in 512 blocks per condition. The
one-sided binomial upper limit on the probability of at least one false
call per block is 0.931% for each port and condition. The six limits
use a Bonferroni adjustment for simultaneous 95% coverage. This passes
the proposed 1% screen for independent simulated blocks. Continuous
aging, unknown interference, independently measured calibration and
physical article variation remain untested. No bench result is implied.

## Reproduce

From Franklin Everything with the project environment active, run

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.timing67
python -m scripts.bci_duplex.quiet68
(cd runs/bci_duplex && sha256sum -c timing67.sha256 quiet68.sha256)
python -m pytest -q tests/unit/test_bci_timing67.py
```
