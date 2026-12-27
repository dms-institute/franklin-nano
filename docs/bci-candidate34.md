# Candidate 34 · command overlap and optical recall

Simulation only. The 30 new Bio records reuse the C33 voltage solver, reporter
and detector assumptions. The first command is followed by no command, a second
command on the same site, or a second command on the opposite site 1.25 ms later.
Both directions and five gains are present. All 20 two-command records had the
first crossing during the later command. Those crossings were evoked by the
earlier drive. They do not test independent spontaneous events.

## Detector results

Each column has ten voltage records replayed at four camera phases. Clean trials
require one event on the initial site and one on the opposite site only when
commanded, all matched causally within 50 µs, with no extra reports. Same-site
repetition tests interference during one crossing. It does not demonstrate two
independent responses on that site. These are different cases from C33's close
pairs, whose 50 µs separation test remains unresolved.

| Assumed pickup and correction | Single | Same site | Neighbor |
| --- | ---: | ---: | ---: |
| No pickup | 35/40 | 37/40 | 32/40 |
| Nominal, uncorrected | 37/40 | 0/40 | 32/40 |
| Nominal, corrected | 37/40 | 36/40 | 32/40 |
| 10% below nominal, fixed correction | 34/40 | 33/40 | 34/40 |
| 10% above nominal, fixed correction | 35/40 | 35/40 | 33/40 |

Nominal leakage is a sensitivity assumption using the tile's 97.94 electrons
per reference command bin, scaled linearly with the local command. All 40
uncorrected same-site calls preceded their reference crossing. Neither the flat
voltage control nor clipping flagged this. An independent synthetic blank
(256 frames per condition) estimated 98.77 electrons. The correction subtracts
the predicted exposure after clipping checks and noise sampling. The nominal
pair uses identical camera draws. This assumes a synchronized command monitor,
linear pickup and the same coefficient on both sites. There is no physical
calibration. The 600 replays are correlated.

## Optical first-site recall

The C33 close pairs supply both branches from one emission budget. At 3.9 ms
the decoder sums five frames of two detector outputs and takes the sign of the
difference. Only the polarity is fitted on interior gains. The two outer gains
give four held-out waveforms with 256 noise draws each. This is a first-site
classification diagnostic, distinct from the earlier XOR benchmark.

| Branch | Correct out of 1,024 |
| --- | ---: |
| Prompt | 823 |
| Memory with continuing input | 585 |
| Reset with continuing input | 540 |
| Memory after input cutoff | 529 |
| Reset after cutoff | 528 |
| Voltage frozen | 513 |

The memory model assumes separate readout of each pool with the prompt optics'
collection efficiency. The paired emission band is excluded. The near-identical
dark results give no convincing evidence of useful retained order information.
No physical material, routing, independent device population or safety validation
is established.

## Reproduction

From the repository root with Candidate 33 artifacts present, run

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.traces34
python -m scripts.bci_duplex.candidate34
python -m pytest -q tests/unit/test_bci_candidate{32,33,34}.py
(cd runs/bci_duplex && sha256sum -c {traces33,candidate33,traces34,candidate34}.sha256)
```

Seed 340000 is combined with case group and phase for the detector, 999 for
the blank and 100 through 105 for the six recall branches.
