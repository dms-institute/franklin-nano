# Candidate 22 • Location checks and virtual neuron replay

**Integrated physical testing is on hold.** The [instrument checklist and replay](../runs/bci_duplex/marked22.json)
lists 24 unmeasured fixture inputs. The specified 500 µs frame period and exposure
cannot capture the proposed 10 µs bins. The simulation assumes a faster detector.
Two sites 5 µm apart do not establish resolution throughout a volume.

## What changed

[Candidate 21](bci-prompt21.md) reproduced its archived checksum. Its parity score
was blind to swapping both event locations together. The capture analyzer now
checks each event against the inert fixture schedule. Candidate 22 uses a separate
random stream for electrical measurements and passes the recorded counts and
edge traces through that analyzer. Only offline scoring uses held-out answers.

For each pair of 10 µs bins the external light source randomly selects which site
gets the first beam. The other site gets the second. Each site gets 40 bright
bins per write. A receiver checks all pair orderings before accepting an event.
This requires beam switching and an independent clock. It costs illumination time
and assumes a spatially averaged Gaussian beam, linear reporter response, static
one-RMS image displacement and exponential bleaching. The two 256-unit arrays,
5 µm pitch, 40 µs routing exposures and 7.64 ms decision period follow Candidate 21.

Across three seeds the nominal runs completed 3,072 of 3,072 held-out dummy
requests correctly. All 3,068 changed first frames were rejected. Four permutation
entries remained in place. All 3,072 two-site reversals were refused. An event
changed before illumination produced **1,578 faulty outputs**. This deliberately
failing control tests how far the marker can identify the event source.

## Physical evidence still needed

- A dimensioned design for the integrated stack, coating, contacts and return path,
  plus independent evidence that one article performs both functions.
- Measured optical response, detector timing, switching, cross-talk, electrical
  charge and uncertainty on the same inert fixture. See [single-unit checkout](bci-fixture16.md).
- Independent event timing and location references. The recorded pattern cannot
  detect an incorrect signal already present when illumination starts.
- A simultaneous spatial and temporal resolution study. This design uses external
  memory and two stationary groups. It has no autonomous reservoir or demonstrated
  whole-brain transport, thermal margin or biological compatibility.

## Replay

Use Franklin Everything's Python environment. The bundled recording is synthetic.
The reference charges here reproduce that file only.

```sh
export PYTHONPATH=src:modules/nano:modules/bio:.
python -m scripts.bci_duplex.marked22
python -m scripts.bci_duplex.capture21 runs/bci_duplex/marked22_synthetic.npz --seed 220000 --reference-c -0.00000000000001905640677938161 1.905640677938161e-14 --noise-c 1e-16
python -m scripts.bci_duplex.feedback22
python -m pytest -q tests/unit/test_bci_marked22.py
```

## Virtual response check

The [feedback replay](../runs/bci_duplex/feedback22.json) reads the first five
held-out requests from the verified synthetic capture. Franklin Bio integrates
two independent Hodgkin–Huxley membranes with the Nano device current, including
neighbor illumination. The last command has a full response window. Four of five
requests produced a target spike within one 7.64 ms period. The third request,
the second consecutive one at the left site, missed. The light-only control
produced no spikes. Three noise seeds share the same membrane trajectories.

The [50 µs voltage estimates](../runs/bci_duplex/feedback22.csv) include
read-beam modulation, stimulation light exciting the reporter, bleaching and
detector noise. The first seed had 9.52 mV RMS error. This optimistic receiver
knows the optical mixing and proxy slope. It assumes simultaneous fast readout
with no interference from routing electronics. The replay is open-loop.
It cannot establish reliable stimulation, feedback stability or compatibility
with real cells.
