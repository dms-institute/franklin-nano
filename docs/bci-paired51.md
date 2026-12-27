# Two-port inert fixture review

Run from Franklin with the [synthetic export](bci-bench50/synthetic51.json).

```sh
python -m scripts.bci_duplex.paired51 docs/bci-bench50/synthetic51.json
```

The example intentionally exits 1. An extra A call spoils AB_A, a quiet
block with command B contains a call on A, and the BA output readings match
dummy pickup for both commands. Five of six pairs meet the timing screen.
These outcomes test the reviewer only.

## Input contract

One JSON file covers one pair of fixed article IDs and one common clock.
Use one block per combination of reference order (quiet, AB, BA) and command
(off, A, B). Each 100 ms block includes both ports. The two event references
are 50 µs apart. Times are in microseconds from block start. Keep every
receiver call, including extras. Quiet blocks have null references.
A clipped or dropped block invalidates the file. Preserve the original
acquisition and its calibration separately. This interface consumes exported
event lists and monitor readings. It cannot check raw frame continuity.

Each article_v and dummy_v value is an independently recorded monitor voltage
on the same scale and gate. Use the same clock and matched conditions for
the dummy pickup control. Each port's contrast is the commanded reading
minus its command-off reading, less the same difference on the dummy.
The interval extends four times monitor_bound_v on either side because
each voltage can err by that absolute bound. The timestamp bound applies
to each reference and call separately in the [timing check](bci-preflight44.md#candidate-39-draft-packet).
Both bounds must include relevant systematic errors. No statistical independence is assumed.

## Interpretation

Exit 1 flags a failed strict pair, any quiet call, an addressed interval
containing zero or a neighboring interval excluding zero. Exit 2 indicates
an invalid export. Exit 0 means no such flag. A wide neighbor interval can
still hide substantial pickup. A difference from dummy pickup can arise
from mismatched controls. Neither sign nor sufficient magnitude of output
has been established. Calibration, spatial placement, temperature, drift,
repeatability and physical integration still require independent review.
The [bench hold](bci-preflight44.md) applies even to a clean file.
