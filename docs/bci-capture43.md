# External digital receiver review 43

The original checkout uses a 50 µs causal deadline. The new review also applies
the 25 µs event and gap errors from the [timing audit](bci-readiness42.md).
It accepts the [checkout 41 exchange format](bci-bench41.md) with independent
elapsed completion times. It requires the original digital fixture and labels
in Franklin. Run from the Franklin root with Nano and Bio available.

```sh
python -m scripts.bci_duplex.capture43 capture.bin --external capture.json --out review.json
```

The report retains the legacy results, measured completion times in the
delivery score, and a separate retrospective estimate based on exposure end
minus 20 µs. It lists failed row indices. An exit status of 1 with a written
review flags any failed row or mask disagreement for inspection. This strict
diagnostic differs from the provisional aggregate sensitivity criterion.
Invalid input raises an error. The command refuses to overwrite a review.

The software checks hashes, frame order, clock consistency and receiver ID.
These checks cannot authenticate the instrument or verify its calibration.
Only synthetic fault injections have exercised this path. No physical capture
or integrated article has been qualified. The 16 ms fixture cannot measure
the 100 ms quiet-block endpoint.
