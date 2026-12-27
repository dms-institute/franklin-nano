# First physical test decision

**Hold for the integrated article.** The December 26 review of the available
packet found zero of eight parts roles marked verified, zero of eleven
calibrated channels marked verified and no completed manifest. These counts
describe the records available here. They say nothing about hardware elsewhere.

## What can be tested first

An isolated, nonliving fixture can establish whether its two optical views
share a clock, whether the reference distinguishes pickup from output, and
whether timestamps and monitor uncertainty are usable. A fixture-only result
cannot establish that any copy senses or stimulates. No fixture measurements
were available for this review.

The first integrated question is whether sensing and independent output can
be measured on the same identified copies. Use the existing external split
option to evaluate the two required functions if no storage material exists.
Record that configuration explicitly and leave PPRC untested. The external
split preserves the modeled light allocation. It supplies no memory.

## Before an integrated run

- Identify the actual reporter, actuator and interface. Supply the dimensioned
  cross-section, tolerances, connections, material compatibility evidence
  and as-built inspection record. The projected area diagram cannot establish
  membrane fit, orientation or isolation.
- Link both groups to the same revision and actual copy IDs. Record the split
  configuration, deviations and measured optical paths. A model count cannot
  substitute for an inspected article.
- Supply fixture calibration records covering the proposed date, the shared
  clock and independent input and output channels. Resolve bounds, equipment
  limits, stop conditions and independent review before operation.
- Agree on a minimum paired success rate, allowed neighboring response and
  handling of invalid trials before examining outcomes. The 45 failures in
  320 coupled replays are a risk to measure. They do not define an acceptance
  threshold. A neighbor interval containing zero alone cannot prove isolation.

## Evidence checks

Use a separate dossier. The [packet](bci-packet69.md) defines the six document
roles. Bind bill_of_materials to bom.csv and fixture_calibration to fixture.csv
in manifest.json. In those tables, compatibility_record, certificate and
raw_reference must point to nonempty files relative to the dossier root.
Use ISO dates for calibration_date and valid_through. Both endpoints count.
Run from Franklin with Nano and Bio available, substituting the intended date.

```sh
python -m scripts.bci_duplex.preflight75 /path/to/dossier --on 2026-12-26
```

Exit 2 indicates a hold. Exit 0 sends the dossier for content review only.
The report fingerprints supporting files for comparison. It cannot authenticate
records, verify material performance, establish instrument suitability or
authorize operation. Preserve the report alongside the original evidence.
After acquisition, use the [offline assessment](bci-bench70.md) for the
recorded outputs. The [PPRC study](bci-pprc74.md) is separate simulation evidence.
