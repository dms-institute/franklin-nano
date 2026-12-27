# First integrated bench review

**Decision — hold.** Candidate 39 is a simulation revision. The disk is an optical model. The workspace has no corresponding assembly drawing, bill of materials, identified copies or calibrated fixture record. A first test can measure unknown performance. Prior evidence of successful stimulation or sensing is unnecessary for this review.

## Before the first test

The following is a proposed documentation format for a nonliving bench review. It cannot certify a device. A single dossier can cover several roles. List the copies to which each document applies in its manifest entry. A shared drawing or calibration can cover multiple copies.

| Record | What the reviewer should be able to establish |
|---|---|
| Assembly drawing | Physical dimensions and tolerances, membrane interface, connections, placement of both functions, and what the model leaves out |
| Bill of materials | Actual components, revisions, quantities, sources and compatibility evidence. Identify every remaining proxy assumption. |
| Article record | Which copies were assembled, actual deviations, how the two groups are identified, and whether both functions are present on the same copies |
| Fixture calibration | Instrument IDs, calibration dates, common time reference, uncertainty, usable range, and independent reference channels |
| Test plan | Approved equipment limits and stop conditions, identifiers, scoring rules, control records and treatment of invalid trials |

Copy the blank manifest in `runs/bci_duplex/article44.template.json` into the dossier folder. File paths are relative to that folder. Use SHA-256 for each file. The revision identifies the assembly to which the record applies. Functions must include `sensing` and `stimulation`. PPRC is optional. From Franklin run

```sh
python -m scripts.bci_duplex.preflight44 --review path/to/manifest.json
```

Exit 1 indicates incomplete or inconsistent links. A malformed manifest can raise an error. Exit 0 permits content review only. The checker cannot evaluate document contents, signatures, actual construction, instrument suitability or operating limits.

## Proposed recording and decision plan

Keep article IDs, group mapping, instrument configuration and the clock reference fixed across controls. Preserve raw signals, command markers, independent input and output references, temperature, saturation and dropped-frame flags. Blind event labels during decoding. Mark a missing clock, clipped channel or lost frame invalid and report all exclusions. Stop on loss of monitoring or any equipment limit violation. Define the instrument-specific limits before the run.

- With both groups quiet, score uninterrupted 100 ms blocks after calibration. Repeat with command pickup on each group. Count false events per group-second and blocks with at least one false call. Keep aggregate counts.
- Compare independent reference inputs with command off and with each group addressed. Include both orders at 5 µm and 50 µs. Score each port within 25 µs, then require correct order and gap error at most 25 µs for a clean pair. Report elapsed delivery time separately.
- Record commanded and neighboring outputs against independent sensors. A decoded command or optical pickup alone cannot demonstrate actuation. Report drift and temperature changes alongside the controls.
- Use 90% event sensitivity and 1% false-positive blocks per group as provisional screens. Report uncertainty and independent copy counts. Record pair and output acceptance limits before unblinding. Those limits remain open.
- Analyze any memory branch separately against a reset control. It cannot compensate for missing sensing or output evidence.

These measurements are outcomes. The digital checkout only evaluates a receiver on synthetic inputs. No physical result is implied by a software test.

The review rejects byte-identical copies of the archived simulation reports
and digital checkout files in document slots, even under new filenames.
This check reads the local top-level simulation checksum lists and rejects
unchanged files from the draft packet below. It cannot identify rewritten reports or establish the origin
of new documents. The manifest digest covers the exact bytes parsed.

## Candidate 39 draft packet

The [layout](bci-bench50/layout.svg) shows the two model footprints at scale.
The [draft bill of materials](bci-bench50/bom.csv) separates numerical
equivalents from quantities to procure. Use the [article sheet](bci-bench50/articles.csv)
for individual copies, the [fixture worksheet](bci-bench50/fixture.csv) for
instrument references and the [plan](bci-bench50/plan.md) for unresolved decisions.
No part has been selected or ordered. The membrane cross-section and integration
of both functions on a single copy remain unresolved.

For offline analysis of one previously matched pair in reference order, run

```sh
python -m scripts.bci_duplex.timing50 docs/bci-bench50/example.json
```

The [synthetic example](bci-bench50/example.json) intentionally exits 1.
The first recorded delay of 24 µs spans 22–26 µs with the example errors.
Exit 0 means the entire pair meets the strict timing screen. The wider
50 µs screen keeps the same 25 µs gap tolerance. Both require strictly
positive order margins on reference and call times. Bounds must be absolute
worst-case timestamp errors relative to a common clock, including skew.
A standard deviation alone cannot supply that bound. The checker adds the
bounds conservatively and assumes the supplied port matching is correct.
It cannot identify extra calls, assess calibration provenance or verify output.
