# Candidate 08 — two-channel optical receiver checkout

**Decision scope.** This kit qualifies an offline timing decoder against a
nonliving optical emulator. It can reveal a timing miss even when event
presence and digital XOR are correct. There are no cells, particles,
implants, stimulation commands or instrument drivers in this test. All
bundled results are synthetic. A passing capture still needs independent
review of the instruments, raw data and calibration.

## First run

Unpack the archive in a new directory. In its bench directory use Python
3.11+ with NumPy and SciPy (rehearsed with NumPy 2.5.5 and SciPy 1.18.1).
Keep the original files unchanged. Allow 400 MB of temporary space per run.

```sh
python bench.py rehearse nominal
python bench.py rehearse skew
python bench.py rehearse leak
python bench.py rehearse low_light
```

Expect exit 0 for nominal and 1 for each injected fault. Each run writes
its named synthetic JSON report, replacing only that report. The same
scoring function handles raw instrument traces. Inspect the checks in the
report. A traceback, missing file or invalid calibration is an invalid test,
never an expected fault detection. Hashes detect accidental changes. They
cannot establish the origin of a recording.

## Bench arrangement and prerequisites

Use two independent, enclosed, intensity-modulated light channels feeding
two signal detectors, plus a common nuisance light channel feeding both
detectors and two separate reference monitors. Synchronize the four
integrators and the source sequencer. Use an independent timing pickup for
each source and a timebase check. Confirm the electronics are linear and
measure the offset and charge conversion for each channel independently.
Keep the offset records, clock checks, dark traces, response curves, device
IDs and conversion code with the capture. If no calibrated electron scale,
timing pickup or suitable acquisition adapter is available, stop at rehearsal.

The fixture models the receiver **after** light collection. Optical paths
can be emulated by mixing intensities. It does not test imaging resolution,
source formation, material response or power transfer. Target numbers are
mean photoelectrons integrated over one 10 µs exposure. They specify a
measurement range, not a source power or drive voltage. Use the actual
instrument calibration to convert intensities. Preserve shot noise and
read noise. Never substitute the target means for measurements.

| Quantity | Nominal value |
|---|---:|
| Simultaneous sample rate per channel | 100 kHz |
| Samples per channel per record | 10,000 |
| Detector A or B at rest, own contribution | 559.29 e |
| Contribution from the opposite source at rest | 3.62 e |
| Independent optical background on each signal detector | 59.18 e |
| Common artifact on each signal detector when enabled | 236.74 e |
| Each reference monitor during artifact | 852.26 e |
| Electronic read noise per channel RMS | 1.2 e |
| Rejection ceiling per channel | 5,000 e |

## Source playback

Use the exact values in config.json. Run the following interface from the
unpacked directory to obtain each target record for a local instrument
adapter. No device is accessed by this example.

```python
from pathlib import Path
from bench import targets
for record_id, a, b, gate in targets(Path(".")):
    assert a.shape == b.shape == gate.shape == (10000,)
    # Forward the three dimensionless traces to a calibrated source adapter.
```

A and B are multiples of resting intensity. Gate is 0 or 1. Thus the
expected raw A mean is background + own × A + spill × B + artifact × gate.
Exchange A and B for raw B. Each monitor sees only the common artifact
times the monitor ratio. Do not inject synthetic noise into hardware.
The first four records are background alone, A alone, B alone and artifact
alone. Follow them with all 2,048 randomized test records in order. Active
recording takes 205.2 s excluding setup and inter-record delays.

The four test codes have 512 records each. Both sources stay at rest on
blank trials. All trials contain a 4 ms nuisance pulse ending 1 ms before
the first scheduled event or a dummy time on blanks. Single events occur
at A or B. Paired events have a signed 50 µs separation with both orders
equally represented. In schedule.csv, -1 means absent. An event bin places
the zero offset of its profiles.csv column at that sample. Column 0 of
the profile family is reserved for constructing the timing reference.
The other eight are derived from Franklin Bio waveforms through Franklin
Nano's optical model. They are proxies for optical modulation only.

## Acquisition and scoring

1. Save an untouched instrument export. In a new capture directory save
   raw.npy as a floating-point NumPy array of shape (2052, 4, 10000),
   float32 or float64, ordered by schedule ID, then signal A, signal B,
   monitor A, monitor B, then sample. Subtract only the independent
   electronic offset and convert to electrons. Keep optical background,
   artifact and negative electronic fluctuations. No averaging across
   records, rescaling to targets, clipping, interpolation or trace selection.
2. Copy markers_template.csv to the capture directory as markers.csv.
   Fill a_s and b_s from independent source timing pickups registered
   to the profile zero point, relative to the **center** of sample zero.
   Leave absent events empty. Determine marker latency on a separate
   calibration before running the test. Never copy the scheduled time into
   an instrument marker. Set period_s to the measured sampling period.
   Set clipped and dropped to 0 or 1 from acquisition status for every
   record. A missing record, any loss, any clipping, drift over 2 µs per
   record or marker discrepancy over 2 µs invalidates the run.
3. Keep the schedule and markers away from any added detector processing.
   The fixed decoder searches both full traces and receives no event times,
   profiles or labels. Score with a new report path.

```sh
python bench.py score /path/to/capture /path/to/new-report.json
```

A successful score returns 0. Failed gates return 1. Any invalid input
requires correction and a complete rerun. Preserve failed runs. The scorer
records hashes and marks external files unverified. It cannot authenticate
hardware or establish physical validation on its own.

## Acceptance criteria

These are provisional engineering thresholds for a first bench screen.
Calibration checks background within 3 e, inactive monitor offset within
0.25 e, own response and artifact within 5%, spill within 1 e, monitor
ratio within 3%, and variance within 25% of shot plus read noise. Each
128-record window must keep corrected resting means within 5% and mean
residual artifact within 5 e on each channel. Each monitor must reproduce
the calibrated nuisance level within 5% per record and stay within 0.3 e
of zero over the first 500 bins. Resting noise variance must stay within
25% of the model per 128 records. After decoding, the mean modulation gain
over the first 2 ms of each active profile on each channel must be within
10% of unity. This regression permits the small contribution from spill.

A recovered pair requires both timestamps and the signed gap within 25 µs
of the independent markers and the correct order. Missing detections count
as failures. Require exact one-sided 95% lower limits of at least 95% for
pair recovery and each site's timing, and 99% for XOR. Each silent-site
false-call upper limit must be at most 1%. Limits apply separately under
independent trials conditional on the calibration. They do not establish
a simultaneous confidence level or repeatability across instruments.
Recalibrate and repeat on a separate session before making a hardware claim.

## Separate material screen

The [published nanoparticle result](https://pubmed.ncbi.nlm.nih.gov/26821998/)
reports collective switching of 420 ± 20 molecules per conversion in a
different material from [dye 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5132007/).
The memory.json calculation asks what would happen if a fixed gain of
that size applied to Candidate 07. It is a sensitivity calculation. The
reported uncertainty is not a physical ceiling. This screen uses the
separate Candidate 07 light budget.

For N equally illuminated centers, intercepted fraction f, incident photons W
and off yield q, mean switches are N × (1 − exp(−Wfq/N)). If each suppresses
at most g centers, multiply the bright signal by the lesser of one and
g × mean switches / N to bound the lost counts. Overlap, bleaching and
destructive readout are ignored. Each missing count can shift independent
Poisson background by at most its peak probability in total variation.
For balanced bits the accuracy bound is one half plus half this product,
capped by the perfect-state limit. The minimum gain is necessary only.
This analysis does not rule out other mechanisms.

The emulator runs the shared detector and digital event logic. No onboard
photonic reservoir, memory, biological response or integrated device has
been demonstrated.
