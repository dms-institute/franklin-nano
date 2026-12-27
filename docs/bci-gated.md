# Candidates 11–14 — clocked optical memory, arrays and dummy output routing

**Simulation only.** The first three screens use the same Franklin Bio optical
profiles with different shutters, tasks and allocations. The fourth
isolates dummy routing from the input classification task. Only Candidate 13
shares one photon budget between the two read paths. No emitter, bank,
material, address decoder or biological response has been physically tested.

## 11. Can two inputs be compared after they disappear?

Two synthetic symbols select A or B in successive 0.8 ms optical windows.
The selected port carries the event waveform. Its partner remains at rest.
The input clock is known to within 100 µs. The two writes have a 20 µs
dark interval. After a further 20 µs the receiver measures **only** the
next 1 ms of light. Four calibration shapes and four other test shapes
come from the [Candidate 08 catalog](bci-bench-results.md). Calibration
uses 512 examples and testing uses 4,096, balanced across 00, 01, 10 and 11.

Each site has 800,000 hypothetical independent centers, a 60% radiative
yield and a nominal 1.5 ms lifetime. For an initial excited fraction p,
the final probability adds p times the exponential survival factor to the
empty-bank solution. The factor includes both release and the integrated
capture rate, so the second write cannot double-fill occupied centers.
Sampling uses binomial thinning across frames and ports. Each detected
excitation is counted once. The simulation also samples background, read
noise and per-frame clipping. No write observation or digital delay line
enters the optical classifier.

Same-port writes tend to produce a larger final detector imbalance than
opposite-port writes. A linear gain drives the existing external
Mach–Zehnder model with the **signed** difference once. A threshold on its
measured transmission decides XOR. The absolute difference is used directly
for the digital comparison. This is a short memory followed by a nonlinear
readout. It does not establish that a material computes XOR independently.

| Assumption | Optical XOR out of 4,096 | Digital comparison |
|---|---:|---:|
| 20% tap, 40% capture | 3,390 | 3,675 |
| All light, 40% capture | 4,091 | 4,092 |
| All light, lifetime reduced to 0.4 ms | 2,827 | 3,409 |
| All light, 25% capture | 4,092 | 4,092 |
| All light, 5% capture | 2,734 | 3,229 |

The [temporal report](../runs/bci_duplex/temporal.json) uses the same
two half-power write intervals for these comparisons. The tap-only case
allocates 20% of each half-power input to storage. Its unused direct branch
is excluded from scoring. The report's `write_energy_j` counts only the
share directed to storage, 0.28 nJ at the tap and 1.41 nJ at full allocation.
At full allocation, resetting before the second
write gave 51.29% and extending the interval to 100 ms gave 50.61%. A
±2% detector gain shift reduced accuracy to 86.16%. The 25% and 40%
capture results differ by only one decision. These synthetic assumptions
do not establish a preferred material. The longer lifetime was selected as
a hypothesis for this faster clock. It cannot replace the 100 ms feedback
buffers in [Candidate 09](bci-history.md).

## 12. What can be recovered at fixed total light?

This is a simultaneous **direct** read. The earlier [array failure](bci-storage.md)
was for delayed emission. Here each site independently has an event or
silence with probability 0.5. The receiver gets no labels. Four template
profiles define 21 shifts spanning ±100 µs. Four different profiles generate
the observations on that same 10 µs grid. A weighted residual comparison
against rest selects both event flags and time. Neighbor spill splits left
and right in a line. Outer spill is lost. All flags and all active timestamps
must be correct within 25 µs, with no clipping, for a full timing pass.

At the reference pair's 1.76 µW total intercepted peak for 0.8 ms, the
80% direct fraction recovered every activity flag on 1,024/1,024 records
at 32 sites. Only **one** record also met every timing tolerance. The
20% direct comparison recovered all flags on 712/1,024. These are clocked
windows, not blind searches over the entire 100 ms record. The null
control removed the event modulation and recovered zero complete records.
See the [parallel read report](../runs/bci_duplex/parallel_read.json).

The [peak and calibration sweep](../runs/bci_duplex/peak_check.json)
preserves the nominal upper limit **per site**. Raising aggregate peak
16-fold and shortening the gate to 200 µs recovered all timestamps and
flags on 945/1,024 records. Without gain recalibration, opposing 2% shifts
reduced that to 1/1,024. The follow-up adds an independently measured
all-rest reference taken after that shift and opens the gate 200 µs
before nominal arrival. Multiple changes contribute to the result.

| 32-site validation | Peak relative to pair | Energy per record | Correct out of 1,024 in three repeats |
|---|---:|---:|---|
| 400 µs, calibrated | 16× | 11.26 nJ | 1,018, 1,014, 1,012 |
| 800 µs, calibrated | 16× | 22.52 nJ | 1,018, 1,012, 1,019 |

The shorter passing case uses 28.15 µW intercepted peak and eight times the
baseline 1.41 nJ per record. The 2,048-bin reference costs another 576.5 nJ
per run. The lowest one-sided 95% lower limit was 98.11%. This depends on
precise clocking, separate detectors and fixed gain during each run.
Counts scale linearly with modeled illumination and retain the same
normalized optical response. Total source energy, optics, heating, clock
drift within a run, continuous histories and asymmetric site couplings
are unverified. The simulator does not establish physical spatial resolution.

### Arrivals between ticks and gain changes after calibration

The robustness sweep uses uniform arrival times within ±100 µs. It
linearly interpolates neighboring held-out profiles, then compares the
original discrete fitted time against that continuous arrival. This
approximates fractional shifts of the same synthetic profiles. It adds
no new biological data. With a 400 µs gate and the original calibration,
2,997 of 3,072 complete records passed. A further alternating gain step
of ±1% reduced that to 1,200. All activity flags still passed.

The tracking experiment uses three new seeds, 127000, 127100 and 127200.
The same random observations are replayed across methods. Per site, the
receiver averages unclipped records classified as silent, retaining 75%
of the previous weighted totals per block and requiring 200 effective
quiet bins before updating. It never sees the true activity mask. One
mode updates the next block. A second stores 32 records and refits those
records once with the updated gain. The latter introduces a batch delay.

| Additional gain step | Fixed calibration | Previous blocks | Buffered refit |
|---|---:|---:|---:|
| None | 3,004 | 3,009 | 3,005 |
| ±1% | 1,109 | 2,948 | 3,005 |
| ±2% | 0 | 2,916 | 3,005 |

All entries count complete successes out of 3,072 including startup.
Buffered refitting reached 97.82% after the 2% step. The matching counts
across gain steps follow from using the same samples and a constant
multiplicative shift that cancels in the quiet estimate. The result
depends on regular silent periods and stable gain within a block.
Changing detector noise, saturation before gain correction, sparse
quiet periods and gain that fluctuates within a block need separate
tests. No additional reference light was used for tracking. Storage,
processing and latency costs are outside the optical energy figure.

## 13. Shared budget and output integrity

The [guarded replay](../runs/bci_duplex/guarded.json) assigns 80% of the
two half-power writes to the local storage hypothesis and 20% to direct
input checks. Each branch sees the same underlying pair of optical records.
Conditional on Poisson illumination the thinned streams are independent.
Two writes cost 1.41 nJ total intercepted light. This excludes calibration,
routing, the external 10 fJ carrier and electronic costs. The direct
detector must see exactly one active port per symbol. The late path estimates
opposing 2% gain changes using a separate known 4,096-bin background
reference. The receiver withholds a decision within 0.12 normalized output
units of the optical threshold. A digital two-bit check retains earlier
input information and vetoes disagreement. The optical accuracy is scored
before that veto. Direct digital parity was perfect in all three nominal
runs, so no optical advantage was demonstrated.

| Independent seed | Before gain correction | After correction | Correct stable outputs | Wrong output | Withheld |
|---|---:|---:|---:|---:|---:|
| 131000 | 3,371 | 4,092 | 4,058 | 0 | 38 |
| 131100 | 3,268 | 4,091 | 4,040 | 0 | 56 |
| 131200 | 3,366 | 4,096 | 4,072 | 0 | 24 |

Each row contains 4,096 attempts. All 1,024 first-symbol silence trials and
1,024 first-symbol simultaneous trials were inhibited. A reset bank cut
optical accuracy to 2,055/4,096. With 25% capture it reached 4,059/4,096.
Only the assumed light and noise model supports these numbers.

The dummy receiver sends a two-symbol address after a separate two-port
continuity check. Each sink compares its own port number with the brighter
symbol and requires sufficient level and contrast. Brightness and spill
are borrowed scales from the previous optical model. In the 1% late-swap
challenge there were 12,041 correct outputs, 247 withheld and zero wrong
outputs in 12,288 attempts. A persistent reversal before the checks inhibited
all outputs. A swap **after** the final check still misrouted every accepted
response. No safety guarantee follows. The model ends at dummy ports and
does not connect to hardware or drive a biological target.

## 14. Can the receiver verify which dummy load responded?

The [return test](../runs/bci_duplex/return_check.json) isolates the route
using 4,096 balanced, already authorized requests per run. It reuses the
Candidate 13 dummy decoder. A simulated probe follows the remaining path
to the two loads. A separate return detector checks for one bright and one
quiet signal. A failed probe suppresses that request. A disagreement after
dispatch stops all subsequent dispatches in the run. No observation from
the future can inhibit the current output. The model assumes an inert
probe, a separate return path and the same noise and spill scales as the
dummy receiver. These assumptions require independent testing.

The first version observes the two return channels simultaneously. The
second gives each load its own fixed time slot and checks the channel and
the slot. Each version was run with seeds 141000, 141100 and 141200. The
dummy decoder uses the next seed. Each row below aggregates 12,288 requests.

| Fault | Untagged wrong | Fixed-slot wrong | Fixed-slot correct | Fixed-slot withheld |
|---|---:|---:|---:|---:|
| None | 0 | 0 | 12,288 | 0 |
| Forward path reversed | 0 | 0 | 0 | 12,288 |
| Forward and return paths reversed | 12,288 | 0 | 0 | 12,288 |
| No return or duplicate loads, each | 0 | 0 | 0 | 12,288 |
| Reversal after halfway probe | 3 | 3 | 6,144 | 6,141 |
| Both paths and load labels reversed | N/A | 12,288 | 0 | 0 |

In the halfway reversal test the first wrong response had already reached
the load when feedback stopped subsequent requests. Without monitoring,
6,144 would have gone to the wrong load. The fixed-slot check depends on
the integrity of the local labels. It cannot establish that a label
corresponds to the intended physical location.

With 70% return transmission the fixed-slot version delivered just 12
correct responses in 12,288 attempts before false shutdowns. Averaging
32 repeats delivered all 12,288 correctly at that same transmission.
That case requires 64 probe bins per attempt and 64 feedback bins per
dispatched output. The normal fixed-slot version uses two of each.
The report counts scheduled probes even after dispatch stops. The extra
light, delay and potential interference with other functions remain
unbudgeted. These results cannot be combined with Candidate 13 throughput
as if measured in a single device.

## Reproduction

From the Franklin checkout with NumPy, SciPy and the Franklin environment
available, run the following commands. The scripts read the saved photonic
budget and profile catalog. No instrumentation is accessed.

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1
python -m scripts.bci_duplex.temporal
python -m scripts.bci_duplex.parallel_read
python -m scripts.bci_duplex.peak_check
python -m scripts.bci_duplex.guarded
python -m scripts.bci_duplex.return_check
python -m pytest -q tests/unit/test_bci_gated.py tests/unit/test_bci_return_check.py
```

Reports include hashes and root seeds. Temporal calibration uses each root,
held-out arrivals add 1 through 3, optical reads add 10 through 13.
Array calibration uses stream key 91. Guarded calibration uses each root,
held-out trials add 1, reference adds 2, optical observations add 3 and 4,
and routing conditions add 10 through 15. Invalid-input replay uses each
recorded root and its successor. All generated reports have SHA-256 sidecars.
