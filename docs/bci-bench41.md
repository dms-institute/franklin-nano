# Digital checkout 41

This portable checkout tests event timing on the circular Candidate 39
synthetic inputs. It has no device drivers or actuator outputs. The integrated
article remains on hold. Optical acquisition, data transport, physical
stimulation and the memory branch are outside this digital test.

## What was measured

The C++17 decoder processes one two-port frame at a time without access to
event labels. All 524,800 masks matched the archived Python receiver. The
included host.bin was captured on mac1 using GCC 16.2.1 at -O2. Only the
execution of each decoder call is timed with a monotonic clock. Timing overhead
and scheduling pauses are included. File transfers and acquisition are excluded.
The benchmark runs unpaced. The scorer reconstructs a serial queue at 10 µs
intervals and resets the queue between independent rows. It does not measure
real end-to-end latency.

Median queued latency was 110 ns, the 99th percentile was 147 ns and the
largest observed was 249,669 ns. 171 frames exceeded 5 µs. Actual arrival
jitter and device latency remain unknown. Of 160 active trials, 147 were
clean. Nine calls were early, one late and three pairs failed spacing alone.
All 168 control trials were clean. A modeled release floor of 5 µs produced
152 clean trials. This is an offline sensitivity check. The original receiver
threshold was trained for this assumed delay. No measured timestamps are
changed in the external scoring path.

## Reproduce from the extracted folder

Use a little-endian machine with IEEE doubles, C++17, Python 3.11+ and NumPy.
Verify the package before running. Use fresh output filenames.

```sh
sha256sum -c SHA256SUMS
g++ -std=c++17 -O2 -Wall -Wextra -Werror receiver.cpp -o receiver
./receiver fixture.bin > local.bin
python3 score.py local.bin --out local.json
```

The decoder must exit successfully before scoring. The scorer writes a report
and exits 1 if any trial or frame comparison fails. This is expected for the
bundled rehearsal. A malformed file raises an error. Host timing varies on
each run. Replaying host.bin through the scorer reproduces scored.json.
Keep reference.json off the device being tested. It contains the truth labels.

## Exchange contract

fixture.bin contains seven little-endian float64 calibration values (diagonal
and off-diagonal mixing, read scale, bleach factor, slope, threshold and well
capacity), then 328 rows. Each starts with two background and two pickup
coefficients in float64, then 1,600 frames of four float64 values (two raw
electron counts followed by two pickup monitors). The prefix frame is partial.
Each row resets the decoder. No row contains an event label.

Results use one packed little-endian record per frame in row-major order.
Each has four uint32 fields (zero-based row, zero-based frame, two-bit event
mask, fault flag) and a uint64 nanosecond value. Bit zero identifies the first
port. Include zero masks. Missing frames, faults and reordered IDs invalidate
the capture. Host mode encodes computation duration per frame.

For an independent digital test use an external capture manifest and the
following command.

```sh
python3 score.py capture.bin --external capture.json --out review.json
```

In external mode record elapsed completion time for every frame, including
non-events, relative to the first exposure end of its row. Use a common
clock with the fixture at 10,000 ns spacing. Include actual buffering and
output delays. Record any clock loss as a fault. The manifest requires
receiver_id, fixture_sha256, result_sha256 and clock set to elapsed_ns.
Retain original independent clock and instrument records. The scorer rejects
timestamps preceding frame availability or decreasing within a row. It
cannot authenticate the capture, assess clock accuracy or certify readiness.
No external capture is included.

## Franklin provenance

The generator is scripts/bci_duplex/bench41.py in Franklin. It verifies
the circular reports and regenerates the exact seeded detector inputs.
The 328 rows consist of 41 records with four phases and a frozen-voltage
control for each. Success requires the correct count per site and detection
within 0–50 µs of each reference crossing. Close pairs also need a gap of
25–75 µs in the correct order. The report retains all failed rows.
