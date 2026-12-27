# Revision-anchored offline bench acceptance gate (Candidate 70)

**Physical review remains on hold.** The earlier offline bench reviewer
(`paired51.py`) scored only a single 100 ms block per condition, checked
individual call delays without enforcing the stricter 25–75 µs paired
delivery-gap window from [timing67](bci-timing67.md), and was not coupled to
the 250-copy / 80–20 split dossier in [packet69](bci-packet69.md).

## What Franklin now enforces end to end

The [bench acceptance gate](../modules/nano/franklin_nano/simulation/optical_link/bench_gate.py)
and [runner](../scripts/bci_duplex/bench70.py) require all four gates to pass
together on an offline bench export:

1. **Preflight dossier identity (`packet69`)**: Locked to the SHA-256 digests
   of `layout57`, `reference59`, `timing67`, and `quiet68`, with two 250-copy
   groups, 80% direct / 20% storage split, 200 nm circle area budget, and six
   non-archived physical evidence files.
2. **Paired delivery-gap and latency check (`timing67`)**: Enforces causal
   individual delays (`0 <= delay`, `delay + 2u <= 25 µs`) and worst-case
   delivery gap `[gap - 2u, gap + 2u]` strictly inside `[25 µs, 75 µs]`
   (accounting for timestamp uncertainty `u`).
3. **Multi-block 100 ms quiet control screen (`quiet68`)**: Evaluates
   independent 100 ms blocks across `"off"`, `"A"`, and `"B"` on both ports
   using the 6-way Bonferroni-adjusted one-sided Clopper-Pearson 95% upper
   bound (`<= 1%`). A single-block quiet test (`N = 1`, upper bound `99.17%`)
   is automatically rejected; 512 zero-call blocks yield `0.931%`.
4. **Independent stimulation output-monitor selectivity**: Requires the
   dummy-subtracted monitor interval (`±4v_bound`) to exclude zero on the
   addressed port and include zero on the unaddressed neighbor port for both
   commands `A` and `B`.

The [archive record](../runs/bci_duplex/bench70.json) verifies all 5 automated
self-checks while keeping `physical_validation: false` and
`physical_test_ready: false`.

## Reproduce

```sh
export PYTHONPATH=modules/nano:modules/bio:src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.bci_duplex.bench70
(cd runs/bci_duplex && sha256sum -c bench70.sha256)
python -m pytest -q tests/unit/test_bci_bench70.py
```

To score a real physical bench acquisition offline once hardware evidence exists:

```sh
python -m scripts.bci_duplex.bench70 --manifest /path/to/dossier/manifest.json --run /path/to/acquisition.json
```
