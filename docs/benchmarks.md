# Benchmarks

Raw data: `bench/results/benchmarks.csv` (one row per measurement), full
records in `bench/results/runs/*.json`. Harness: `bench/run_bench.py`.

## Setup

| | |
|---|---|
| CPU | 13th Gen Intel Core i7-13800H (6 performance + 8 efficiency cores, 20 threads) |
| RAM | 31.8 GiB |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, driver 591.55 (unused so far) |
| OS | Windows 11 (10.0.26300) |
| Software | Python 3.13.15, NumPy 2.5.5 (OpenBLAS 0.3.34) |
| Conditions | plugged in, Windows "Balanced" power plan, process pinned to logical CPU 0 (a performance core), machine kept awake during runs |

- **Workload:** the 2025 season, preseason snapshot `2025_A_w00`: 878
  regular-season games, 9 title games, 11 playoff games per simulated season.
  Committee rule `sor`; fast mode (32-bit draws).
- **Method:** each measurement runs in a fresh process. The snapshot load is
  timed separately (0.01 s), followed by one untimed warm-up batch, then the
  timed run. Repeated runs report the **median**.
- **Peak memory** is the process's peak working set.
- **Pinning:** single-threaded runs are pinned to a performance core. In a
  quick test, pinning cut run-to-run spread from about ±4% to ±2.5%. Pinning
  can only make the baseline faster, never slower, so later speedups are not
  inflated by it.

## NumPy baseline (v1)

| Measure | Result |
|---|---|
| **Throughput (200k seasons x 5, median)** | **2,066 seasons/s** (96.8 s; range 96.0-97.1 s) |
| 1,000,000 seasons, single run | 493.9 s, 2,025 seasons/s |
| Peak memory | 150 MiB (batch 500), independent of the number of seasons |
| Batch size | 500 (fastest in the sweep below) |

Commits: simulation code from `7acc151`. The repeats were remeasured at
`b6c02d7`, which only changed the harness (keep-awake, step selection) and
docs; the simulation code is identical.

### Throughput vs number of seasons

| Seasons | Repeats | Median time | Seasons/s |
|---|---|---|---|
| 1,000 | 5 | 0.49 s | 2,037 |
| 10,000 | 5 | 4.94 s | 2,024 |
| 100,000 | 3 | 48.5 s | 2,060 |
| 1,000,000 | 1 | 493.9 s | 2,025 |

Throughput is flat: the NumPy version has no meaningful fixed cost beyond a
single batch. This sweep will be repeated for C++ and CUDA. The GPU in
particular is expected to need many seasons to reach full speed (launch and
transfer overhead), which is what this plot will show.

### Batch size

50,000 seasons, 3 repeats each:

| Batch | Median | Seasons/s | Peak memory |
|---|---|---|---|
| 250 | 24.74 s | 2,021 | 94 MiB |
| **500** | **24.31 s** | **2,057** | **148 MiB** |
| 1,000 | 24.36 s | 2,053 | 250 MiB |
| 2,000 | 24.63 s | 2,030 | 458 MiB |
| 4,000 | 25.18 s | 1,986 | 872 MiB |

Batch size barely matters (all within 4%). Memory grows linearly with it.

### Where the time goes

One instrumented run, 50,000 seasons:

| Stage | Time | Share |
|---|---|---|
| Regular season (878 games) | 20.53 s | 84.5% |
| Standings | 1.57 s | 6.4% |
| Committee ranking | 0.75 s | 3.1% |
| Records | 0.65 s | 2.7% |
| Title games | 0.35 s | 1.4% |
| Playoff | 0.37 s | 1.5% |
| CFP field | 0.08 s | 0.3% |

Simulating games dominates. That is the part to parallelize first in C++ and
CUDA.

### Context (not part of the benchmark comparison)

| Version | Seasons/s | vs plain Python |
|---|---|---|
| Plain-Python reference (`season_ref.py`), 3 x 1,000 seasons, same conditions | 71.8 | 1x |
| NumPy before baseline optimizations (rough, batch timing) | about 1,140 | about 16x |
| **NumPy baseline** | **2,066** | **about 29x** |

The official speedups for later versions are measured against the NumPy
baseline, not plain Python.

## Correctness reference

`bench/results/odds_numpy_2025_A_w00_1M.csv` holds every FBS team's odds from
the 1M-season run, with standard errors (e.g. Ohio State: CFP 79.64% +/- 0.04).
The C++ and CUDA versions must match it statistically, and must match the
reference exactly in verification mode.

## Excluded measurement

The first run's 200k repeats were invalid. Windows entered Modern Standby
(16:42:53-17:30:06) while the laptop was plugged in, and repeat 2 took
2,826.8 s instead of about 97 s. The row is kept in
`bench/results/invalid.csv` and marked in its run JSON. It was remeasured with
the harness keeping Windows awake (`SetThreadExecutionState`). Closing the
laptop lid would still sleep it.

## Reproduce

```
python bench/run_bench.py                       # full suite, about 30 min
python bench/run_bench.py --steps 2 --batch 500 # repeats only
```

## All versions

| Version | Seasons/s | Speedup vs NumPy | Notes |
|---|---|---|---|
| NumPy baseline | 2,066 | 1.0x | single thread, pinned to a performance core |
| C++ (single thread) | - | - | Phase 2 |
| C++ + OpenMP | - | - | Phase 2 |
| CUDA | - | - | Phase 3 |
