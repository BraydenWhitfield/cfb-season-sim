# Benchmarks

Raw data: `bench/results/benchmarks.csv` (one row per measurement), full
records in `bench/results/runs/*.json`. Harness: `bench/run_bench.py`.

## Setup

| | |
|---|---|
| CPU | 13th Gen Intel Core i7-13800H (6 performance + 8 efficiency cores, 20 threads) |
| RAM | 31.8 GiB |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB, compute capability 8.9, 20 SMs), driver 591.55 |
| OS | Windows 11 (10.0.26300) |
| Software | Python 3.13.15, NumPy 2.5.5 (OpenBLAS 0.3.34); C++: MSVC 19.44 (VS 2022 17.14), `/O2 /fp:precise /openmp`, OpenMP 2.0; CUDA: nvcc 13.1.115, `sm_89 --fmad=false`, host `/fp:precise /MD` |
| Conditions | plugged in, Windows "Balanced" power plan, single-threaded runs pinned to logical CPU 0 (a performance core), machine kept awake during runs |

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
single batch. All three versions side by side, measured in one session:
[All versions: throughput vs number of seasons](#all-versions-throughput-vs-number-of-seasons).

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

## C++ and C++ + OpenMP (Phase 2)

Same workload, snapshot and rule. Fast mode: Philox4x32-10 random numbers and
integer thresholds ([cpp.md](cpp.md#fast-mode-and-openmp)). All C++ numbers
are from commit `386068d` (clean tree), run `20261212-205300`.

**Method.** Each measurement is a fresh `cfbsim.exe` process. The snapshot
load is timed separately (about 0.01 s), then 1,000 untimed warm-up seasons
(which also start the OpenMP threads), then the timed season loop, measured by
the program itself. The whole process's wall time is recorded too
(`wall_s`). Single-threaded runs are pinned to CPU 0, like NumPy. Multi-threaded
runs are not pinned (Windows places the threads), and each waits 30 s first so
it starts from a similar temperature.

| Measure | Result |
|---|---|
| **Single thread (200k seasons x 5, median)** | **3,716 seasons/s** (53.8 s; range 53.1-55.0 s): **1.8x** NumPy |
| **All 20 threads (1M seasons x 5, median)** | **38,581 seasons/s** (25.9 s; range 25.5-26.9 s): **18.7x** NumPy, 10.4x C++ single thread |
| 1M seasons, single run (20 threads) | 24.9 s, 40,154 seasons/s |
| Peak memory | 6 MiB (1 thread) to 8 MiB (20 threads), vs 150 MiB for NumPy: no batch arrays, just a few KB of scratch per thread |
| Statistical check vs the NumPy 1M reference | **pass**: max \|z\| = 3.70 over 764 tests (Bonferroni cutoff 4.36), z mean +0.03, SD 0.96 |

Single-thread C++ is only 1.8x the vectorized NumPy version. NumPy already runs
its inner loops in compiled code over large arrays; the C++ version spends
most of its time on the 878 games per season, where every possession is a
random, unpredictable branch, plus about 9 Philox calls per game. Tuning the
single-thread code is a separate step (see "Open questions" below).

### Thread scaling

100,000 seasons, 3 repeats, chunk 256, dynamic schedule:

| Threads | Median | Seasons/s | Speedup vs 1 thread | Efficiency |
|---|---|---|---|---|
| 1 (pinned) | 26.82 s | 3,729 | 1.00x | 100% |
| 2 | 13.51 s | 7,401 | 1.98x | 99% |
| 4 | 6.84 s | 14,632 | 3.92x | 98% |
| 6 | 5.54 s | 18,056 | 4.84x | 81% |
| 8 | 4.65 s | 21,504 | 5.77x | 72% |
| 12 | 3.48 s | 28,715 | 7.70x | 64% |
| 16 | 2.75 s | 36,312 | 9.74x | 61% |
| 20 | 2.40 s | 41,695 | 11.18x | 56% |

Scaling is almost perfect up to 4 threads: the seasons are independent and
threads share nothing but the read-only League, so there is no locking. Beyond
that, efficiency falls, which is expected on this CPU rather than a sign of
contention:

- 20 "threads" are 6 performance cores with 2 hardware threads each, plus 8
  efficiency cores. Two hardware threads on one core share its execution units,
  and an E-core is slower than a P-core.
- A laptop has a shared power and heat budget: the more cores are busy, the
  lower each one's clock. The 6-thread point (81%) shows this before any core
  is shared.

So 11.2x on "20 threads" is closer to the hardware's real capacity than the
thread count suggests. (Attributing the loss exactly would need per-core
frequency counters; these are the likely causes, not measured ones.)

Heat also shows across run lengths: 100k seasons on 20 threads (2.4 s) run at
41,700 seasons/s, while the 1M runs (26 s at full load) average 38,600. The
headline number is the 1M median, the slower, sustained figure.

### Throughput vs number of seasons (20 threads)

| Seasons | Repeats | Season loop | Seasons/s | Whole process, cold start* |
|---|---|---|---|---|
| 1,000 | 5 | 0.121 s | 8,283 | 0.164 s |
| 10,000 | 5 | 0.267 s | 37,452 | 0.309 s |
| 100,000 | 3 | 2.419 s | 41,334 | 2.453 s |
| 1,000,000 | 5 | 25.92 s | 38,581 | (26.07 s, with warm-up) |

\* A separate run without warm-up: process start, snapshot load, thread
start-up and the season loop. The fixed cost is about 0.04 s.

Unlike NumPy (flat at about 2,050), C++ throughput depends on size. At 1,000
seasons there are only 4 chunks of 256 seasons, so at most 4 of the 20 threads
have any work, and the run lasts as long as one chunk on one core. From
10,000 seasons (40 chunks) on, all threads stay busy. Small runs would need
smaller chunks; the GPU will need many more seasons than this to fill
its thousands of threads.

### OpenMP scheduling

200,000 seasons, 20 threads, 3 repeats:

| Schedule | Chunk (seasons) | Median | Seasons/s | vs best |
|---|---|---|---|---|
| dynamic | 16 | 4.726 s | 42,318 | best |
| dynamic | 64 | 4.754 s | 42,072 | -0.6% |
| dynamic (default) | 256 | 4.770 s | 41,933 | -0.9% |
| dynamic | 1,024 | 4.978 s | 40,175 | -5.1% |
| dynamic | 4,096 | 5.321 s | 37,585 | -11.2% |
| static, round-robin | 256 | 5.147 s | 38,857 | -8.2% |
| static, one block per thread | 10,000 | 5.189 s | 38,541 | -8.9% |

- **Dynamic beats static by about 9%.** With static scheduling every thread
  gets the same amount of work, so the run waits for the slowest (E-core or
  shared) threads. With dynamic scheduling fast threads simply take more chunks.
- **Chunks must be small enough:** with 4,096-season chunks there are only 49
  work items for 20 threads, and the last round leaves most threads idle.
  Between 16 and 256 seasons the difference is under 1%, because each chunk is
  still milliseconds of work, so the cost of handing it out (one atomic
  counter update) is negligible. 256 stays the default.
- The static penalty is smaller than the P/E speed gap might suggest, likely
  because the threads are not pinned and Windows moves them between core types
  during the run.

### Effect of each C++ change

| Change | Effect | Source |
|---|---|---|
| Matchup probabilities precomputed once per snapshot (not per season) | part of the design from the start | PR 3 |
| Each game's 32 regulation numbers generated in one pass instead of through a one-block cache | 2,270 -> 3,544 seasons/s, one thread (+56%) | rough timing during development (PR 4) |
| OpenMP, 20 threads, dynamic schedule | 3,716 -> 38,581 seasons/s (10.4x) | this benchmark |
| Dynamic instead of static scheduling | +9% at 20 threads | this benchmark |

### Open questions for later

- **Single-thread speed.** Candidates: avoid branches in the possession loop
  (count `u < td` and `u < score` with arithmetic instead of `if`), generate
  only the possessions a game uses, and check how much time Philox takes. Each
  should be measured on its own, like the NumPy optimizations.
- **Small runs** would benefit from a chunk size based on the number of
  seasons and threads.

## CUDA (Phase 3)

Same workload, snapshot and rule; the same seasons as C++ fast mode (Philox
stream per season), one GPU thread per season ([cuda.md](cuda.md)). Build after
the three optimization rounds: blocks of 128 threads, at most 64 registers per
thread (67% theoretical occupancy), 262,144 seasons per kernel launch. Numbers
from commit `114c312` (clean tree), run `20261213-154659`.

**Method.** Each measurement is a fresh `cfbsim_cuda.exe` process. The snapshot
load is timed separately (about 0.003 s), then an untimed warm-up of 20,000
seasons (about one full wave of resident threads: 20 SMs x 1,024 threads),
which creates the CUDA context, pays the first-launch costs and wakes the GPU
from its idle clocks. Then the timed run, with two clocks:

- **End-to-end** (`median_s` in the CSV): allocate GPU memory and upload the
  league (0.6-3 ms), every kernel launch and its synchronization, and the
  download of the tallies. Measured by the host. This is the CUDA number
  compared with NumPy and C++, which are timed the same way (after load and
  warm-up, until the tallies are ready).
- **Kernel-only** (`kernel_s`): the sum of CUDA event times around each launch.

Runs wait 10 s first (`--gpu-cooldown`). A 10M run lasts 12 s, so the GPU
stays near its starting temperature.

| Measure | Result |
|---|---|
| **End-to-end, 1M seasons x 3, median** | **863,911 seasons/s** (1.158 s; range 1.156-1.162 s) |
| Kernel-only, same runs | 865,341 seasons/s (1.156 s): overhead outside the kernels 1.9 ms (0.2%) |
| 10M seasons x 3, end-to-end | 851,954 seasons/s (11.74 s; range 11.67-11.77 s) |
| **vs NumPy** | **418x** the NumPy baseline (2,066); 456x NumPy's 1M point in the same session |
| **vs C++ + OpenMP, 20 threads** | **22.4x** the C++ 1M median (38,581); 23.2x the same-session 1M point, 25.2x at 10M |
| Peak host memory | 113 MiB (CUDA runtime and driver; the simulation itself needs a few MB) |
| Counts vs the C++ 1M run (seed 1) | **byte-identical** (`counts_cuda_2025_A_w00_1M.csv` = `counts_cpp_...`) |
| Statistical check vs the NumPy 1M reference | **pass**: max \|z\| = 3.70 over 764 tests (cutoff 4.36), z mean +0.025, SD 0.96 (the same as C++, since the counts are identical) |

**Headline speedups use each CPU version's best sustained median** (NumPy
2,066 from 200k x 5 pinned; C++ 38,581 from 1M x 5), not the same-session
sweep points, which were slower (see below). Dividing by a slower baseline
would inflate the speedup, so the reported 418x and 22.4x are the
conservative figures.

**Transfers and launches cost almost nothing here.** The GPU's input is the
league tables, uploaded once per run, and its output is 7 counters per team,
downloaded once. All seasons are generated on the GPU from their
Philox stream, so no per-season data crosses PCIe. End-to-end is within 1.1-5.3 ms
of kernel-only at every size. Kernel time is the whole story; what limits it
is in [cuda.md](cuda.md) (occupancy, local memory, divergence).

### Cold start: the whole process

Without warm-up, 5 runs (3 at 100k):

| Seasons | End-to-end, no warm-up | Kernel-only | Whole process |
|---|---|---|---|
| 1,000 | 0.038 s | 0.037 s | 1.71 s |
| 10,000 | 0.045 s | 0.044 s | 1.73 s |
| 100,000 | 0.149 s | 0.148 s | 1.83 s |

- **First launch: about 25 ms** (1k seasons: 37 ms of kernel time instead of
  13 ms warm): loading the kernel module and allocating local memory for every
  resident thread. The warm-up absorbs this in the main measurements.
- **Process start-up: 0.1 to 1.6 s, depending on how long the GPU was idle.**
  On this laptop the discrete GPU powers down when idle (hybrid graphics). The
  first CUDA call of a process (`cfbsim_cuda --device-info`, nothing else):

  | GPU idle before the call | Time |
  |---|---|
  | none (back to back) | 0.11 s |
  | 1-5 s | 0.63 s |
  | 10 s or more | 1.65 s |

  The 10 s cooldown before each run means every whole-process time above
  includes the full wake-up. On a desktop GPU or a server this cost is
  mostly gone; it is a laptop power-management effect, not CUDA itself.
- **Whole process vs C++.** A one-off run on an idle GPU costs about 1.7 s
  before the first season; C++ starts in about 0.04 s. Counting that, CUDA
  overtakes C++ (20 threads) at roughly 65,000 seasons
  (1.7 + N/860k = 0.04 + N/38k). With the GPU already awake (0.15 s), the
  crossover is about 4,000 seasons. At 1M seasons the whole process,
  including the full wake-up and the warm-up, takes 2.95 s on the GPU vs
  26.95 s for C++ (median `wall_s` in the sweep).

### Why small runs are slow on the GPU

At 1,000 seasons the GPU runs at 72k seasons/s, 12x below its plateau. One
thread simulates a whole season (878 games, serially), which takes about 13 ms.
1,000 seasons are 8 blocks of 128 threads on 8 of the 20 SMs, so the run lasts
one season's time, whatever the number of seasons. The GPU holds 20,480
seasons at once (20 SMs x 8 blocks x 128); the curve flattens once there are
several waves of them (100k seasons = 5 waves: 811k/s; 1M = 4 launches of 13
waves: 864k/s). At 10M throughput is 1.4% lower than at 1M (12 s runs vs
1.2 s), a small sustained-load effect next to the CPU's (C++: -9% from 1M to 10M).

## All versions: throughput vs number of seasons

![Throughput vs number of seasons, log-log](img/throughput.png)

Size sweep, all three versions in one session (2026-12-13, commit `114c312`,
runs `20261213-154659` CUDA, `20261213-155416` C++, `20261213-162012` NumPy,
in that order). Medians in seasons/s; 5 repeats at 1k and 10k, 3 from 100k.
Plot: `python bench/plot_throughput.py`.

| Seasons | NumPy (1 thread) | C++ (20 threads) | CUDA end-to-end | CUDA kernel-only | CUDA vs NumPy | CUDA vs C++ |
|---|---|---|---|---|---|---|
| 1,000 | 1,877 | 7,490 | 72,401 | 79,622 | 39x | 9.7x |
| 10,000 | 1,837 | 36,124 | 493,557 | 522,956 | 269x | 13.7x |
| 100,000 | 1,818 | 39,630 | 811,462 | 818,474 | 446x | 20.5x |
| 1,000,000 | 1,895 | 37,297 | 863,911 | 865,341 | 456x | 23.2x |
| 10,000,000 | - | 33,777 | 851,954 | 852,336 | - | 25.2x |

Median times: NumPy 0.533 s, 5.44 s, 55.0 s, 528 s; C++ 0.134 s, 0.277 s,
2.52 s, 26.8 s, 296 s; CUDA 0.0138 s, 0.0203 s, 0.123 s, 1.158 s, 11.74 s.

- **The shapes differ.** NumPy is flat (no fixed cost beyond one batch). C++
  is flat from 10k seasons (40 chunks for 20 threads). CUDA needs about 100k
  seasons (5 waves of resident threads) to reach its plateau.
- **The CPU versions ran slower than in their own suites.** NumPy measured
  1,895 at 1M (vs 2,025 single and 2,066 sustained on 2026-12-12); C++ 37,297
  (vs 38,581). NumPy also ran right after 25 minutes of C++ at full load,
  and its 10k and 100k spreads are wide (e.g. 52.7-58.2 s), so heat and
  background load are the likely causes. That is why the headline speedups
  use the earlier, faster medians.
- **C++ loses 9% from 1M to 10M** (37,297 -> 33,777): each 10M run is 5
  minutes at full load on all cores, and the laptop lowers clocks as it heats.
  The three 10M runs got faster in order (300 s, 296 s, 288 s), so the
  cooldown between them did not fully reset the temperature either.
- The CSV marks the C++ and NumPy sweep rows `dirty = True`. The code was the
  clean commit `114c312`; the flag came from `bench/results/benchmarks.csv`
  itself, which the CUDA suite had just appended to. The check now ignores
  `bench/results/`.

## Correctness reference

`bench/results/odds_numpy_2025_A_w00_1M.csv` holds every FBS team's odds from
the 1M-season run, with standard errors (e.g. Ohio State: CFP 79.64% +/- 0.04).
The C++ and CUDA versions must match it statistically, and must match the
reference exactly in verification mode.

The C++ 1M run's odds and raw tallies are in
`bench/results/odds_cpp_2025_A_w00_1M.csv` and `counts_cpp_2025_A_w00_1M.csv`
(Ohio State: CFP 79.68% +/- 0.04, vs 79.64% for NumPy). They match the NumPy reference statistically
(`python -m cfbsim.compare_odds`, max |z| 3.70 < 4.36). The counts file
includes `wins_sq_sum`, so it can serve as a second reference for CUDA.

The CUDA 1M run (`odds_cuda_2025_A_w00_1M.csv`, `counts_cuda_2025_A_w00_1M.csv`)
uses the same seed and seasons as the C++ run, and its counts file is
byte-identical to the C++ one: both pass the check against NumPy with the
same max |z| of 3.70.

## Excluded measurement

The first run's 200k repeats were invalid. Windows entered Modern Standby
(16:42:53-17:30:06) while the laptop was plugged in, and repeat 2 took
2,826.8 s instead of about 97 s. The row is kept in
`bench/results/invalid.csv` and marked in its run JSON. It was remeasured with
the harness keeping Windows awake (`SetThreadExecutionState`). Closing the
laptop lid would still sleep it.

## Reproduce

```
python bench/run_bench.py                       # NumPy full suite, about 30 min
python bench/run_bench.py --steps 2 --batch 500 # NumPy repeats only
python bench/run_bench.py --impl cpp            # C++ full suite, about 45 min
python bench/run_bench.py --impl cpp --steps 1,2 # C++ single thread + all cores only
python bench/run_bench.py --impl cuda           # CUDA full suite (sweep, 1M check, cold start), about 6 min
python bench/run_bench.py --impl cpp --suite sweep    # C++ size sweep incl. 10M, about 25 min
python bench/run_bench.py --suite sweep --batch 500   # NumPy size sweep, about 35 min
python bench/plot_throughput.py                 # docs/img/throughput.png from the latest sweeps
```

Use the project's virtual environment (`.venv`): the benchmarks above ran with
NumPy 2.5.5.

## All versions

| Version | Seasons/s | Speedup vs NumPy | Notes |
|---|---|---|---|
| NumPy baseline | 2,066 | 1.0x | single thread, pinned to a performance core; 150 MiB |
| C++ (single thread) | 3,716 | 1.8x | pinned to a performance core; 6 MiB |
| C++ + OpenMP | 38,581 | 18.7x | 20 threads (6 P-cores x 2 + 8 E-cores), 1M seasons sustained; 8 MiB |
| **CUDA (end-to-end)** | **863,911** | **418x** | 1M seasons x 3; **22.4x** C++ + OpenMP; blocks of 128, 64 registers; 113 MiB host (CUDA runtime) |
| CUDA (kernel-only) | 865,341 | 419x | same runs: transfers and launches add 1.9 ms per 1M seasons |

Each CPU row is that version's best sustained median (its own suite). The
same-session size sweep above gives 456x and 23.2x at 1M.
