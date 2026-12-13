# CFB Season Simulator (Python -> C++ -> CUDA)

Goal: A Monte Carlo college football season simulator that estimates conference
title and College Football Playoff odds by simulating the season millions of times,
then speeds it up in stages: Python/NumPy baseline -> C++ with OpenMP -> CUDA on GPU.
The main deliverable is a fair benchmark: speedups vs a vectorized NumPy baseline,
the effect of each optimization, and proof that all versions give statistically
matching results.

Data: CollegeFootballData.com API (key in .env as CFBD_API_KEY, never committed),
for schedules, results, and team ratings.

Hardware: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Windows. CUDA toolkit not
installed yet; we'll set it up at the CUDA phase. Benchmarks should run plugged in,
repeated several times, reporting the median.

Repo: https://github.com/BraydenWhitfield/cfb-season-sim.git

Working style:
- I'm a student building this to learn GPU programming for systems/hardware roles.
- Explain concepts and your plan before writing code. Keep steps small.
- I write the core simulation logic and the CUDA kernels myself. You set up
  tooling, tests, benchmarks, and data loading, review my code, and give hints
  when I ask. Don't write those core pieces unless I explicitly ask.
- Record benchmark numbers (time, simulations/sec, hardware) for every version.

Git:
- Always work on a feature branch and open a pull request into main; never commit
  directly to main. I review and merge PRs myself.
- Commit messages describe the change only.

## Status (updated 2026-12-13)

Phases 1-3 are complete: Python/NumPy, C++/OpenMP, and CUDA (kernel,
verification, three optimization rounds), and all three are benchmarked by the
harness (PR 8), and the README write-up and 2025 backtest
(docs/backtest.md) are done.

Benchmark: 2025 preseason snapshot `2025_A_w00` (878 games/season), rule `sor`,
i7-13800H + RTX 4050 Laptop GPU (6 GB, cc 8.9, 20 SMs), plugged in, median of
repeats. Details: docs/benchmarks.md (all versions, size sweep, plot),
docs/cuda.md (GPU design and optimization rounds).

| Version | Seasons/s | vs NumPy |
|---|---|---|
| NumPy baseline (1 thread, pinned) | 2,066 | 1.0x |
| C++ single thread (pinned) | 3,716 | 1.8x |
| C++ + OpenMP, 20 threads, 1M seasons | 38,581 | 18.7x |
| CUDA end-to-end, 1M seasons (harness) | 863,911 | 418x (22.4x C++) |
| CUDA kernel-only, same runs | 865,341 | 419x |

CPU rows are each version's best sustained median; the same-session size sweep
(1k-10M, `bench/plot_throughput.py`) ran the CPU versions slower (NumPy 1,895,
C++ 37,297 at 1M), so it gives 456x / 23.2x. Headline speedups use the
conservative figures. CUDA end-to-end = setup + launches + tally download
after load and warm-up; overhead outside the kernels is ~2 ms per 1M seasons.
Laptop GPU wake-up adds 0.1-1.6 s to a process's first CUDA call (depends on
idle time); reported as cold start, not in the throughput numbers.

Phase 1 decisions:
- Possession-level game model; ratings option A (prior-year SP+, shrunk) for
  backtests, option E (final SP+) only as a labeled hindsight benchmark.
- Committee stand-in rule `sor` (chosen on 2024, reported on 2025).
- Reference: `season_ref.py` (plain Python, the oracle). Correctness reference:
  `bench/results/odds_numpy_2025_A_w00_1M.csv`.

Phase 2 decisions (docs/cpp.md):
- Native Windows toolchain for C++ and CUDA: VS 2022 Build Tools (MSVC 19.44),
  CMake + Ninja; build with `python -m cfbsim.cpp build`.
- Standalone `cfbsim.exe` reading snapshot folders, launched by the same
  harness (`bench/run_bench.py --impl cpp`).
- Verification mode: C++ is bit-exact with Python given the same draws.
  Requires `/fp:precise` (no fast-math/FMA), Python's order of operations, and
  the DLL C runtime (`/MD`): the static runtime's `erf` differs in the last bit.
- Fast mode: Philox4x32-10, stream (seed, season), draw n = slot*73 + k, laid
  out like cuRAND's curand_init(seed, season, 0). Integer thresholds
  `ceil(p * 2^32)`, exactly equivalent to `u * 2^-32 < p`, so `cfbsim.philox`
  + `season_ref` reproduce fast mode season for season.
- OpenMP: parallel over 256-season chunks, `schedule(dynamic)` (+9% over static
  on the hybrid CPU), per-thread scratch and tallies; identical results for any
  thread count.
- Statistical check: `python -m cfbsim.compare_odds` (Bonferroni z-tests vs the
  NumPy 1M reference; power check with home field 3.5 must fail). C++ 1M run
  passes (max |z| 3.70 < 4.36).

Phase 3 decisions (docs/cuda.md):
- Who writes what: for Phase 3 the user decided Claude writes all code,
  kernels included (overriding the split under Working style). After each PR,
  Claude gives a line-by-line walkthrough of the GPU-specific parts
  (thread-to-season mapping, memory layout, race-free tallies, divergence)
  before the user merges.
- Toolchain: CUDA 13.1.1 (nvcc 13.1.115, driver 591.55 kept), sm_89, static
  cudart, `--fmad=false` (bit-exact doubles), `-lineinfo`, host flags
  `/fp:precise /MD`. Separate `cfbsim_cuda.exe` (same CMake project), launched
  via `cfbsim.cpp.run_sims(..., impl="cuda")`. Nsight Compute 2025.4.1 is not
  on PATH (`C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.4.1\ncu.bat`).
- Shared code: `CFB_HD` (`__host__ __device__`) on philox.hpp and game.hpp, so
  the GPU runs the same `play_game_t` as the CPU.
- Kernel: one thread per season; per-thread scratch in local memory; the
  league in a `__grid_constant__` struct of device pointers. Tallies: shared
  per-block counters (shared `atomicAdd` for sparse events, `__reduce_add_sync`
  + one atomic per warp for wins), then one 64-bit global `atomicAdd` per
  (field, team). Launched in batches because of the Windows watchdog.
- Verification: no season-level run with Python draws on the GPU (decided).
  Instead: GPU `--verify-games` identical to Python at game level; fast mode
  identical to C++ season for season; 1M seed 1 counts and odds files
  byte-identical to the C++ run; `compare_odds` pass; compute-sanitizer
  (racecheck, memcheck, synccheck, initcheck) clean. pytest: 267 tests.
- Size sweep for PR 8: 1k, 10k, 100k, 1M for all three; 10M for C++ and CUDA
  only.

Optimization rounds (limit of 3 reached; no more rounds). Each was one change,
profiled with Nsight Compute, kept only if faster in alternating A/B runs and
exact. Summaries in `bench/results/ncu/`.
1. Draws in registers (+2.6%, 620k -> 636k): a game's random numbers were
   kept in an indexed buffer, which forces local memory (registers can't be
   indexed at run time). A one-block Philox cache in four named variables cut
   local loads 48% and memory stalls 75%. Most of the gain was lost to
   divergence: each thread refills the Philox cache at a different moment, so
   the warp runs the 10-round Philox loop once per subset (active lanes
   19.7 -> 13.9 of 32, instructions +37%). Registers also rose 66 -> 104, so
   occupancy fell 58% -> 33%.
2. Committee-sort keys next to team ids (+1.8%, 632k -> 643k): replaced the
   planned divergence round because memory was still the top stall reason
   (rule agreed in advance). Sorting `(key, team)` pairs removed a dependent
   load chain; local loads -35%.
3. Launch configuration (+33.9%, 648k -> 867k): `__maxnreg__(64)` raised
   occupancy 33% -> 67% (56-72 registers is a plateau; below 56 spills in the
   inner loops cost more than the extra warps hide, and 100% occupancy at 32
   registers is slower than 33% at 104). Block size only matters through
   occupancy. Batch 65,536 -> 262,144: 20,480 seasons run at once, so small
   batches end with a partly empty last wave and pay launch overhead more
   often. 262,144 takes ~0.3 s per launch; the Windows watchdog kills kernels
   after ~2 s, so larger batches (524,288 = 0.6 s, +2%) were not worth the
   reduced headroom.
Lesson across rounds: rounds 1-2 removed memory traffic but bought little on
their own; round 3 turned it into throughput by running more warps to hide
the remaining latency.

Measurement rules:
- Plugged in, lid open, median of repeats.
- Nsight Compute locks the SM clock to base (1.78 GHz) by default, which
  shifts the balance between instructions and memory latency: round 1 looked
  15% slower at base clocks yet was faster in real runs. Profile with
  `--clocks base` and `--clocks none`; decide on real runs.
- Thermal drift: the same build measured 20 minutes apart differed by 2%.
  Compare builds with alternating A/B runs (`tools/ncu_report.py ab`, 6 pairs).
- Stall samples land on the instruction that waits, not the one that loads;
  find traffic sources with the source page's local-memory sector counts.

Future work (documented in docs/cuda.md, not done):
- Committee sort: insertion sort over all 136 FBS teams, though only the top
  ~30 matter; a partial selection would remove most remaining local traffic.
  Must be done in C++ too to keep the benchmark fair.
- Warp divergence on the score branch / Philox refill (13.9 of 32 lanes
  active): generate a game's blocks in lockstep, mask the possession loop.
- 8-bit scratch counters (~3% of traffic); shared tallies sized to the league
  (dynamic shared memory) to lift the 12-blocks-per-SM cap for small blocks.
- Single-thread C++ tuning (branchy possession loop, Philox cost).

Next steps: none planned; candidates are the future-work items above, transfer
adjustments to the ratings, and the 2026 season.
