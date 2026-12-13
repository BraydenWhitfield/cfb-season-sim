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

Phase 1 (Python/NumPy) and Phase 2 (C++/OpenMP) are done. Next: Phase 3 (CUDA).

Benchmark: 2025 preseason snapshot `2025_A_w00` (878 games/season), rule `sor`,
i7-13800H, plugged in, median of repeats. Details: docs/benchmarks.md.

| Version | Seasons/s | vs NumPy |
|---|---|---|
| NumPy baseline (1 thread, pinned) | 2,066 | 1.0x |
| C++ single thread (pinned) | 3,716 | 1.8x |
| C++ + OpenMP, 20 threads, 1M seasons | 38,581 | 18.7x |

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
  + `season_ref` reproduce fast mode season for season. CUDA must use the same
  streams and thresholds.
- OpenMP: parallel over 256-season chunks, `schedule(dynamic)` (+9% over static
  on the hybrid CPU), per-thread scratch and tallies; identical results for any
  thread count.
- Statistical check: `python -m cfbsim.compare_odds` (Bonferroni z-tests vs the
  NumPy 1M reference; power check with home field 3.5 must fail). C++ 1M run
  passes (max |z| 3.70 < 4.36).

Open items:
- Single-thread C++ tuning (branchy possession loop, Philox cost), measured
  one change at a time.
- Phase 3: install CUDA Toolkit <= 13.1 (driver 591.55 supports up to 13.1;
  VS 2022 is a supported host compiler). The user writes the CUDA kernels.
