# CFB Season Simulator: Python → C++ → CUDA

A Monte Carlo simulator that plays out the entire college football season
(878 games, conference title games, a 12-team College Football Playoff
selection and bracket) millions of times to estimate every team's odds of
making the playoff or winning its conference. I built it three times, as
vectorized Python/NumPy, multithreaded C++/OpenMP and a CUDA GPU kernel, to
learn GPU programming and measure what each step buys. All three versions are
verified to produce the same results.

**On an RTX 4050 laptop GPU, CUDA simulates 863,911 seasons per second:
418x the NumPy baseline and 22.4x C++ on all 20 CPU threads.**
One million seasons take 1.2 s on the GPU, 26 s with C++ and about 8 minutes with NumPy.

![Throughput vs number of seasons: CUDA ~860k seasons/s, C++ ~38k, NumPy ~2k](docs/img/throughput.png)

| Version | Seasons/s | vs NumPy |
|---|---|---|
| NumPy (vectorized, 1 thread) | 2,066 | 1x |
| C++ (1 thread) | 3,716 | 1.8x |
| C++ + OpenMP (20 threads) | 38,581 | 18.7x |
| **CUDA, end-to-end** | **863,911** | **418x** |

Medians of repeated 1M-season runs, laptop plugged in (i7-13800H, RTX 4050
Laptop 6 GB). CUDA end-to-end includes GPU memory allocation and league
upload, every kernel launch and the result download; it excludes the snapshot
load and CUDA context creation (cold start, reported separately). Speedups divide by each CPU version's best measured
median, the conservative choice. Details: [docs/benchmarks.md](docs/benchmarks.md).

## How the simulator works

- **Drive-level game model.** Each team gets 11-15 possessions. Each one is
  a touchdown, field goal or empty drive, with odds set by the offense's SP+
  rating against the opposing defense, plus home field, an end-of-game
  field-goal decision and overtime. It is calibrated on 753 real 2025 games:
  margin noise SD 15.0 vs 15.1 real, overtime rate 5.0% vs 5.4%.
  [docs/game_model.md](docs/game_model.md)
- **Season pipeline.** Each season runs every regular-season game, then the
  conference standings with tiebreakers, 9 conference title games, a committee
  ranking of all 136 FBS teams, the 12-team field and an 11-game playoff. Only
  running totals are kept, never per-game results.
- **CFP rule (simplified).** The committee is stood in by a strength-of-record
  ranking: wins minus the wins a top-12 team would expect against the same
  schedule. The 5 best-ranked conference champions plus the next 7 teams make
  the field. The rule was chosen on 2024 and tested on 2025: given the real
  results, it picks 10 of the 12 real playoff teams.
  [docs/season_rules.md](docs/season_rules.md), [docs/cfp_validation.md](docs/cfp_validation.md)

## Correctness: every version is checked against the one before

1. **Python reference = NumPy, bit for bit.** A plain one-season-at-a-time
   Python simulator is the oracle. Given the same random numbers, the
   vectorized NumPy version produces identical seasons.
2. **Python = C++, bit for bit.** Given the same random numbers, C++ produces
   identical seasons. Getting there meant strict floating-point settings and
   matching Python's order of operations. It also uncovered that the static
   Windows C runtime's `erf` differs from Python's in the last bit, fixed by
   linking the DLL runtime.
3. **C++ = CUDA, bit for bit.** Both use the same counter-based random
   generator (Philox), so every simulated season is identical. A 1M-season
   run's output file is byte-identical across the two.
4. **Statistical match.** C++ and CUDA odds are tested against the 1M-season
   NumPy reference: 764 z-tests with a Bonferroni correction, max |z| 3.70 <
   4.36. A deliberately wrong model (home field changed) must fail, and does.

compute-sanitizer (race, memory, sync and init checks) is clean; 270 pytest tests.

## GPU optimization: three rounds, profiled

One GPU thread simulates one season. Each round was one change, profiled with
Nsight Compute and kept only if it was faster in alternating A/B runs and still
bit-exact. Starting point: 620k seasons/s.

1. **Registers vs local memory (+2.6%).** The plan was to shrink the record
   counters to 8 bits. Profiling showed they were only 3% of memory traffic, so
   **the planned target was wrong**. 48% came from a buffer of random numbers:
   arrays indexed at run time can't live in registers, so the compiler put it
   in slow local memory. Keeping the generator's output in four named
   variables cut memory stalls by 75%, but bought only 2.6%. Each thread now
   refilled the generator at a different moment, so warps diverged (13.9 of
   32 lanes active), and registers rose from 66 to 104, cutting occupancy from 58% to 33%.
2. **Sort keys next to the data (+1.8%).** Memory was still the top stall, so
   the pre-agreed fallback replaced the planned divergence round. The
   committee sort compared teams through a dependent load chain: load the
   team id, then its score. Sorting (score, team) pairs cut local loads 35%.
3. **Register cap vs occupancy (+33.9%, to 867k).** Capping the kernel at 64
   registers doubled occupancy from 33% to 67%, so the GPU had twice as many
   warps to switch between while others waited on memory. 100% occupancy (32
   registers) was slower than 33%: the spills land in the inner loops.
   Bigger launches (262,144 seasons) cut the partly empty last "wave" of
   threads and per-launch overhead, while staying far below the Windows
   watchdog's ~2 s kernel limit.

**Lesson:** rounds 1-2 removed memory traffic but gained little on their own.
Round 3 turned that into throughput by hiding the remaining latency with more
warps. Full write-up with profiles: [docs/cuda.md](docs/cuda.md#optimization-rounds).

## Measurement lessons

- **Profilers change the clock.** Nsight Compute locks the GPU to base clock
  by default. Round 1 looked 15% *slower* there but was faster at real clocks,
  because memory latency doesn't scale with the SM clock. Decisions were made
  on real runs.
- **Thermal drift.** The same build differed by 2% 20 minutes apart, and C++
  loses 9% on 5-minute full-load runs. Builds are compared in alternating A/B
  pairs, and headline numbers are medians of repeats.
- **Cold start.** The laptop powers the GPU down when idle. A process's first
  CUDA call takes 0.11 s if the GPU is awake and 1.65 s after 10 s idle,
  reported separately from throughput.
- **The GPU needs big jobs.** One season takes a thread ~13 ms, so at 1,000
  seasons the GPU is 12x below peak. Counting start-up, CUDA beats 20-thread
  C++ from ~65,000 seasons (idle GPU) or ~4,000 (GPU awake).

## 2025 backtest

Preseason odds from last year's ratings, compared with what happened
([docs/backtest.md](docs/backtest.md)):

- **Playoff odds carried real information.** The preseason top 4 (Ohio State,
  Ole Miss, Oregon, Alabama) all made the field, and 7 of the top 12 did.
  The Brier score was 33% better than a no-information baseline. Texas Tech,
  at 3.6%, was the biggest miss.
- **Conference title odds did not beat the baseline** (2 of 9 champions were
  preseason favorites). Last year's ratings miss roster turnover, which is the
  main limitation below.

## Limitations and future work

- **Laptop GPU.** An RTX 4050 Laptop (20 SMs) with power management and a
  Windows kernel time limit. Absolute numbers would differ on a desktop or
  data-center GPU.
- **Ratings (option A).** Last season's final SP+, shrunk toward average,
  with no transfers, recruiting or coaching changes.
- **Simplified CFP rule.** Strength of record stands in for the committee's
  judgment, and some multi-team tiebreakers are left out.
- **Future work:** a partial selection instead of a full committee sort
  (in C++ and CUDA, to keep the comparison fair); transfer-portal rating
  adjustments from my [CFB Moneyball](https://github.com/BraydenWhitfield/cfb-moneyball) project; odds for the 2026 season.

## Reproduce

Windows, Python 3.11+ (benchmarks used 3.13 and NumPy 2.5.5). C++ needs Visual
Studio 2022 Build Tools, CMake and Ninja ([docs/cpp.md](docs/cpp.md)); CUDA
needs the CUDA Toolkit 13.1 ([docs/cuda.md](docs/cuda.md)). Data comes from the
[CollegeFootballData.com](https://collegefootballdata.com) API (free key).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env                                  # then add your CFBD API key
pytest                                                  # builds C++/CUDA if the toolchains are present
python -m cfbsim.data.fetch --year 2024 --year 2025     # API calls only the first time (cached)
python -m cfbsim.data.snapshot --year 2025 --ratings A  # season files -> data/snapshots/
python -m cfbsim.season --snapshot data/snapshots/2025_A_w00 --sims 100000   # odds table (NumPy)
python -m cfbsim.cpp build                              # build/cpp/cfbsim.exe and cfbsim_cuda.exe
python bench/run_bench.py --impl cuda                   # benchmarks: --impl numpy|cpp|cuda, plugged in
python bench/plot_throughput.py                         # the plot above
python tools/backtest.py                                # 2025 backtest
```

More: [snapshot format](docs/snapshot_format.md) · [ratings](docs/ratings.md) ·
[NumPy baseline](docs/numpy_baseline.md) · [design](docs/design.md)

**Tech stack:** Python 3.13 · NumPy · C++20 · OpenMP · CUDA 13.1 (sm_89) ·
MSVC · CMake/Ninja · Nsight Compute · compute-sanitizer · pytest · matplotlib ·
CollegeFootballData API

**Author:** Brayden Whitfield

Built with Claude Code as an AI pair programmer; I directed the design, made the
key decisions, and reviewed every result.
