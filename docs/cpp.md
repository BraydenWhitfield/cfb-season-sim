# C++ simulator (Phase 2)

A standalone program, `cfbsim.exe`, that reads the same snapshot folders as the
Python version and (in later PRs) writes the same odds table. The benchmark
harness launches it as a subprocess, so Python, C++ and CUDA are timed the same
way.

## Toolchain (native Windows, kept for Phase 3)

| tool | version | installed with |
|---|---|---|
| MSVC (VS 2022 Build Tools, "Desktop development with C++") | 17.14 / cl 19.44 | `winget install Microsoft.VisualStudio.2022.BuildTools` |
| CMake | 4.4.4 | `winget install Kitware.CMake` |
| Ninja | 1.13.2 | `winget install Ninja-build.Ninja` |

VS 2022 (MSVC 193x/194x) is a supported host compiler for CUDA 13.1, the
newest CUDA the installed driver supports, so the same setup carries into
Phase 3.

## Building

```powershell
python -m cfbsim.cpp build     # -> build/cpp/cfbsim.exe (Release)
python -m cfbsim.cpp info      # compiler, build type and flags
build\cpp\cfbsim.exe --snapshot data\snapshots\2025_A_w00
```

MSVC only works inside a "Developer" environment set up by `vcvars64.bat`.
`cfbsim.cpp.build()` finds Visual Studio with `vswhere`, captures that
environment, and runs CMake + Ninja inside it, so this works from any
terminal. To use `cl` or `cmake` by hand, open **Developer PowerShell for VS
2022** instead. `pytest` builds the program automatically (Ninja recompiles
only changed files) and skips the C++ tests if no toolchain is installed.

Compiler flags (`cpp/CMakeLists.txt`): C++20, `/O2 /Ob2 /DNDEBUG` (CMake's
Release defaults), `/W4 /permissive- /utf-8`, and an explicit `/fp:precise`.
No fast-math: verification mode must reproduce Python's results bit for bit,
which rules out reordering floating-point math or fusing `a*b+c` into one FMA
instruction (VS 2022 does not fuse unless `/fp:contract` is given). The C
runtime is linked as a DLL (`/MD`, MSVC's default): its `erf` is the one
Python uses, while the static library's differs in the last bit (see
[Season pipeline](#season-pipeline-and-verification-mode)). The runtime DLLs
(`vcruntime140.dll`, `msvcp140.dll`, and `vcomp140.dll` for OpenMP) are in
System32, installed with the Build Tools / VC++ redistributable. The program
reports its compiler and flags (`--build-info`) so benchmarks can record them.

## Layout

```
cpp/
  CMakeLists.txt
  src/
    main.cpp        command line (all modes; see the comment at the top)
    snapshot.hpp/.cpp   Snapshot (struct of arrays) and load_snapshot()
    game.hpp/.cpp   game model: GameParams, DrawLayout, prepare_matchup, play_game
                    (in the header, CFB_HD: shared with the CUDA program)
    hd.hpp          CFB_HD = __host__ __device__ under nvcc, empty otherwise
    league.hpp/.cpp League: per-snapshot tables (counted games, members, SOR benchmark)
    season.hpp/.cpp simulate_season (template over the draw source), Counts
    verify.hpp/.cpp verification mode: games or whole seasons from Python's draws
    philox.hpp      Philox4x32-10 counter-based generator, per-season streams (CFB_HD)
    run.hpp/.cpp    fast mode: OpenMP over seasons, per-thread tallies
    output.hpp/.cpp odds CSV (Python's format), raw counts CSV, season outcomes
    csv.hpp/.cpp    CSV reader (header row, RFC 4180 quoting, \n or \r\n)
    json.hpp/.cpp   JSON reader for meta.json
    build_info.hpp.in   compiler/flags, filled in by CMake
src/cfbsim/cpp.py   find MSVC, build, run; write/read verification files; run_sims()
src/cfbsim/philox.py         the same Philox streams in NumPy (independent check)
src/cfbsim/compare_odds.py   statistical comparison of two odds/counts files
```

Everything except `main.cpp` is in the static library `cfbcore`, so later test
programs can link it.

## Snapshot loader

`cfb::load_snapshot(dir)` is the C++ twin of `cfbsim.data.load.load_snapshot`:
one `std::vector` per column (struct of arrays), the same field names, and the
same meta values (national averages, home field, `last_regular_week`).
Flags are `std::uint8_t`, not `bool`, because `std::vector<bool>` is bit-packed
and has no plain pointer to pass to other code or copy to the GPU.

Numbers are parsed with `std::from_chars`, which rounds correctly, so every
rating is the exact same double that Python reads. The loader also checks what
the simulator will rely on without further checks: ids are 0..n-1 in order,
and every team and conference id is in range. Errors name the file, line and
column (for example `teams.csv line 6, column 'off': expected a number, got
'abc'`).

**Test** (`tests/test_cpp_loader.py`): for every committed snapshot,
`cfbsim --dump-snapshot` writes all loaded arrays (doubles in shortest
round-trip form) and the test compares them to Python's loader with `==`, not
a tolerance. A deliberate bug that rounded ratings to `float` made all six
snapshot comparisons fail. Other tests cover quoted names with commas, UTF-8
names, `\r\n` files, and each kind of rejected input.

## Game model and verification mode

`cpp/src/game.cpp` is a line-by-line port of `src/cfbsim/game.py`
([game_model.md](game_model.md)), in two steps:

- `prepare_matchup(home, away, neutral, params)` does all the floating-point
  math once per game: expected points, then each team's thresholds for a
  uniform draw `u`: TD if `u < td`, FG if `u < score`, the raised
  `late_score` for the final possession when trailing by 3, and the overtime
  and two-point thresholds.
- `play_game(matchup, draws, params)` only compares the 73 draws (layout in
  `DrawLayout`) against those thresholds and adds up points.

Keeping the math out of the per-game loop is faster, and it is the split that
fast mode (PR 4) needs: there the thresholds become 32-bit integers and the
draws come from a counter-based generator, with no change to the model.
`GameParams` has the same fields and defaults as Python's, and
`GameParams::from_meta` reads the snapshot's averages and home field;
`cfbsim --game-params [--snapshot DIR]` prints them and a test compares them
to Python's.

**Bit-exact by construction.** Every expression keeps `game.py`'s order of
operations: floating-point addition is not associative, so
`off + (def - avg) + st` and `off + def - avg + st` can differ in the last bit.
Under `/fp:precise` MSVC evaluates each operation in IEEE double exactly as
written, which is what Python does.

**Verification mode.** Python writes a binary file of games (both teams'
ratings, neutral flag, all parameters, and each game's 73 draws);
`cfbsim --verify-games IN --out OUT` simulates them and writes the scores and
overtime rounds (formats in `verify.hpp`, Python side in `cfbsim.cpp`). Draws
outside [0, 1) are rejected, since a draw of 1.0 would produce a 16th
possession and read past the game's draws.

**Tests** (`tests/test_cpp_game.py`): all results must be identical to
`game.simulate_game` on

- 20,000 random matchups (ratings from far below to far above average);
- 20,000 even matchups (lots of overtime and two-point rounds);
- the hand-built "trailing by 3, then 20 scoreless OT rounds and a coin flip" game;
- 20,000 games whose draws all sit **exactly on a probability threshold or one
  double below it**, plus 10,000 such games with lopsided teams and
  non-default parameters, so both clips (`min_expected`, `max_score_prob`)
  are hit;
- non-default parameters that change the draw layout;
- 5x the 2025 schedule with the snapshot's parameters;
- draws of 0.0 and the largest double below 1.0.

**Mutation checks.** Each change below was made on purpose and the tests were
run (all were then reverted):

| change | caught by |
|---|---|
| `off + def - avg + st` instead of `off + (def - avg) + st` | threshold tests |
| cap computed as `x * (7+3r) / (1+r)` instead of `x / (1+r) * (7+3r)` | clip test only (with the default constants both orders round to the same double, so the clip test uses constants where they differ) |
| `u <= td` instead of `u < td` | threshold tests |
| overtime FG threshold rewritten algebraically | threshold tests |
| trailing-by-3 rule removed | 8 tests |
| compiled with `/fp:fast /arch:AVX2` (allows FMA and reordering) | threshold tests |

The random-draw tests alone miss the one-ulp changes: a random draw almost
never lands within one ulp of a threshold. That is why the threshold tests
exist, and why fast-math is off.

## Season pipeline and verification mode

`cpp/src/season.cpp` ports `src/cfbsim/season_ref.py`
([season_rules.md](season_rules.md)): regular season, records, conference
standings, title games, committee ranking (`sor` or `losses`), CFP field,
playoff. Per-team tallies (`Counts`) match `season_ref.Counts`.

**`League`** (`league.cpp`) holds everything that is the same in every
season, built once from the snapshot: counted games (week <= selection week),
conference member lists, the SOR benchmark tables `bench_p` and
`bench_exp_reg`, and a **precomputed `Matchup` for every regular-season
game**: the game model's probability math for 878 games happens once, not once
per season. Title-game and playoff matchups depend on the season, so they are
prepared when played.

**Matching Python's rules exactly:**

- Win percentages are compared as exact fractions by cross-multiplying
  integers (`a/b > c/d` iff `a*d > c*b`), like Python's `Fraction`; 0 games
  is 1/2.
- Head-to-head counts are stored only for pairs in the same conference (the
  only pairs the tiebreaker looks up), in one flat buffer with an m x m block
  per conference.
- Every sort is a `std::stable_sort` starting from ascending team id, so the
  order matches Python's `sorted()` even if every key ties.
- SOR = `wins - bench_exp_reg - ccg_p`, in that order of operations.

**Draw source.** `simulate_season` is a template over where its random
numbers come from: an object with `regular(g, matchup)`, `title(c, matchup)`,
`playoff(slot, matchup)` and `tiebreak(t)`. Verification mode uses
`ExactSeasonDraws` (views into Python's `SeasonDraws`); fast mode (PR 4) adds a
Philox source without touching the pipeline. Scratch buffers live in a
`SeasonWork` that is allocated once and reused, so the season loop never
allocates memory; each OpenMP thread will own one.

**Verification mode.** `cfbsim --snapshot DIR --verify-seasons DRAWS --rule
sor|losses --out OUT` reads `SeasonDraws` exported by Python (one season at a
time, so files of any size work), and writes every season's outcome plus the
tallies. `cfbsim --snapshot DIR --dump-league F` writes the League's derived
tables. File formats are in `verify.hpp`; the Python side is
`cfbsim.cpp.verify_seasons` / `dump_league`, and
`cfbsim.data.load.save_snapshot` writes modified or synthetic leagues to
folders the C++ program can read.

**`erf`: static vs DLL C runtime.** The SOR benchmark uses the normal CDF,
`0.5 * (1 + erf(x / sqrt 2))`. With the C runtime linked statically, 1-ulp
differences from Python appeared in `bench_p`. Python's `math.erf` is the
`erf` in Windows' `ucrtbase.dll` (identical on 200,000 inputs), but the
static runtime library has a different `erf` that disagrees in the last bit
for about 10% of inputs. Linking the runtime as a DLL makes C++ call the same
function as Python, and the tables are now bit-identical. One consequence:
results are exact against Python *on the same machine*; another Windows build
could ship a different `ucrtbase.dll` (for both programs alike).

**Tests** (`tests/test_cpp_season.py`). Every season's regular-season wins,
finalists, champions, seeds and national champion, plus the tallies, must
equal `simulate_season`'s:

- League tables (selection week, counted games, members, `bench_rating`,
  `bench_p`, `bench_exp_reg`) on three snapshots, compared with `==`;
- 2025 preseason, 60 seasons x both rules; 2025 and 2024 week-15 snapshots
  (all regular-season games played) and 2025 option E, 25 seasons x both rules;
- the 2025 schedule with the first 400 games fixed to made-up results;
- every rating tied (the random tiebreak decides);
- three synthetic leagues built to stress the tiebreakers (integer ratings
  with many exact ties, conferences with and without title games, at a neutral
  site or not, too small to crown a champion, independents, a game after
  selection week), with none, half, or all games played: 150 seasons x both
  rules each;
- rejected input: draws for another snapshot, a draw of 1.0, an unknown rule,
  a league with fewer than 12 FBS teams.

**Mutation checks** (each made on purpose, tests run, reverted). All were
caught:

| change | caught by |
|---|---|
| head-to-head key removed | 9 tests |
| head-to-head wins and losses swapped | 9 tests |
| 0 conference games counted as 0% instead of .500 | 4 tests |
| random tiebreak higher-first | only the tie-heavy tests (all ratings tied, synthetic) |
| title games always at a neutral site | 9 tests |
| title game left out of the committee record | 9 tests |
| SOR title-game sites swapped | 8 tests |
| SOR schedule sites swapped | 12 tests (incl. league tables) |
| 4 automatic bids instead of 5 | 6 tests |
| quarterfinal pairings wrong | 9 tests |
| first round at a neutral site | 9 tests |
| static C runtime (`erf` off by 1 ulp) | only the league-table test: no sampled season flipped |

## Fast mode and OpenMP

```powershell
build\cpp\cfbsim.exe --snapshot data\snapshots\2025_A_w00 --sims 1000000 --threads 20 `
    --odds odds.csv --counts counts.csv --timing timing.json
python -m cfbsim.compare_odds --ref bench\results\odds_numpy_2025_A_w00_1M.csv `
    --ref-sims 1000000 --cand counts.csv
```

Options: `--seed` (default 1), `--rule sor|losses`, `--threads` (default: all
20 logical processors), `--chunk` (seasons per work item, default 256),
`--home-field` (override, for power checks), `--season-out` (every season's
outcome, for tests). `--odds` writes the same table as Python's `season.py`
(byte-identical for the same tallies); `--counts` writes raw tallies including
`wins_sq_sum` for the statistics.

### Random numbers: Philox4x32-10

A normal generator (NumPy's PCG64, Mersenne Twister) is a sequence: number
1001 can only be computed after number 1000, so threads would need either a
shared generator (a bottleneck, and the order threads take numbers would
change the results) or separately seeded generators (results depend on how
seasons are split). **Philox is counter-based**: it is a keyed scrambling
function, `output = philox(counter, key)`, so any number can be computed
directly from its position.

- Season `s` uses stream `(seed, s)`: key = seed, counter = (block, s), where
  block = n / 4 (each call gives 4 x 32 bits). Number `n` of a season sits at
  the same place as Python's `SeasonDraws`: game slot j (regular games, then
  one per conference, then the 11 playoff games) owns numbers `j*73 ..
  j*73+72` in `DrawLayout` order, then one tiebreak number per team.
- A season's result therefore depends only on `(seed, s)`, never on which
  thread ran it or when.
- The layout copies cuRAND's `curand_init(seed, subsequence = s, offset = 0)`,
  so the CUDA version can produce the same numbers (confirmed in Phase 3, for
  any offset: [cuda.md](cuda.md#philox-on-the-gpu)).
- Verified against the Random123 known-answer vectors, and against an
  independent NumPy implementation (`cfbsim.philox`) for seeds and seasons
  above 2^32.
- A game generates its 32 regulation numbers in one pass (9 Philox calls);
  overtime numbers, needed in ~5% of games, are generated only if tied. Reading
  the numbers one at a time through a one-block cache was 56% slower
  (2,270 vs 3,544 seasons/s, one thread): a game reads position 0, then 31,
  then 1-30, which kept evicting blocks it still needed.

### Integer thresholds

Each probability `p` (TD, TD+FG, ...) becomes the integer `T = ceil(p * 2^32)`
once per matchup (`to_thresholds`; regular-season matchups are precomputed in
the League), and a 32-bit random number `u` scores if `u < T`. For integers,
`u < ceil(x)` exactly when `u < x`, and `p * 2^32` is exact in floating point,
so

    u < ceil(p * 2^32)   <=>   u * 2^-32 < p        (exactly, no rounding)

The possession count `floor(u * 5 / 2^32)` and "who has the ball last"
`u < 2^31` are exact for the same reason. So fast mode makes **exactly** the
decisions the double-precision model would make on the numbers `u * 2^-32`.
That turns into a strong test: `cfbsim.philox.fast_season_draws` builds a
`SeasonDraws` from the same Philox numbers, and `season_ref.simulate_season`
must reproduce every C++ fast-mode season (`tests/test_cpp_fast.py`). Integer
compares also avoid any float-rounding difference between the CPU and the GPU
in Phase 3. (`ceil`, not `floor`: `floor` would differ when `u` lands exactly
on `p * 2^32`, a 2^-32 chance per comparison that no sampled test would catch,
which is why the identity above is the specification.)

The game code is one template, `play_game_t`, used with `double` draws and
probabilities (verification mode) and with `uint32` draws and `uint64`
thresholds (fast mode).

### OpenMP: the concepts

- **Threads.** One process, several threads of execution sharing the same
  memory. The i7-13800H has 6 P-cores (2 threads each) and 8 E-cores: 20
  logical processors.
- **Parallel region.** `#pragma omp parallel` starts a team of threads; each
  runs the block. Variables declared inside the block are private to each
  thread; variables outside are shared.
- **Work sharing.** `#pragma omp for schedule(dynamic, 1)` splits a loop's
  iterations among the team. Here an iteration is a chunk of 256 seasons.
  `dynamic`: a thread that finishes takes the next chunk, so fast P-cores do
  more chunks than slow E-cores. A `static` split would give every thread the
  same number and leave the P-cores idle at the end. (MSVC implements OpenMP
  2.0, which needs a signed `int` loop counter: hence a loop over chunks.)
- **Race condition.** Two threads updating the same memory without
  coordination: `counts[t] += 1` is load, add, store, and two threads can both
  load the old value, so one increment is lost. As a mutation test, the threads
  were made to share one tally: the 2,000-season run reported 23,887 CFP spots
  instead of 24,000, and the totals changed with the thread count.
- **How races are avoided here.** The League is shared but read-only. Each
  thread creates its own `SeasonWork` (scratch buffers), `SeasonOutcome` and
  `Counts` inside the parallel region. When a thread's loop is done, its
  `Counts` is added to the total inside `#pragma omp critical` (one thread at a
  time). The tallies are integers, so the sum is the same in any order: **the
  results are identical for any thread count or chunk size** (tested with
  1, 2, 7 and 20 threads, chunks of 1, 17 and 256).
- **Per-thread random generators.** Not needed as such: the generator has no
  state to share, and each season makes its own `PhiloxStream`.

### Statistical comparison with the NumPy reference

Different generators cannot give identical numbers, so C++ fast mode is
compared statistically with the committed 1M-season NumPy run
(`bench/results/odds_numpy_2025_A_w00_1M.csv`), using `cfbsim.compare_odds`:

- For each FBS team and quantity (P(title game), P(conference title),
  P(CFP), P(bye), P(national title)), a two-proportion z-test; for mean wins,
  a z-test using the variance of each team's wins from the C++ counts.
- Pass if every |z| is below the Bonferroni cutoff for a family-wise false
  alarm rate of 1% (4.36 for 764 tests). Cells where neither run ever saw the
  event are skipped (52).
- **Power check:** the same comparison must fail for a slightly wrong model,
  home field 3.5 instead of 4.02 points.

| C++ run (2025_A_w00, sor, 20 threads) | max \|z\| | z mean / SD | \|z\| > 1.96 | result |
|---|---|---|---|---|
| 1M seasons, seed 7 | 3.10 | -0.01 / 0.96 | 3.3% | **pass** |
| 1M seasons, seed 7, home field 3.5 | 39.5 | +0.30 / 4.50 | 40.4% | **fail** (as it should) |

The tests repeat both at 200,000 seasons.

### Tests (`tests/test_cpp_fast.py`)

- Philox known-answer vectors (C++ and NumPy), and identical streams;
- the integer-threshold identity at the boundary;
- **exact**: every season and the tallies equal `season_ref.simulate_season`
  on the same Philox numbers: 2025 preseason (30 seasons x both rules), a
  home-field override, and two synthetic tie-heavy leagues (120 seasons x both
  rules), all run on 4 threads with 3-season chunks;
- identical results for 1/2/7/20 threads and chunk sizes 1/17/256; different
  seeds give different results; tallies add up (12 CFP spots, 4 byes, 9
  champions per season);
- the odds CSV is byte-identical to Python's writer for the same tallies;
- statistical match with the NumPy reference at 200k seasons, and the power
  check fails;
- bad arguments are rejected.

**Mutation checks**, all caught:

| change | caught by |
|---|---|
| Philox without the key schedule | known answers, streams, exact tests |
| season mixed into the key instead of the counter | streams, exact tests |
| possession count `u % 5` instead of `floor(u * 5 / 2^32)` | exact tests |
| tiebreak numbers read one slot late | exact test on the tie-heavy league only |
| overtime numbers shifted by one | exact tests |
| race: threads share one tally | thread-invariance, tallies, exact tests |
| race: threads share scratch buffers | 7 tests |

### Speed (rough, not the benchmark)

On the 2025 preseason snapshot: about 3,500 seasons/s on one thread and
37,000-39,000 seasons/s on 20 threads (1M seasons in ~27 s), against 2,066
for the NumPy baseline. The 878 regular-season games are about 95% of a
season's time (a season with every game already played runs at 41,000/s on one
thread). Proper benchmarks (pinned single thread, thread scaling, size sweep,
median of repeats) are the next PR.
