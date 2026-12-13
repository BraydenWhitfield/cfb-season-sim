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
No fast-math: verification mode (next PR) must reproduce NumPy's results bit
for bit, which rules out reordering floating-point math or fusing `a*b+c` into
one FMA instruction (VS 2022 does not fuse unless `/fp:contract` is given). The
C runtime is linked statically, so the exe runs without MSVC on PATH. The
program reports its compiler and flags (`--build-info`) so benchmarks can
record them.

## Layout

```
cpp/
  CMakeLists.txt
  src/
    main.cpp        command line: --snapshot, --dump-snapshot, --build-info,
                    --game-params, --verify-games
    snapshot.hpp/.cpp   Snapshot (struct of arrays) and load_snapshot()
    game.hpp/.cpp   game model: GameParams, DrawLayout, prepare_matchup, play_game
    verify.hpp/.cpp verification mode: simulate games from Python's draw lists
    csv.hpp/.cpp    CSV reader (header row, RFC 4180 quoting, \n or \r\n)
    json.hpp/.cpp   JSON reader for meta.json
    build_info.hpp.in   compiler/flags, filled in by CMake
src/cfbsim/cpp.py   find MSVC, build, run; write/read verification files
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
