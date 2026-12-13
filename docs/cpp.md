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
    main.cpp        command line: --snapshot, --dump-snapshot, --build-info
    snapshot.hpp/.cpp   Snapshot (struct of arrays) and load_snapshot()
    csv.hpp/.cpp    CSV reader (header row, RFC 4180 quoting, \n or \r\n)
    json.hpp/.cpp   JSON reader for meta.json
    build_info.hpp.in   compiler/flags, filled in by CMake
src/cfbsim/cpp.py   find MSVC, build, run (used by tests and the benchmark harness)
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
