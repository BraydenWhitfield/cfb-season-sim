# CUDA simulator (Phase 3)

A second program, `cfbsim_cuda.exe`, built from the same CMake project as the
C++ simulator and launched by the same benchmark harness. This page grows with
each Phase 3 PR: the toolchain and a first kernel, shared CPU/GPU code,
Philox and the game model on the GPU, the season kernel (fast mode), then
the optimization rounds.

## Toolchain

| tool | version | notes |
|---|---|---|
| CUDA Toolkit | 13.1.1 (nvcc 13.1.115) | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1` (`CUDA_PATH`) |
| Nsight Compute | 2025.4.1 | `C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.4.1\ncu.bat` (not on PATH) |
| Nsight Systems | 2025.5.2 | installed with the toolkit |
| Host compiler | MSVC 19.44 (VS 2022 Build Tools 17.14) | same as Phase 2 ([cpp.md](cpp.md)) |
| Driver | 591.55 (supports CUDA up to 13.1) | kept: the installer's bundled driver was not installed |

**Installing** (done once, 2026-12-13):

1. Download the local installer `cuda_13.1.1_windows.exe` (2.33 GB) from
   `developer.download.nvidia.com/compute/cuda/13.1.1/local_installers/`, check
   its SHA256 (`FAC061CA…5D2C`, as listed in winget's `Nvidia.CUDA` 13.1
   manifest) and its NVIDIA signature.
2. Run it (admin), **Custom**: CUDA Development, Runtime, Nsight Compute,
   Nsight Systems; untick *Driver components* (a silent install would replace
   the driver), PhysX and Visual Studio Integration (CMake + Ninja don't need it).
3. Allow profiling without admin: NVIDIA Control Panel → Desktop → Enable
   Developer Settings → Developer → Manage GPU Performance Counters → *Allow
   access to all users*. Without it `ncu` fails with `ERR_NVGPUCTRPERM`.
4. Open a new terminal (new PATH) and check: `nvcc --version`,
   `python -m cfbsim.cpp cuda-info`.

## Building

```powershell
python -m cfbsim.cpp build        # builds cfbsim.exe and, if nvcc is found, cfbsim_cuda.exe
python -m cfbsim.cpp cuda-info    # nvcc flags + GPU properties as JSON
build\cpp\cfbsim_cuda.exe --device-info
build\cpp\cfbsim_cuda.exe --hello 100000 --block 256
```

`cpp/CMakeLists.txt` checks for nvcc (`check_language(CUDA)`) and adds the
`cfbsim_cuda` target only if it is found, so machines without the toolkit
still build the C++ program, and the CUDA tests are skipped there (also when
there is no GPU: the program exits with code 3).

**nvcc flags** (recorded by `--build-info`):

| flag | why |
|---|---|
| `--generate-code=arch=compute_89,code=[compute_89,sm_89]` | `CMAKE_CUDA_ARCHITECTURES 89`: machine code (SASS) for compute capability 8.9 (Ada) plus PTX, so nothing is JIT-compiled at startup |
| `--fmad=false` | nvcc contracts `a*b+c` into one fused multiply-add by default, which rounds once instead of twice. The GPU twin of keeping MSVC's `/fp:contract` off: the matchup probabilities must be bit-identical to the CPU's |
| no `--use_fast_math` | it would replace IEEE division and allow other approximations. GPU double `+ - * /` are correctly rounded IEEE operations, like the CPU's, so with the same order of operations the results are identical |
| `-lineinfo` | maps machine code back to source lines in Nsight Compute; no speed cost |
| `-Xcompiler=/W4,/utf-8,/fp:precise,/wd4211` | host-compiler options for the C++ parts of `.cu` files; C4211 is a warning in the stub file nvcc generates |
| `-Xcompiler=-MD` (from CMake) | the same DLL C runtime as the C++ program ([cpp.md](cpp.md), `erf`) |
| cudart linked statically | `CMAKE_CUDA_RUNTIME_LIBRARY Static`: no `cudart64_*.dll` needed next to the program |

The project's C++ warning flags (`/W4 /permissive-`) are applied to C++ files
only (`$<COMPILE_LANGUAGE:CXX>`): nvcc does not accept MSVC options directly.

## The GPU

`cfbsim_cuda --device-info` on the development laptop:

| property | value | what it means here |
|---|---|---|
| GPU | GeForce RTX 4050 Laptop, compute capability 8.9 | Ada architecture |
| SMs (multiprocessors) | 20 | blocks are spread over these |
| warp size | 32 | threads that execute in lockstep |
| max threads per block / per SM | 1024 / 1536 | 48 resident warps per SM at most |
| max blocks per SM | 24 | |
| 32-bit registers per SM | 65,536 | shared by all resident threads: 42 per thread at full occupancy |
| shared memory per SM / per block | 100 KB / 48 KB (99 KB opt-in) | |
| L2 cache | 24 MB | the whole League fits; per-thread scratch competes for it |
| constant memory | 64 KB | |
| global memory | 6 GB, 96-bit bus | |
| max SM clock | 2.13 GHz | |
| FP32 : FP64 throughput | 64 : 1 | double math is slow: keep it out of the inner loops |
| kernel timeout | yes | Windows (WDDM) watchdog, ~2 s: long runs must be split into several launches |
| driver / runtime CUDA version | 13.1 / 13.1 | |

## First kernel: `--hello`

`cpp/cuda/hello.cu` launches N threads in blocks of B. Each thread computes
its global index `blockIdx.x * blockDim.x + threadIdx.x` (the thread → work
mapping the season kernel will use, one season per thread), its warp
(`threadIdx.x / 32`) and lane (`threadIdx.x % 32`), reads the hardware SM id,
and writes a record; the host copies the records back and checks every one.
The grid is rounded up to whole blocks, so the kernel returns early for
indices >= N.

Errors are never ignored (`cpp/cuda/check.cuh`): every runtime call goes
through `CUDA_CHECK`, and `CUDA_CHECK_LAUNCH()` after a launch catches a bad
configuration (a launch itself returns nothing; `--block 2048` exceeds the
1024 limit and is reported as `cudaErrorInvalidValue`).

Nsight Compute on `--hello 100000` (blocks of 256): 18 registers per thread,
100% theoretical occupancy (limited by warps: 6 blocks x 8 warps = 48), 80%
achieved, 391 blocks = 3.26 waves over 20 SMs. That run also confirmed the
performance-counter permission.

**Tests** (`tests/test_cuda_toolchain.py`): build flags (sm_89, `--fmad=false`,
no fast math, `/fp:precise`); device properties; the hello kernel with a
single thread, partial warps and blocks, 96- and 1024-thread blocks and 100k
threads on all SMs; a bad block size reported as a launch error; bad
arguments rejected.

## Shared CPU/GPU code (`CFB_HD`)

The GPU does not get a port of the game model; it compiles the same source.
`cpp/src/hd.hpp` defines `CFB_HD` as `__host__ __device__` under nvcc (compile
this function for both the CPU and the GPU) and as nothing under cl, so the
headers stay plain C++ for the C++ program:

- `philox.hpp`: `philox4x32_10`, `PhiloxStream` (operator(), `fill`).
  `PhiloxBlock` became a struct holding `uint32_t w[4]`, because `std::array`'s
  member functions are host-only.
- `game.hpp`: `play_game_t`, `DrawLayout`, and now also `prepare_matchup`,
  `to_thresholds` and their helpers, moved from `game.cpp` into the header
  (a function the GPU calls must be visible where the kernel is compiled).
  `std::min`/`std::max`/`std::ceil` are not available on the device: `dmin`
  and `dmax` return exactly what `std::min`/`std::max` return
  (`b < a ? b : a`, `a < b ? b : a`), and `::ceil` exists on both sides
  (exact either way). Every expression keeps its order of operations.

The C++ results are unchanged (the whole C++ test suite passes as before).

## Philox on the GPU

`cpp/cuda/philox_gpu.cu` runs the shared `philox.hpp` on the device:

```powershell
build\cpp\cfbsim_cuda.exe --philox-block 243f6a88,85a308d3,13198a2e,03707344,a4093822,299f31d0
build\cpp\cfbsim_cuda.exe --philox-stream 7,123456,50,37     # numbers 37..86, one GPU thread each
build\cpp\cfbsim_cuda.exe --curand-stream 7,123456,50,37     # the same from cuRAND
build\cpp\cfbsim_cuda.exe --philox-selftest 1,0,4096,1024    # 4M numbers, GPU vs host vs cuRAND
```

Counter-based generation is what makes this simple on a GPU: thread `i` computes
number `first + i` from `(seed, season, first + i)` alone, with no state shared
between threads.

**cuRAND produces exactly our streams.** `curand_init(seed, subsequence =
season, offset = n)` followed by `curand()` calls returns numbers `n, n+1, ...`
of stream `(seed, season)`, for any offset (also not a multiple of 4), seeds
and seasons above 2^32, and the largest 64-bit values. The Phase 2 layout was
chosen to match cuRAND; this confirms it. We still use our own `PhiloxStream`
in kernels: a game reads its numbers out of order (position 0, then 31, then
1-30, overtime only if tied), while `curand()` only moves forward; and our
function needs no per-thread state object.

**Tests** (`tests/test_cuda_philox.py`): Random123 known answers on the GPU;
GPU streams equal NumPy's (`cfbsim.philox`) and the C++ program's, including
windows that start mid-block; cuRAND equals our streams for 4 seed/season
pairs x 3 offsets; the self-test (each number by its own thread, `fill`, cuRAND
vs the host `PhiloxStream`) on 4M numbers, on seasons crossing 2^32, and with
the largest seed; bad arguments.

## Verification mode on the GPU (`--verify-games`)

```powershell
build\cpp\cfbsim_cuda.exe --verify-games cases.bin --out results.bin [--block 256]
```

Same files as `cfbsim --verify-games` ([cpp.md](cpp.md), `verify.hpp`): the
C++ library's `read_game_cases` (with all its checks) and `write_game_results`
are reused, only the simulation runs on the GPU
(`cpp/cuda/verify_games_gpu.cu`):

- **One thread per game.** Thread `g = blockIdx.x * blockDim.x + threadIdx.x`
  computes the matchup (`prepare_matchup`, double math on the GPU) and plays
  the game (`play_game_t`), and writes only `out[g]`, so no thread touches
  another's result.
- **Draws are transposed on the host** before the copy: the file stores each
  game's 73 draws together (`draws[g * 73 + k]`), the GPU gets
  `draws_t[k * n + g]`. The 32 threads of a warp all read draw `k` of their own
  games at the same time; transposed, those are 32 consecutive doubles (one
  coalesced 256-byte access), instead of 32 addresses 584 bytes apart.
- `GameParams` is passed by value: kernel arguments sit in constant memory, and
  every thread reads the same values (a broadcast).

**Tests**: every exact-match and bad-input test of `tests/test_cpp_game.py`
now runs against both programs (fixture `impl`): 20,000 random and 20,000
even matchups, the trailing-by-3/coin-flip game, the threshold-boundary games
(draws exactly on a probability or one double below), the clip test with
non-default constants, a different draw layout, 5x the 2025 schedule, extreme
draws, and rejected files. Plus block sizes 1/32/96/1024 give identical
results, and an empty file works.

**Mutation checks** (made on purpose, tests run, reverted):

| change | caught by |
|---|---|
| `--fmad=true` (FMA contraction on the GPU) | only the two threshold tests (1,961 and 433 games differ); all random-draw tests still pass |
| kernel reads the transposed draws with the file's layout | 11 tests |

## Fast mode on the GPU: the season kernel

```powershell
build\cpp\cfbsim_cuda.exe --snapshot data\snapshots\2025_A_w00 --sims 1000000 --seed 1 `
    --odds odds.csv --counts counts.csv --timing timing.json [--block 128] [--batch 65536] [--warmup 20000]
```

Same options and output files as `cfbsim --sims` (`--seed`, `--rule`,
`--home-field`, `--odds`, `--counts`, `--season-out`, `--timing`, `--warmup`);
`--threads`/`--chunk` are replaced by `--block` (seasons per block, a multiple
of 32, default 128) and `--batch` (seasons per kernel launch, default 65,536).
The snapshot is loaded and the League built by the C++ library on the host;
only the seasons run on the GPU. Files: `cpp/cuda/league_gpu.cu` (League on
the GPU), `season_gpu.cuh` (one season, device code), `run_gpu.cu` (kernel,
tallies, batches).

### Thread → season

Season `s` of a launch covering seasons `first .. first+count-1` is run by
thread `blockIdx.x * blockDim.x + threadIdx.x = s - first`, and reads Philox
stream `(seed, s)` exactly like the C++ fast mode, so a season's result
depends only on `(seed, s)`, never on the block size, the batch size, or the
order in which blocks run. Threads past `count` in the last block stay
inactive but still take part in the warp-wide sums (below).

`season_gpu.cuh` is the device twin of `season.cpp`, step by step:

- `GpuDraws` gives the same numbers as `FastSeasonDraws`: the same slot layout
  (game `j` owns numbers `j*73 .. j*73+72`, then one tiebreak number per team)
  and the shared `play_game_t` / `prepare_matchup` / `to_thresholds` from
  `game.hpp`. (Since optimization round 1 it reads them from a one-block
  register cache instead of generating a game's regulation numbers into a
  buffer first.)
- `std::stable_sort` becomes an insertion sort. Insertion sort is stable, and
  any two stable sorts with the same comparator and starting order produce the
  same order, so standings and rankings are identical.
- The tiebreak is compared as the raw `uint32` (C++ converts it to a double:
  same order).
- `season.hpp`'s host-only `FastSeasonDraws` is hidden from nvcc
  (`#if !defined(__CUDACC__)`): its host lambdas would instantiate the
  `CFB_HD` `play_game_t` and trigger warnings.

### Memory layout

| data | where | why |
|---|---|---|
| League tables (teams, members, games, precomputed game thresholds, SOR tables) | global memory, copied once; read-only | shared by every thread, like the League shared by the OpenMP threads; about 100 KB, so it stays in the 24 MB L2 |
| `DeviceLeague` (sizes, `GameParams`, pointers to the tables) | kernel argument, `__grid_constant__` | kernel arguments live in constant memory (a broadcast when the whole warp reads the same field). `__grid_constant__` lets device functions take it by reference without copying it into each thread's local memory |
| `SeasonScratch` (records, head-to-head counts, committee arrays, ranking, outcome) | a local variable of the kernel: **local memory**, 30,640 bytes per thread | private per thread but physically in DRAM, cached in L1/L2. A GPU thread can't allocate, so arrays have fixed maximum sizes (`league_gpu.cuh`: 256 teams, 192 FBS, 16 conferences of up to 32, 4,096 head-to-head cells), checked when the League is uploaded |
| per-block tallies | shared memory, 7 x 256 x 4 bytes = 7 KB per block | on-chip, one copy per block |
| totals | global memory, 64-bit | added to once per block |

The kernel as built: 66 registers per thread, 30,640 bytes of local memory,
7,168 bytes of shared memory; at 128 threads per block, 7 blocks fit on an SM
(limited by registers: 7 x 128 x 66 rounds up to the 64K register file),
58% theoretical occupancy. These are recorded in `--timing`.

### Tallies without races

Every season adds to its teams' counts, and thousands of threads update the
same few hundred counters: the race from the OpenMP mutation test, at GPU
scale. The kernel combines them in three levels:

1. **Per block, in shared memory.** Each block zeroes its own tallies, then
   `__syncthreads()` (a barrier: no thread continues until every thread of the
   block has arrived) before any thread adds. 32-bit counters suffice: a block
   holds at most 1,024 seasons.
2. **Sparse events** (title game, conference title, CFP spot, bye, national
   title: a few teams per season, different in each thread) use `atomicAdd` on
   shared memory. An atomic read-add-write can't be interleaved with another,
   so two threads adding to the same team never lose an increment.
3. **Wins** touch every team every season, and the 32 threads of a warp handle
   team `t` at the same moment: 32 atomics on one address would be serialized.
   Instead `__reduce_add_sync(0xffffffff, wins)` adds the warp's 32 values in
   one instruction (compute capability 8.0+) and lane 0 does a single atomic.
   The full mask requires all 32 lanes, which is why blocks are multiples of
   32 and inactive threads contribute 0 instead of returning early.
4. After a second `__syncthreads()`, the block's threads add its tallies to the
   global 64-bit totals, one `atomicAdd` per (field, team).

Integer additions give the same total in any order, so **the results are
identical for any block size, batch size, or block scheduling order**
(tested), and the counts file is byte-identical to the C++ program's.

### Batches (Windows watchdog)

Windows stops a kernel that runs longer than about 2 s (`kernel_timeout: 1` in
`--device-info`). The host launches `--batch` seasons at a time (default
262,144 since optimization round 3, about 0.3 s per launch), waits for each launch with a CUDA event
(which also reports faults inside the kernel), and accumulates into the same
global totals; tallies are copied back once at the end.

### Results

| check | result |
|---|---|
| every season (wins, finalists, champions, seeds, champion) vs C++ fast mode | identical: 2025 preseason both rules, 2025 week 15, 2025 option E, 2024 A and E week 15, home-field override, 3 synthetic tie-heavy leagues x 2 rules |
| vs `season_ref` on the same Philox numbers | identical |
| block sizes 32/64/128/256/512, batches of 1 to 65,536 | identical |
| **1M seasons, seed 1: counts and odds files** | **byte-identical** to the committed C++ run (`bench/results/counts_cpp_2025_A_w00_1M.csv`, `odds_cpp_...`) |
| `compare_odds` vs the NumPy 1M reference | pass, max \|z\| 3.70 < 4.36 (the same as C++, as it must be); power check with home field 3.5 fails |
| compute-sanitizer racecheck, memcheck, synccheck, initcheck | 0 errors |

**Speed (rough, not the benchmark):** 1M seasons in 1.44 s, about 695,000
seasons/s (kernels 1.437 s of it), against 38,581 for C++ on 20 threads. The
benchmark with the harness and the optimization rounds come in later PRs.

**Mutation checks** (made on purpose, tests run, reverted):

| change | caught by |
|---|---|
| race: CFP tally with a plain `+=` on shared memory instead of `atomicAdd` | 10 tests, including compute-sanitizer racecheck |
| no `__syncthreads()` before the block adds its tallies to the totals | 9 tests (results differ; racecheck did not flag it at 256 seasons) |
| every lane adds the warp's sum (no lane-0 guard): wins counted 32 times | 8 tests |
| season number ignores the batch offset | block/batch invariance test |
| committee ranking: random tiebreak higher-first | only the every-rating-tied league (added for this: elsewhere SOR and rating never tie exactly) |
| conference standings: random tiebreak higher-first | 8 tests |
| insertion sort made unstable (moves past equal keys) | **not caught, and cannot be**: every comparator ends with the random 32-bit tiebreak, so two teams compare equal only if their tiebreak numbers collide (about 2^-32 per pair); stability never comes into play |

**Tests** (`tests/test_cuda_season.py`): everything in the table; counts add up
(12 CFP spots, 4 byes, 9 champions per season); the every-rating-tied league
(both rules); timing JSON fields; the odds
CSV byte-identical to Python's writer; bad arguments; a league larger than the
scratch limits rejected with a clear error.

## Optimization rounds

At most three rounds, each: profile the kernel with Nsight Compute, make **one**
change, profile again, measure real throughput, keep the change only if it is
faster and every exactness test still passes (the 1M counts file stays
byte-identical to the C++ run).

**Tools** (`tools/ncu_report.py`):

```powershell
python tools/ncu_report.py profile NAME [--clocks base|none]   # ncu --set full, one launch of 65,536 seasons
python tools/ncu_report.py bench NAME                           # 1M seasons x 5, median, real clocks
python tools/ncu_report.py ab NAME --a base.exe --b new.exe     # alternate two builds, 6 pairs
python tools/ncu_report.py sweep NAME --exe E.exe --blocks 64,128 --batches 65536   # 1M x 3 per combination
```

Summaries (key metrics, hottest source lines, throughput) are committed in
`bench/results/ncu/NAME.json`; the `.ncu-rep` reports (28 MB each) stay in
`build/ncu/`, open them with `ncu-ui` for the full source view.

Three measurement lessons from round 1:

- **Nsight Compute locks the SM clock to base (1.78 GHz) by default.** That
  makes profiles repeatable, but it changes the balance between instruction
  cost and memory latency (which doesn't scale with the SM clock). A change
  that trades memory waits for more instructions can look 15% slower at base
  clocks and be faster at real clocks. Durations are compared with
  `--clocks none` as well, and decisions are made on real runs.
- **Thermal drift**: the same build measured 20 minutes apart differed by 2%
  (633k vs 621k seasons/s). Small changes are judged with `ab`, which
  alternates the two builds so both see the same temperature.
- **Stalls are not traffic.** Nsight's stall samples land on the instruction
  that *waits* (often a comparison), not the one that loads. Ranking source
  lines by local-memory sectors (the source page's "L2 Theoretical Sectors
  Local") showed where the traffic comes from.

### Round 1: memory layout

**Baseline profile** (`r1_before.json`, 65,536 seasons, base clocks):

| metric | value |
|---|---|
| warp cycles per issued instruction | 19.1, of which **11.5 waiting on L1TEX** (local/global memory): 60% |
| L1 hit rate / L2 hit rate | 38% / 96%: the scratch is served from L2, slowly; DRAM is only 24% busy |
| local-memory loads | 2.13 billion 32-byte sectors = about 1 MB per season |
| compute throughput | 33% of peak; an instruction issued in 34% of cycles |
| registers, occupancy | 66 per thread, 58% theoretical, 54% achieved |

Where the local-memory traffic comes from (by source line):

| source | share |
|---|---|
| a game's 32 regulation numbers: `PhiloxStream::fill` writes them through an indexed `PhiloxBlock` into the `reg_[64]` buffer, the game reads them back | **48%** |
| committee ranking: insertion sort over 136 teams reading `w.sor[ranking[j]]` | 33% |
| records (`wins`, `losses`, head-to-head, ...) | 3% |

The plan's candidate for this round, shrinking the record counters to 8 bits,
would have addressed about 3% of the traffic, so the round targeted the draw
buffer instead.

**Why the buffer is in local memory:** a GPU thread's registers can't be
indexed at run time. `reg_[i]` with a run-time `i` (and `b[j]` inside `fill`)
forces the compiler to put the array in local memory: DRAM behind L1/L2,
hundreds of cycles away.

**The change** (`season_gpu.cuh`): `RegisterStream`, a one-block Philox cache
in four named variables, with the word chosen by selects
(`k == 0 ? w0 : k == 1 ? w1 : ...`) so nothing is indexed and it can stay in
registers. `GpuDraws` reads every number through it, in the game's order
(0, 31, then the possessions); blocks 0 and 7 of a game are computed twice
(about 25% more Philox work). The numbers are the same, so the results are
identical; the C++ code is unchanged.

**Result:**

| | before | after | |
|---|---|---|---|
| local load / store sectors | 2.13 B / 703 M | 1.11 B / 183 M | **-48% / -74%** |
| L1TEX stall cycles per issue | 11.5 | 2.85 | **-75%** |
| L1 hit rate | 38% | 48% | |
| warp instructions | 5.66 B | 7.74 B | +37% |
| active threads per warp | 19.7 | 13.9 | more divergence |
| registers, theoretical occupancy | 66, 58% | 104, 33% | |
| kernel duration, profiler at base clocks | 120.4 ms | 137.9 ms | +15% |
| kernel duration, profiler at real clocks | 105.2 ms | 105.8 ms | +0.6% |
| **throughput, real runs (1M seasons, 6 alternating pairs)** | **620,535** | **636,379** | **+2.6%** (B faster in all 6 pairs) |

**Kept**, as a small gain. The memory stalls fell by three quarters, but most of
that was spent elsewhere:

- **Divergence.** With `fill`, all 32 threads generate their 8 Philox blocks
  in lockstep. With the cache, each thread needs a new block at a different
  moment (half the warp reads the away team's possessions first, and the
  possession counts differ), so the 10-round Philox branch runs several times,
  for different subsets of the warp: average active threads per instruction
  fell from 19.7 to 13.9, and instructions rose 37%.
- **Occupancy.** The cache's variables raised the register count from 66 to
  104 per thread, so 4 blocks of 128 fit on an SM instead of 7.

Both are the subjects of the next two rounds (divergence, launch
configuration).

**Remaining local traffic** after round 1 (`r1_registers.json`): the committee
ranking's insertion sort is now about **66%** of it (`w.sor[a]` comparisons
44%, the loop 18%, moves 4%), the conference standings' fractions about 15%.
Keeping the sort keys next to the elements being moved (sorting `(SOR, team)`
pairs instead of team ids that point into `sor[]`) became round 2.

### Round 2: committee-sort keys (instead of the planned divergence round)

The plan's round 2 was warp divergence on the score branch, with a rule agreed
before starting it: if memory was still the top stall reason after round 1,
do the sort change instead. It was:

| stall reason (round 1 build, real clocks) | cycles per issue | share |
|---|---|---|
| long scoreboard (waiting on L1TEX: local/global memory) | 3.03 | **32.7%** |
| wait (fixed-latency dependencies) | 2.44 | 26.3% |
| selected (issuing) | 1.00 | 10.8% |
| branch resolving | 0.85 | 9.2% |

and 41.6% of the long-scoreboard samples were the committee sort, 39.8% on a
single line, `if (w.sor[a] != w.sor[b])`. Each comparison was a **dependent
load chain**: load the team id `ranking[j]`, then use it to load `sor[team]`;
the second load can't start until the first returns, about 4,600 times per
season. Divergence (13.9 of 32 lanes active) is a real cost too, but it does
not show up as a stall: it is what the skipped round would have measured
(future work, below).

**The change** (`season_gpu.cuh`): the ranking sorts `RankEntry {double key;
int32 team;}` (16 bytes, aligned) instead of team ids. The key is SOR for rule
`sor` and `-(losses)` for rule `losses` (fewer losses first; small integers are
exact doubles), so one comparator serves both: higher key first, then rating,
then the random tiebreak. Rating and tiebreak are still looked up through the
team id, but only when two keys tie exactly. `insertion_sort` became a template
over the element type. Identical orders: all exactness tests pass.

**Result:**

| | round 1 | round 2 | |
|---|---|---|---|
| local load sectors | 1.11 B | 0.72 B | **-35%** |
| local store sectors | 183 M | 375 M | +105% (a move now copies 16 bytes, not 4) |
| L1 hit rate | 48% | 57% | |
| L1TEX stall cycles per issue | 2.85 | 2.83 | unchanged |
| kernel duration, profiler, base / real clocks | 137.9 / 105.8 ms | 130.5 / 102.5 ms | -5.4% / -3.2% |
| **throughput, real runs (1M seasons, 6 alternating pairs)** | **631,617** | **643,192** | **+1.8%** (B faster in all 6 pairs) |

**Kept.** The dependent lookup is gone, but the sort is still the largest
memory cost: the element moves (`a[j + 1] = a[j]`) are now 34% of all
local-memory traffic and, with the loop condition and key comparison, about
half of the long-scoreboard stalls. What remains is the insertion sort itself:
O(n^2) moves through local memory, ~4,600 per season, each a local load and
store. Memory is still the top stall reason (32.7%).

### Round 3: launch configuration

The plan's round 3. Launch configuration means three numbers: threads per
block, registers per thread (which together decide **occupancy**: how many
warps an SM keeps resident to switch between), and seasons per launch. Each
was swept on real runs (1M seasons, median of 3, real clocks) before choosing;
the sweeps are in `bench/results/ncu/r3_launch.json`.

**Block size at 104 registers** (the round-2 build, batch 65,536):

| block | 32 | 64 | 96 | 128 | 192 | 256 | 384 | 512 |
|---|---|---|---|---|---|---|---|---|
| occupancy | 25% | 33% | 31% | 33% | 25% | 33% | 25% | 33% |
| seasons/s | 552k | 662k | 637k | 653k | 562k | 653k | 546k | 594k |

Block size only matters through occupancy. At 104 registers per thread a warp
needs 104 x 32 = 3,328 registers; the SM's 65,536 are split into 4 quarters of
16,384, each holding 4 such warps, so at most **16 warps** (512 threads, 33%)
fit, and only whole blocks: 128 threads = 4 warps, 4 blocks, 33%; 192 = 6
warps, 2 blocks = 12 warps, 25%; 96 = 3 warps, 5 blocks = 15 warps, 31%.
Block 32 would fit 16 blocks by registers but is capped at 12 by shared memory
(below), 25%. Every block size that reaches 33% is within 1.5% of the others.
The lever is the register count.

**Register cap** (separate builds with `-maxrregcount=N`; the compiler keeps
whatever doesn't fit in local memory, "spills"):

| registers | 104 | 96 | 80 | 72 | **64** | 56 | 48 | 40 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| occupancy at block 128 | 33% | 42% | 50% | 58% | **67%** | 75% | 83% | 100% | 100% |
| seasons/s, block 128 | 653k | 731k | 769k | 796k | **801k** | 794k | 777k | 741k | 675k |
| seasons/s, block 256 | 653k | 669k | 758k | 755k | 799k | 789k | 786k | 751k | 694k |
| local bytes per thread | 31,104 | 31,104 | 31,136 | 31,168 | 31,184 | 31,216 | 31,248 | 31,296 | 31,312 |

A plateau from 56 to 72 registers, then a decline: below 56 the spilled
values are in the inner loops (the Philox state, the possession loop), and the
extra loads cost more than the extra warps hide. 100% occupancy at 32
registers is *slower* than 33% at 104. Block 64 stays at 50% at any register
count: each block reserves 7 KB of shared tallies plus 1 KB the system keeps,
so 12 blocks (768 threads) fill the SM's 100 KB.

**Batch size** (64 registers, block 128):

| seasons per launch | 8,192 | 16,384 | 32,768 | 65,536 | 131,072 | **262,144** | 524,288 |
|---|---|---|---|---|---|---|---|
| ms per launch | 16 | 25 | 44 | 79 | 151 | **293** | 580 |
| seasons/s | 497k | 637k | 731k | 788k | 829k | **852k** | 869k |

Two costs shrink as batches grow. Each launch has a fixed cost (start-up,
zeroing and adding the block tallies, the host waiting on an event). And the
**tail**: at 67% occupancy the GPU runs 20 SMs x 1,024 = 20,480 seasons at a
time, so 65,536 seasons are 3.2 "waves" and the last one runs 20% full; at
262,144 the partial wave is under 7% of the work, and blocks that finish early
are replaced by new ones instead of leaving SMs idle. 524,288 adds 2% but runs
0.6 s per launch: in power-saving clocks or with a larger league that gets
closer to the ~2 s watchdog. 262,144 keeps about 7x headroom.

**The change**: `__maxnreg__(64)` on the season kernel
(`kSeasonKernelRegisters` in `run_gpu.cuh`; a per-kernel register cap, CUDA
12.4+, so the other kernels are unaffected) and a default batch of 262,144. The
block stays at 128. A test checks the kernel stays at <= 64 registers and 2/3
occupancy, so a compiler change that ignored the cap would be noticed.

**Result:**

| | round 2 | round 3 | |
|---|---|---|---|
| registers, theoretical / achieved occupancy | 104, 33% / 32% | 64, 67% / 60% | |
| local load sectors | 719 M | 720 M | +0.1% (the spills) |
| warp instructions | 7.69 B | 7.82 B | +1.7% |
| cycles with an instruction issued | 42% | 58% | |
| warp cycles per issued instruction | 9.1 | 12.5 | each warp waits longer, but there are twice as many |
| kernel duration, profiler, base / real clocks (one 65,536 launch) | 130.5 / 102.5 ms | 96.2 / 81.0 ms | **-26% / -21%** |
| **throughput, real runs (1M seasons, 6 alternating pairs, each build's defaults)** | **647,541** | **866,775** | **+33.9%** (B faster in all 6 pairs) |

**Kept.** About +22% comes from the register cap and about +8% from the batch
size (the sweep). This time the profiler at base clocks agreed with real runs:
the change adds warps without adding instructions or memory traffic. Every
exactness test passes; the 1M counts and odds files are still byte-identical to
the C++ run.

### Summary of the three rounds

| build | seasons/s (1M, real clocks) | change |
|---|---|---|
| season kernel (PR #19) | ~620k-695k | baseline (695k was a cold first run; 620k in the round-1 A/B) |
| round 1: draws in registers | 636k | +2.6% |
| round 2: sort keys next to team ids | 643k | +1.8% |
| round 3: 64 registers, batch 262,144 | **867k** | **+33.9%** |

Each round's numbers come from its own A/B (both builds alternated in the
same session), so rows from different days are only roughly comparable. Rounds
1 and 2 removed memory traffic but bought little time on their own; round 3
turned the freed-up latency budget into throughput by running more warps. The
three-round limit is reached: optimization stops here. Measured by the harness
(end-to-end, 1M x 3): 863,911 seasons/s, 418x NumPy and 22.4x C++ with 20
threads; size sweep, cold start and plot in [benchmarks.md](benchmarks.md#cuda-phase-3).

## Future work (not done: outside the three rounds)

**Warp divergence on the score branch** (the planned round 2, replaced by the
sort keys). The evidence after round 2: 13.9 of 32 lanes active per executed
instruction on average (43% efficiency), and "branch resolving" 9% of stall
cycles. Sources, from the profiles and the code:

- the Philox cache refill (`if (block != block_)` in `RegisterStream`), new
  since round 1: threads need a new block at different times, so the warp runs
  the 10 Philox rounds once per subset of threads;
- the possession loop runs 11-15 times per thread, so the warp runs it until its
  longest game finishes;
- `home_last` sends threads down two paths (home first or away first);
- overtime: 5% of games per thread, but at least one thread in about 81% of
  warps.

Candidate change: generate a game's 8 regulation blocks up front in lockstep
(uniform, like the old `fill`) while keeping them in registers, and score all
`poss_max` possessions for both teams with a `< n` mask, so every thread runs
the same instructions. The shared `play_game_t` would need a GPU-specific
variant (or a change that keeps the CPU's decisions identical).

**The committee sort's algorithm.** Only the top of the ranking matters (the
5 best-ranked champions and the next 7 teams, typically within the top ~30),
but the whole FBS (136 teams) is sorted. A partial selection would remove most
of the remaining local traffic. It would speed up the C++ version just as much,
so it should be done in both implementations to keep the benchmark fair.

**Smaller scratch counters** (the original round-1 idea): records as 8-bit
values. About 3% of local traffic in the baseline; low priority.

**Shared tallies sized to the league** (seen in round 3): the block tallies
are sized for `kMaxTeams` (256) although the 2025 league has 136 teams, so a
block reserves 7 KB of shared memory where 3.8 KB would do. That caps small
blocks at 12 per SM. It doesn't limit the chosen block of 128 (8 blocks fit),
so it was left alone; dynamic shared memory (`extern __shared__`, sized at
launch) would lift the cap if smaller blocks were ever wanted.
