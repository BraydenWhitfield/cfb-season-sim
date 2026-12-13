# CUDA simulator (Phase 3)

A second program, `cfbsim_cuda.exe`, built from the same CMake project as the
C++ simulator and launched by the same benchmark harness. This page grows with
each Phase 3 PR; this first part covers the toolchain and a first kernel.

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
