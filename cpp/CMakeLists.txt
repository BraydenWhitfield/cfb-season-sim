# C++ season simulator (Phase 2) and CUDA simulator (Phase 3). Build from the repo root with:
#     python -m cfbsim.cpp build
# which finds MSVC, then runs CMake with the Ninja generator into build/cpp/.
cmake_minimum_required(VERSION 3.24)
project(cfbsim LANGUAGES CXX)

# OpenMP: MSVC's /openmp (OpenMP 2.0: parallel regions, parallel for with
# schedule(dynamic), critical sections), runtime in vcomp140.dll.
find_package(OpenMP REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# C runtime as a DLL (/MD, MSVC's default), not linked statically. The math
# functions differ: the static library's erf() disagrees with the system's
# ucrtbase.dll in the last bit for ~10% of inputs, and Python's math.erf is
# ucrtbase's. Using the same DLL keeps the SOR benchmark bit-identical to
# season_ref (docs/cpp.md). The runtime DLLs ship with Windows / the VC++
# redistributable, which the Build Tools install.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

if(MSVC)
  # /fp:precise is MSVC's default, stated explicitly because verification mode
  # must match NumPy bit for bit: no fast-math reordering, and no FMA contraction
  # (VS 2022 leaves /fp:contract off unless asked). CMake's Release flags add
  # /O2 /Ob2 /DNDEBUG.
  set(CFBSIM_OPTIONS /W4 /permissive- /utf-8 /fp:precise)
endif()
# C++ files only: nvcc has its own options (CUDA section below).
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${CFBSIM_OPTIONS}>")

# Compiler and flags are baked into the program so benchmarks can record them.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
list(JOIN CFBSIM_OPTIONS " " _opts)
set(CFBSIM_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}} ${_opts} ${OpenMP_CXX_FLAGS}")
string(STRIP "${CFBSIM_CXX_FLAGS}" CFBSIM_CXX_FLAGS)
configure_file(src/build_info.hpp.in ${CMAKE_BINARY_DIR}/generated/build_info.hpp @ONLY)

# Everything except main() lives in a library so later test programs can link it.
add_library(cfbcore STATIC
  src/csv.cpp
  src/game.cpp
  src/json.cpp
  src/league.cpp
  src/output.cpp
  src/platform.cpp
  src/run.cpp
  src/season.cpp
  src/snapshot.cpp
  src/verify.cpp
)
target_include_directories(cfbcore PUBLIC src ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(cfbcore PUBLIC OpenMP::OpenMP_CXX)

add_executable(cfbsim src/main.cpp)
target_link_libraries(cfbsim PRIVATE cfbcore)

# ---------------------------------------------------------------- CUDA (Phase 3)
# Built only if CMake finds nvcc (CUDA Toolkit installed); otherwise the C++
# program above builds as before. Details: docs/cuda.md.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  # Compute capability 8.9 (Ada, RTX 40 series): nvcc emits machine code (SASS)
  # for sm_89 plus PTX, so the program starts without JIT compilation.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)  # cudart linked in: no cudart DLL to ship

  # --fmad=false: nvcc fuses a*b+c into one FMA instruction by default, which
  #   rounds once instead of twice: the GPU twin of keeping /fp:contract off.
  #   Verification needs the doubles bit-identical to the CPU.
  #   (No --use_fast_math either: it would replace IEEE division.)
  # -lineinfo: maps machine code to source lines for Nsight Compute; no speed cost.
  # -Xcompiler: options for the host compiler (cl) on the C++ parts of .cu files.
  #   /wd4211: a warning in the stub file nvcc generates for each .cu (not our code).
  set(CFBSIM_CUDA_OPTIONS --fmad=false -lineinfo -Xcompiler=/W4,/utf-8,/fp:precise,/wd4211)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
  list(JOIN CFBSIM_CUDA_OPTIONS " " _cuopts)
  set(CFBSIM_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${_bt}} ${_cuopts}")
  string(STRIP "${CFBSIM_CUDA_FLAGS}" CFBSIM_CUDA_FLAGS)
  string(REPLACE "\"" "\\\"" CFBSIM_CUDA_FLAGS "${CFBSIM_CUDA_FLAGS}")  # goes into a C string literal
  configure_file(cuda/build_info_cuda.hpp.in ${CMAKE_BINARY_DIR}/generated/build_info_cuda.hpp @ONLY)

  add_executable(cfbsim_cuda
    cuda/main.cu
    cuda/device_info.cu
    cuda/hello.cu
    cuda/philox_gpu.cu
    cuda/verify_games_gpu.cu
    cuda/league_gpu.cu
    cuda/run_gpu.cu
  )
  target_include_directories(cfbsim_cuda PRIVATE cuda ${CMAKE_BINARY_DIR}/generated)
  # cfbcore: snapshot loader, League, file readers/writers (host code), and the
  # CFB_HD headers (philox.hpp, game.hpp) that the kernels compile for the GPU.
  target_link_libraries(cfbsim_cuda PRIVATE cfbcore)
  target_compile_options(cfbsim_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${CFBSIM_CUDA_OPTIONS}>")
else()
  message(STATUS "nvcc not found: skipping the CUDA program (cfbsim_cuda)")
endif()
