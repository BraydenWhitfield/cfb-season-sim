# C++ season simulator (Phase 2). Build from the repo root with:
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
add_compile_options(${CFBSIM_OPTIONS})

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
