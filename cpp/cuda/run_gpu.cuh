// Fast mode on the GPU: one thread per season, tallies combined in shared and
// global memory with atomics, seasons launched in batches (docs/cuda.md).
#pragma once

#include <cstdint>

#include "league.hpp"
#include "run.hpp"
#include "season.hpp"

namespace cfb::cuda {

// Register cap of the season kernel (__maxnreg__), chosen in optimization round 3.
inline constexpr int kSeasonKernelRegisters = 64;

struct GpuRunOptions {
    std::int64_t n_sims = 0;
    std::uint64_t seed = 0;
    Rule rule = Rule::Sor;
    int block = 128;              // threads (= seasons) per block; a multiple of 32
    std::int64_t batch = 262144;  // seasons per kernel launch (~0.3 s; Windows kills kernels running > ~2 s)
    bool keep_outcomes = false;   // also return every season's outcome (small runs, for tests)
};

// What the kernel needs from the hardware, and what the run took.
struct GpuRunInfo {
    int registers_per_thread = 0;
    long long local_bytes_per_thread = 0;  // scratch in local memory (SeasonScratch and more)
    long long shared_bytes_per_block = 0;  // the block's tallies
    int max_block = 0;                     // largest block the kernel can launch with
    int blocks_per_sm = 0;                 // resident blocks per SM at this block size
    double occupancy = 0.0;                // resident warps / maximum warps per SM (theoretical)
    std::int64_t launches = 0;
    double kernel_seconds = 0.0;           // GPU time of the season kernels (CUDA events)
    double setup_seconds = 0.0;            // League upload and tally buffers
};

// Kernel attributes for a block size (no launch). Throws if the block size is
// not a positive multiple of 32 or exceeds what the kernel can launch with.
GpuRunInfo kernel_info(int block);

// Simulates opt.n_sims seasons: season s (0-based) uses Philox stream
// (opt.seed, s), exactly like run_fast. RunResult::sim_seconds is the wall time
// from the first launch to the tallies back on the host; threads_used is 0.
RunResult run_gpu(const League& lg, const GpuRunOptions& opt, GpuRunInfo* info = nullptr);

}  // namespace cfb::cuda
