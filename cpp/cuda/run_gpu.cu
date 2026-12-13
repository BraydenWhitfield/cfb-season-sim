#include "run_gpu.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.cuh"
#include "device_buffer.cuh"
#include "league_gpu.cuh"
#include "season_gpu.cuh"

namespace cfb::cuda {

namespace {

// Tally fields, in this order, each n_teams long (Counts in season.hpp).
enum Field { kWins, kWinsSq, kMadeCcg, kConfChamp, kCfp, kBye, kTitle, kFields };

// One thread = one season.
//
// Tallies, without races (threads of all blocks add to the same team counts):
//   1. Each block keeps its own tallies in shared memory (on-chip, one copy per
//      block), as 32-bit counters: a block has at most 1024 seasons, so they
//      can't overflow.
//   2. Sparse events (title game, conference title, CFP spot, bye, national
//      title) touch a few teams per season, different ones in each thread:
//      atomicAdd on shared memory. An atomic read-add-write can't be
//      interrupted, so no increment is lost when two threads hit the same team.
//   3. Wins touch every team in every season, and all 32 threads of a warp
//      handle team t at the same moment. 32 atomics on one address would
//      queue up, so the warp first adds its 32 values together
//      (__reduce_add_sync) and one thread does a single atomic.
//   4. After __syncthreads() (every thread of the block has finished step 2-3),
//      the block adds its tallies to the 64-bit global totals with one atomic
//      per (field, team).
// Integer sums don't depend on order, so the totals are the same for any
// block size, batch size or block scheduling order.
//
// __grid_constant__: the League struct stays in the kernel's parameter space
// (constant memory) even though the device functions take it by reference;
// without it the compiler would first copy it into each thread's local memory.
//
// __maxnreg__(64): left alone, the compiler gives each thread 104 registers.
// An SM has 65,536, so only 4 blocks of 128 threads (33% occupancy) fit at
// once. Capped at 64, 8 blocks fit (67%): more warps to switch to while others
// wait on memory. The compiler keeps the rest in local memory (a few spilled
// values). Round 3 of docs/cuda.md: 56-72 registers is the plateau, below 56
// the spills cost more than the extra warps bring.
__global__ void __maxnreg__(kSeasonKernelRegisters) season_kernel(const __grid_constant__ DeviceLeague lg, std::uint64_t seed, std::int64_t first_season,
                              std::int64_t n_seasons, Rule rule, unsigned long long* __restrict__ tallies,
                              std::int32_t* __restrict__ outcomes, std::int64_t outcome_size) {
    __shared__ unsigned int block_tally[kFields * kMaxTeams];
    const std::int32_t nt = lg.n_teams;
    for (std::int32_t i = threadIdx.x; i < kFields * nt; i += blockDim.x) block_tally[i] = 0;
    __syncthreads();  // all zeroed before anyone adds

    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;  // season in batch
    const bool active = idx < n_seasons;  // the last block may have threads past the end
    SeasonScratch w;
    if (active) {
        GpuDraws draws(lg, seed, static_cast<std::uint64_t>(first_season + idx));
        simulate_season_gpu(lg, draws, rule, w);

        for (std::int32_t c = 0; c < lg.n_conf; ++c) {
            for (int k = 0; k < 2; ++k) {
                const std::int32_t t = w.finalists[2 * c + k];
                if (t >= 0) atomicAdd(&block_tally[kMadeCcg * nt + t], 1u);
            }
            if (w.champions[c] >= 0) atomicAdd(&block_tally[kConfChamp * nt + w.champions[c]], 1u);
        }
        for (int s = 0; s < kFieldSize; ++s) {
            atomicAdd(&block_tally[kCfp * nt + w.seeds[s]], 1u);
            if (s < kByes) atomicAdd(&block_tally[kBye * nt + w.seeds[s]], 1u);
        }
        atomicAdd(&block_tally[kTitle * nt + w.champion], 1u);

        if (outcomes) {  // tests only: each season writes its own slice (run.hpp layout)
            std::int32_t* dst = outcomes + idx * outcome_size;
            for (std::int32_t t = 0; t < nt; ++t) *dst++ = w.wins[t];
            for (std::int32_t i = 0; i < 2 * lg.n_conf; ++i) *dst++ = w.finalists[i];
            for (std::int32_t c = 0; c < lg.n_conf; ++c) *dst++ = w.champions[c];
            for (int s = 0; s < kFieldSize; ++s) *dst++ = w.seeds[s];
            *dst = w.champion;
        }
    }

    // Every thread of the warp takes part (inactive ones add 0): the full-warp
    // mask 0xffffffff requires all 32 lanes, so blocks are multiples of 32.
    const bool lane0 = (threadIdx.x & 31) == 0;
    for (std::int32_t t = 0; t < nt; ++t) {
        const unsigned int v = active ? static_cast<unsigned int>(w.wins[t]) : 0u;
        const unsigned int sum = __reduce_add_sync(0xffffffffu, v);
        const unsigned int sq = __reduce_add_sync(0xffffffffu, v * v);
        if (lane0) {
            atomicAdd(&block_tally[kWins * nt + t], sum);
            atomicAdd(&block_tally[kWinsSq * nt + t], sq);
        }
    }
    __syncthreads();  // the block's tallies are complete

    for (std::int32_t i = threadIdx.x; i < kFields * nt; i += blockDim.x) {
        const unsigned int v = block_tally[i];
        if (v) atomicAdd(&tallies[i], static_cast<unsigned long long>(v));
    }
}

}  // namespace

GpuRunInfo kernel_info(int block) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, season_kernel));
    GpuRunInfo info;
    info.registers_per_thread = attr.numRegs;
    info.local_bytes_per_thread = static_cast<long long>(attr.localSizeBytes);
    info.shared_bytes_per_block = static_cast<long long>(attr.sharedSizeBytes);
    info.max_block = attr.maxThreadsPerBlock;  // limited by registers per thread
    if (block <= 0 || block % 32 != 0) {
        throw std::invalid_argument("--block must be a positive multiple of 32 (the warp size), not " +
                                    std::to_string(block));
    }
    if (block > info.max_block) {
        throw std::invalid_argument("--block " + std::to_string(block) + " is larger than the season kernel allows (" +
                                    std::to_string(info.max_block) + ", limited by its " +
                                    std::to_string(attr.numRegs) + " registers per thread)");
    }
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&info.blocks_per_sm, season_kernel, block, 0));
    int device = 0, max_threads_sm = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    info.occupancy = static_cast<double>(info.blocks_per_sm * block) / max_threads_sm;
    return info;
}

RunResult run_gpu(const League& lg, const GpuRunOptions& opt, GpuRunInfo* info_out) {
    if (opt.n_sims < 0) throw std::invalid_argument("--sims must be >= 0");
    if (opt.batch < 1) throw std::invalid_argument("--batch must be >= 1");
    GpuRunInfo info = kernel_info(opt.block);

    const auto t_setup = std::chrono::steady_clock::now();
    const DeviceLeagueStorage league(lg);  // checks the size limits, copies the tables
    const std::int64_t nt = lg.n_teams;
    DeviceBuffer<unsigned long long> d_tally(static_cast<std::size_t>(kFields * nt));
    CUDA_CHECK(cudaMemset(d_tally.get(), 0, d_tally.size() * sizeof(unsigned long long)));
    const std::int64_t per = outcome_size(lg);
    const std::int64_t max_batch = std::min(opt.batch, std::max<std::int64_t>(opt.n_sims, 1));
    DeviceBuffer<std::int32_t> d_outcomes(opt.keep_outcomes ? static_cast<std::size_t>(max_batch * per) : 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    info.setup_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_setup).count();

    RunResult result(lg.n_teams);
    if (opt.keep_outcomes) result.outcomes.reserve(static_cast<std::size_t>(opt.n_sims * per));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const auto t0 = std::chrono::steady_clock::now();
    for (std::int64_t first = 0; first < opt.n_sims; first += opt.batch) {
        const std::int64_t count = std::min(opt.batch, opt.n_sims - first);
        const std::int64_t blocks = (count + opt.block - 1) / opt.block;
        CUDA_CHECK(cudaEventRecord(start));
        season_kernel<<<static_cast<unsigned int>(blocks), opt.block>>>(
            league.view(), opt.seed, first, count, opt.rule, d_tally.get(),
            opt.keep_outcomes ? d_outcomes.get() : nullptr, per);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));  // also surfaces errors inside the kernel (e.g. a timeout)
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        info.kernel_seconds += ms / 1000.0;
        ++info.launches;
        if (opt.keep_outcomes) {
            const auto all = d_outcomes.download();
            result.outcomes.insert(result.outcomes.end(), all.begin(), all.begin() + count * per);
        }
    }
    const auto tally = d_tally.download();
    result.sim_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    Counts& c = result.counts;
    c.n_sims = opt.n_sims;
    for (std::int64_t t = 0; t < nt; ++t) {
        c.wins_sum[t] = static_cast<std::int64_t>(tally[kWins * nt + t]);
        c.wins_sq_sum[t] = static_cast<std::int64_t>(tally[kWinsSq * nt + t]);
        c.made_ccg[t] = static_cast<std::int64_t>(tally[kMadeCcg * nt + t]);
        c.conf_champ[t] = static_cast<std::int64_t>(tally[kConfChamp * nt + t]);
        c.cfp[t] = static_cast<std::int64_t>(tally[kCfp * nt + t]);
        c.bye[t] = static_cast<std::int64_t>(tally[kBye * nt + t]);
        c.title[t] = static_cast<std::int64_t>(tally[kTitle * nt + t]);
    }
    if (info_out) *info_out = info;
    return result;
}

}  // namespace cfb::cuda
