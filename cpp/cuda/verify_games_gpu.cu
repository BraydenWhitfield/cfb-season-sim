#include "verify_games_gpu.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "check.cuh"
#include "device_buffer.cuh"
#include "game.hpp"
#include "verify.hpp"

namespace cfb::cuda {

namespace {

// One thread per game.
//
// draws_t is the draw table *transposed*: draw k of game g is at k * n + g.
// All threads of a warp read draw k of their own (consecutive) games at the
// same moment, so they read consecutive doubles: one coalesced access. In the
// file's game-by-game layout they would be 73 doubles (584 bytes) apart, one
// memory transaction per thread.
//
// p is passed by value: kernel arguments live in constant memory, which is
// fastest when every thread reads the same value, as here.
__global__ void verify_games_kernel(const Team* __restrict__ home, const Team* __restrict__ away,
                                    const std::uint8_t* __restrict__ neutral, const double* __restrict__ draws_t,
                                    int n, GameParams p, GameResult* __restrict__ out) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    // The matchup's double math, on the GPU (game.hpp, CFB_HD; --fmad=false).
    const Matchup m = prepare_matchup(home[g], away[g], neutral[g] != 0, p);
    const std::size_t stride = static_cast<std::size_t>(n);
    out[g] = play_game_t(
        m, [&](std::int32_t k) { return draws_t[static_cast<std::size_t>(k) * stride + g]; }, p);
}

}  // namespace

void verify_games_gpu(const std::filesystem::path& in, const std::filesystem::path& out, int block_size) {
    if (block_size <= 0) throw std::invalid_argument("block size must be positive");
    const GameCases c = read_game_cases(in);  // same reader and checks as the C++ program
    const int n = c.n();
    const std::size_t k_size = static_cast<std::size_t>(c.size);

    std::vector<double> draws_t(c.draws.size());  // game-by-game -> draw-by-draw
    for (std::size_t g = 0; g < static_cast<std::size_t>(n); ++g) {
        for (std::size_t k = 0; k < k_size; ++k) draws_t[k * n + g] = c.draws[g * k_size + k];
    }

    DeviceBuffer<Team> d_home(c.home), d_away(c.away);
    DeviceBuffer<std::uint8_t> d_neutral(c.neutral);
    DeviceBuffer<double> d_draws(draws_t);
    DeviceBuffer<GameResult> d_out(static_cast<std::size_t>(n));
    if (n > 0) {
        const int blocks = (n + block_size - 1) / block_size;
        verify_games_kernel<<<blocks, block_size>>>(d_home.get(), d_away.get(), d_neutral.get(), d_draws.get(), n,
                                                    c.params, d_out.get());
        CUDA_CHECK_LAUNCH();
    }
    write_game_results(out, d_out.download());
}

}  // namespace cfb::cuda
