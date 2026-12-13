// Verification mode on the GPU: the games of a game cases file (verify.hpp),
// one GPU thread per game, matchup math and play both on the device.
#pragma once

#include <filesystem>

namespace cfb::cuda {

void verify_games_gpu(const std::filesystem::path& in, const std::filesystem::path& out, int block_size);

}  // namespace cfb::cuda
