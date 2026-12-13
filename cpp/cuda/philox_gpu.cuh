// Philox on the GPU: the shared philox.hpp compiled for the device, checked
// against the host version and against cuRAND (docs/cuda.md).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "philox.hpp"

namespace cfb::cuda {

// One raw Philox4x32-10 block, computed on the GPU.
PhiloxBlock philox_block_gpu(PhiloxBlock ctr, std::uint32_t k0, std::uint32_t k1);

// Numbers first .. first+n-1 of stream (seed, season): one GPU thread per number.
std::vector<std::uint32_t> philox_stream_gpu(std::uint64_t seed, std::uint64_t season, std::uint64_t first, int n);

// The same numbers from cuRAND: curand_init(seed, subsequence = season,
// offset = first), then n calls to curand().
std::vector<std::uint32_t> curand_stream_gpu(std::uint64_t seed, std::uint64_t season, std::uint64_t first, int n);

// Bulk check: the first n numbers of `seasons` streams starting at
// first_season, computed three ways on the GPU (number by number, fill(),
// cuRAND) and compared with the host PhiloxStream. Returns a JSON summary
// with the number of mismatches of each kind.
std::string philox_selftest(std::uint64_t seed, std::uint64_t first_season, int seasons, int n);

}  // namespace cfb::cuda
