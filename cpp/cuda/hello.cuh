// A first kernel: proves code runs on the GPU and shows how threads are
// numbered. Each thread writes down who it is; the host checks every entry.
#pragma once

#include <cstdint>
#include <string>

namespace cfb::cuda {

// Launches n threads in blocks of block_size, copies the records back,
// checks them, and returns a JSON summary. Throws on any mismatch or CUDA error.
std::string hello(int n, int block_size);

}  // namespace cfb::cuda
