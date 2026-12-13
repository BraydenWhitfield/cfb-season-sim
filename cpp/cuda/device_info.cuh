// What the GPU is: the numbers that decide launch configuration and
// occupancy (SM count, threads/registers/shared memory per SM), recorded with
// every benchmark.
#pragma once

#include <string>

namespace cfb::cuda {

// Number of CUDA devices; 0 if there is no usable GPU or driver (no exception).
int device_count();

// Properties of `device` as a JSON object (one line).
std::string device_info_json(int device);

}  // namespace cfb::cuda
