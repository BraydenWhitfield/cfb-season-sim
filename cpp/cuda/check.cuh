// Error checking for CUDA runtime calls.
//
// Every CUDA runtime function returns a cudaError_t, and errors are easy to
// lose: a kernel launch itself returns nothing, and a fault inside a kernel is
// only reported by a *later* call (often cudaDeviceSynchronize or a copy).
// CUDA_CHECK turns any error into an exception naming the call and the line;
// check_launch() picks up launch-configuration errors (for example too many
// threads per block) right after a <<<...>>> launch.
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace cfb::cuda {

struct CudaError : std::runtime_error {
    cudaError_t code;
    CudaError(cudaError_t c, const std::string& what) : std::runtime_error(what), code(c) {}
};

inline void check(cudaError_t err, const char* call, const char* file, int line) {
    if (err != cudaSuccess) {
        throw CudaError(err, std::string(call) + " failed at " + file + ":" + std::to_string(line) + ": " +
                                 cudaGetErrorName(err) + " (" + cudaGetErrorString(err) + ")");
    }
}

}  // namespace cfb::cuda

#define CUDA_CHECK(call) ::cfb::cuda::check((call), #call, __FILE__, __LINE__)

// After a kernel launch: errors in the launch configuration itself.
#define CUDA_CHECK_LAUNCH() ::cfb::cuda::check(cudaGetLastError(), "kernel launch", __FILE__, __LINE__)
