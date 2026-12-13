#include "hello.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.cuh"

namespace cfb::cuda {

namespace {

// What one thread records about itself.
struct ThreadRecord {
    std::uint32_t index;  // global thread index
    std::uint32_t block;  // blockIdx.x
    std::uint32_t warp;   // warp within the block
    std::uint32_t lane;   // position within the warp (0..31)
    std::uint32_t sm;     // which multiprocessor ran it
    std::uint32_t value;  // a small computation to check arithmetic: index * index + 1 (mod 2^32)
};

// __global__ = a kernel: runs on the GPU, launched from the host. Every thread
// runs this same function; the built-in variables tell a thread which one it is:
//   blockIdx.x   which block (0 .. gridDim.x-1)
//   blockDim.x   threads per block
//   threadIdx.x  which thread within the block (0 .. blockDim.x-1)
__global__ void hello_kernel(ThreadRecord* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // global index: the usual thread -> work mapping
    if (i >= n) return;  // the grid is rounded up to whole blocks: the extra threads in the last block do nothing

    std::uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));  // hardware register: SM id (for display only)

    ThreadRecord r;
    r.index = static_cast<std::uint32_t>(i);
    r.block = blockIdx.x;
    r.warp = threadIdx.x / warpSize;  // threads 0-31 are warp 0, 32-63 warp 1, ...
    r.lane = threadIdx.x % warpSize;
    r.sm = sm;
    r.value = r.index * r.index + 1u;
    out[i] = r;  // consecutive threads write consecutive records
}

}  // namespace

std::string hello(int n, int block_size) {
    if (n <= 0 || block_size <= 0) throw std::invalid_argument("--hello needs n > 0 and block size > 0");
    const int blocks = (n + block_size - 1) / block_size;  // round up

    ThreadRecord* d_out = nullptr;  // device ("d_") pointer: GPU memory, not readable on the host
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(ThreadRecord) * n));

    cudaEvent_t start, stop;  // GPU-side timestamps around the kernel
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    hello_kernel<<<blocks, block_size>>>(d_out, n);  // launch: <<<blocks per grid, threads per block>>>
    CUDA_CHECK_LAUNCH();                              // bad configuration, e.g. block_size > 1024
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));           // launches are asynchronous: wait here
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    std::vector<ThreadRecord> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, sizeof(ThreadRecord) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // Every thread must have run exactly once and computed the right value.
    std::vector<int> per_sm;
    for (int i = 0; i < n; ++i) {
        const ThreadRecord& r = out[i];
        const auto u = static_cast<std::uint32_t>(i);
        const auto t = static_cast<std::uint32_t>(i % block_size);
        if (r.index != u || r.block != u / block_size || r.warp != t / 32 || r.lane != t % 32 ||
            r.value != u * u + 1u) {
            throw std::runtime_error("hello: wrong record for thread " + std::to_string(i));
        }
        if (r.sm >= per_sm.size()) per_sm.resize(r.sm + 1);
        ++per_sm[r.sm];
    }
    int sms_used = 0;
    for (int c : per_sm) sms_used += c > 0;

    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "{\"threads\": %d, \"block_size\": %d, \"blocks\": %d, \"warps_per_block\": %d, "
                  "\"sms_used\": %d, \"kernel_ms\": %.4f, \"ok\": true}",
                  n, block_size, blocks, (block_size + 31) / 32, sms_used, ms);
    return buf;
}

}  // namespace cfb::cuda
