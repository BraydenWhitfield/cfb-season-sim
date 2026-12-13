#include "device_info.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>

#include "check.cuh"

namespace cfb::cuda {

int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        cudaGetLastError();  // clear the error so later calls don't report it
        return 0;
    }
    return n;
}

namespace {

int attr(cudaDeviceAttr a, int device) {
    int v = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&v, a, device));
    return v;
}

void add(std::string& out, const char* key, long long v) {
    char buf[128];
    std::snprintf(buf, sizeof buf, ", \"%s\": %lld", key, v);
    out += buf;
}

}  // namespace

std::string device_info_json(int device) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    int driver = 0, runtime = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));

    std::string out = "{\"device\": " + std::to_string(device) + ", \"name\": \"";
    for (const char* c = prop.name; *c; ++c) {
        if (*c == '"' || *c == '\\') out += '\\';
        out += *c;
    }
    out += "\"";
    // Versions as CUDA encodes them: 1000 * major + 10 * minor (13010 = 13.1).
    add(out, "driver_cuda_version", driver);    // newest CUDA the installed driver supports
    add(out, "runtime_cuda_version", runtime);  // CUDA runtime this program was built with
    add(out, "compute_capability_major", attr(cudaDevAttrComputeCapabilityMajor, device));
    add(out, "compute_capability_minor", attr(cudaDevAttrComputeCapabilityMinor, device));
    add(out, "multiprocessors", attr(cudaDevAttrMultiProcessorCount, device));  // SMs
    add(out, "warp_size", attr(cudaDevAttrWarpSize, device));
    add(out, "max_threads_per_block", attr(cudaDevAttrMaxThreadsPerBlock, device));
    add(out, "max_threads_per_sm", attr(cudaDevAttrMaxThreadsPerMultiProcessor, device));
    add(out, "max_blocks_per_sm", attr(cudaDevAttrMaxBlocksPerMultiprocessor, device));
    add(out, "registers_per_sm", attr(cudaDevAttrMaxRegistersPerMultiprocessor, device));  // 32-bit
    add(out, "registers_per_block", attr(cudaDevAttrMaxRegistersPerBlock, device));
    add(out, "shared_mem_per_sm", attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    add(out, "shared_mem_per_block", attr(cudaDevAttrMaxSharedMemoryPerBlock, device));  // without opt-in
    add(out, "shared_mem_per_block_optin", attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    add(out, "l2_cache_bytes", attr(cudaDevAttrL2CacheSize, device));
    add(out, "constant_mem_bytes", attr(cudaDevAttrTotalConstantMemory, device));
    add(out, "global_mem_bytes", static_cast<long long>(prop.totalGlobalMem));
    add(out, "memory_bus_width_bits", attr(cudaDevAttrGlobalMemoryBusWidth, device));
    add(out, "clock_khz", attr(cudaDevAttrClockRate, device));               // max SM clock
    add(out, "memory_clock_khz", attr(cudaDevAttrMemoryClockRate, device));  // as the driver reports it
    add(out, "fp32_to_fp64_ratio", attr(cudaDevAttrSingleToDoublePrecisionPerfRatio, device));
    // 1 if a watchdog (Windows TDR, ~2 s) kills long-running kernels on this GPU:
    // long simulations must then be split into several launches.
    add(out, "kernel_timeout", attr(cudaDevAttrKernelExecTimeout, device));
    out += "}";
    return out;
}

}  // namespace cfb::cuda
