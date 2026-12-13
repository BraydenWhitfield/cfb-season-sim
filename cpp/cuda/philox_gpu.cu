#include "philox_gpu.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>  // cuRAND's device API (header only, no library to link)

#include <cstdio>
#include <stdexcept>

#include "check.cuh"
#include "device_buffer.cuh"

namespace cfb::cuda {

namespace {

constexpr int kBlock = 256;

int blocks_for(long long n) { return static_cast<int>((n + kBlock - 1) / kBlock); }

__global__ void philox_block_kernel(PhiloxBlock ctr, std::uint32_t k0, std::uint32_t k1, PhiloxBlock* out) {
    *out = philox4x32_10(ctr, k0, k1);  // the same function the CPU runs (philox.hpp, CFB_HD)
}

// Thread i computes number first + i on its own. Counter-based: no thread
// needs any other thread's numbers, which is why Philox suits the GPU.
__global__ void philox_stream_kernel(std::uint64_t seed, std::uint64_t season, std::uint64_t first, int n,
                                     std::uint32_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    PhiloxStream s(seed, season);
    out[i] = s(first + static_cast<std::uint64_t>(i));
}

// cuRAND keeps a state per thread and moves forward through the stream with
// each curand() call. One thread walks the whole stream here.
__global__ void curand_stream_kernel(std::uint64_t seed, std::uint64_t season, std::uint64_t first, int n,
                                     std::uint32_t* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, season, first, &state);
    for (int i = 0; i < n; ++i) out[i] = curand(&state);
}

// ---- self-test kernels: seasons x n numbers, row s = season first_season + s

// One thread per number (season s = index / n).
__global__ void selftest_each_kernel(std::uint64_t seed, std::uint64_t first_season, int n, long long total,
                                     std::uint32_t* out) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long s = i / n, k = i % n;
    PhiloxStream st(seed, first_season + static_cast<std::uint64_t>(s));
    out[i] = st(static_cast<std::uint64_t>(k));
}

// One thread per season, PhiloxStream::fill (the path fast mode uses).
__global__ void selftest_fill_kernel(std::uint64_t seed, std::uint64_t first_season, int seasons, int n,
                                     std::uint32_t* out) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= seasons) return;
    PhiloxStream st(seed, first_season + static_cast<std::uint64_t>(s));
    st.fill(0, out + static_cast<long long>(s) * n, n);
}

// One thread per season, cuRAND.
__global__ void selftest_curand_kernel(std::uint64_t seed, std::uint64_t first_season, int seasons, int n,
                                       std::uint32_t* out) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= seasons) return;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, first_season + static_cast<std::uint64_t>(s), 0, &state);
    std::uint32_t* row = out + static_cast<long long>(s) * n;
    for (int k = 0; k < n; ++k) row[k] = curand(&state);
}

}  // namespace

PhiloxBlock philox_block_gpu(PhiloxBlock ctr, std::uint32_t k0, std::uint32_t k1) {
    DeviceBuffer<PhiloxBlock> d(1);
    philox_block_kernel<<<1, 1>>>(ctr, k0, k1, d.get());
    CUDA_CHECK_LAUNCH();
    return d.download()[0];
}

std::vector<std::uint32_t> philox_stream_gpu(std::uint64_t seed, std::uint64_t season, std::uint64_t first, int n) {
    DeviceBuffer<std::uint32_t> d(static_cast<std::size_t>(n));
    if (n > 0) {
        philox_stream_kernel<<<blocks_for(n), kBlock>>>(seed, season, first, n, d.get());
        CUDA_CHECK_LAUNCH();
    }
    return d.download();
}

std::vector<std::uint32_t> curand_stream_gpu(std::uint64_t seed, std::uint64_t season, std::uint64_t first, int n) {
    DeviceBuffer<std::uint32_t> d(static_cast<std::size_t>(n));
    if (n > 0) {
        curand_stream_kernel<<<1, 1>>>(seed, season, first, n, d.get());
        CUDA_CHECK_LAUNCH();
    }
    return d.download();
}

std::string philox_selftest(std::uint64_t seed, std::uint64_t first_season, int seasons, int n) {
    if (seasons <= 0 || n <= 0) throw std::invalid_argument("--philox-selftest needs SEASONS > 0 and N > 0");
    const long long total = static_cast<long long>(seasons) * n;
    if (total > 64LL * 1024 * 1024) throw std::invalid_argument("--philox-selftest: at most 2^26 numbers");

    DeviceBuffer<std::uint32_t> each(static_cast<std::size_t>(total)), fill(static_cast<std::size_t>(total)),
        rand(static_cast<std::size_t>(total));
    selftest_each_kernel<<<blocks_for(total), kBlock>>>(seed, first_season, n, total, each.get());
    CUDA_CHECK_LAUNCH();
    selftest_fill_kernel<<<blocks_for(seasons), kBlock>>>(seed, first_season, seasons, n, fill.get());
    CUDA_CHECK_LAUNCH();
    selftest_curand_kernel<<<blocks_for(seasons), kBlock>>>(seed, first_season, seasons, n, rand.get());
    CUDA_CHECK_LAUNCH();
    const auto h_each = each.download(), h_fill = fill.download(), h_rand = rand.download();

    long long bad_each = 0, bad_fill = 0, bad_rand = 0;
    std::vector<std::uint32_t> want(static_cast<std::size_t>(n));
    for (int s = 0; s < seasons; ++s) {
        PhiloxStream host(seed, first_season + static_cast<std::uint64_t>(s));  // CPU reference
        host.fill(0, want.data(), n);
        const std::size_t row = static_cast<std::size_t>(s) * n;
        for (int k = 0; k < n; ++k) {
            bad_each += h_each[row + k] != want[k];
            bad_fill += h_fill[row + k] != want[k];
            bad_rand += h_rand[row + k] != want[k];
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "{\"numbers\": %lld, \"gpu_each_mismatches\": %lld, \"gpu_fill_mismatches\": %lld, "
                  "\"curand_mismatches\": %lld}",
                  total, bad_each, bad_fill, bad_rand);
    return buf;
}

}  // namespace cfb::cuda
