// DeviceBuffer<T>: an array in GPU memory that frees itself.
//
// cudaMalloc / cudaFree are CUDA's new / delete. Wrapping them in a class
// means an exception (any failed CUDA_CHECK) can't leak GPU memory, and copies
// to and from the host are one call each.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "check.cuh"

namespace cfb::cuda {

template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t n) : n_(n) {
        if (n) CUDA_CHECK(cudaMalloc(&p_, n * sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) { upload(host); }
    ~DeviceBuffer() {
        if (p_) cudaFree(p_);  // no CUDA_CHECK: destructors must not throw
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return p_; }  // device pointer: pass it to kernels, never dereference on the host
    std::size_t size() const { return n_; }

    // Host -> device and device -> host copies over PCIe. cudaMemcpy waits for
    // all earlier GPU work, so a download after a launch sees its results.
    void upload(const std::vector<T>& host) {
        if (host.size() != n_) throw std::invalid_argument("DeviceBuffer::upload: size mismatch");
        if (n_) CUDA_CHECK(cudaMemcpy(p_, host.data(), n_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> host(n_);
        if (n_) CUDA_CHECK(cudaMemcpy(host.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

private:
    T* p_ = nullptr;
    std::size_t n_ = 0;
};

}  // namespace cfb::cuda
