// cfbsim_cuda: the GPU season simulator (Phase 3, docs/cuda.md).
//
//   cfbsim_cuda --build-info                 nvcc, host compiler and flags as JSON
//   cfbsim_cuda --device-info [--device D]   GPU properties as JSON
//   cfbsim_cuda --hello [N] [--block B]      run a test kernel on N threads (default
//                                            100000, blocks of 256) and check the result
//
// Exit codes: 0 ok, 1 error, 2 bad arguments, 3 no CUDA device.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>

#include "build_info_cuda.hpp"
#include "check.cuh"
#include "device_info.cuh"
#include "hello.cuh"

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: cfbsim_cuda --build-info\n"
                 "       cfbsim_cuda --device-info [--device D]\n"
                 "       cfbsim_cuda --hello [N] [--block B] [--device D]\n");
}

int parse_int(std::string_view s, const char* what) {
    char* end = nullptr;
    const std::string str(s);
    const long v = std::strtol(str.c_str(), &end, 10);
    if (str.empty() || *end != '\0' || v < 0 || v > 1'000'000'000) {
        throw std::invalid_argument(std::string("bad value for ") + what + ": '" + str + "'");
    }
    return static_cast<int>(v);
}

// JSON string literal: quotes and backslashes escaped (the flags contain both).
std::string json_str(std::string_view s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

void print_build_info() {
    namespace bi = cfb::cuda_build_info;
    std::printf("{\"nvcc_version\": %s, \"cuda_architectures\": %s, \"cuda_flags\": %s, "
                "\"host_compiler_id\": %s, \"host_compiler_version\": %s, \"build_type\": %s}\n",
                json_str(bi::nvcc_version).c_str(), json_str(bi::cuda_architectures).c_str(),
                json_str(bi::cuda_flags).c_str(), json_str(bi::host_compiler_id).c_str(),
                json_str(bi::host_compiler_version).c_str(), json_str(bi::build_type).c_str());
}

}  // namespace

int main(int argc, char** argv) {
    enum class Mode { None, BuildInfo, DeviceInfo, Hello } mode = Mode::None;
    int device = 0, n = 100'000, block = 256;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view a = argv[i];
            auto next = [&](const char* what) -> std::string_view {
                if (i + 1 >= argc) throw std::invalid_argument(std::string(what) + " needs a value");
                return argv[++i];
            };
            if (a == "--build-info") mode = Mode::BuildInfo;
            else if (a == "--device-info") mode = Mode::DeviceInfo;
            else if (a == "--hello") {
                mode = Mode::Hello;
                if (i + 1 < argc && argv[i + 1][0] != '-') n = parse_int(argv[++i], "--hello");
            } else if (a == "--block") block = parse_int(next("--block"), "--block");
            else if (a == "--device") device = parse_int(next("--device"), "--device");
            else throw std::invalid_argument("unknown argument '" + std::string(a) + "'");
        }
        if (mode == Mode::None) throw std::invalid_argument("no mode given");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        usage();
        return 2;
    }

    try {
        if (mode == Mode::BuildInfo) {
            print_build_info();
            return 0;
        }
        const int count = cfb::cuda::device_count();
        if (count == 0) {
            std::fprintf(stderr, "error: no CUDA device (GPU or driver missing)\n");
            return 3;
        }
        if (device >= count) {
            std::fprintf(stderr, "error: device %d does not exist (%d found)\n", device, count);
            return 2;
        }
        CUDA_CHECK(cudaSetDevice(device));
        if (mode == Mode::DeviceInfo) std::printf("%s\n", cfb::cuda::device_info_json(device).c_str());
        else std::printf("%s\n", cfb::cuda::hello(n, block).c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
