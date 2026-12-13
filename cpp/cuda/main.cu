// cfbsim_cuda: the GPU season simulator (Phase 3, docs/cuda.md).
//
//   cfbsim_cuda --build-info                    nvcc, host compiler and flags as JSON
//   cfbsim_cuda --device-info                   GPU properties as JSON
//   cfbsim_cuda --hello [N] [--block B]         run a test kernel on N threads (default
//                                               100000, blocks of 256) and check the result
//   cfbsim_cuda --philox-block C0,C1,C2,C3,K0,K1
//                                               one raw Philox4x32-10 block on the GPU (hex
//                                               words; same output as cfbsim)
//   cfbsim_cuda --philox-stream SEED,SEASON,N[,FIRST]
//                                               numbers FIRST..FIRST+N-1 of a season's stream,
//                                               one GPU thread per number (FIRST default 0)
//   cfbsim_cuda --curand-stream SEED,SEASON,N[,FIRST]
//                                               the same from cuRAND: curand_init(SEED,
//                                               SEASON, FIRST) + N calls to curand()
//   cfbsim_cuda --philox-selftest SEED,FIRST_SEASON,SEASONS,N
//                                               GPU vs host vs cuRAND on SEASONS x N numbers
//   cfbsim_cuda --verify-games IN --out OUT [--block B]
//                                               verification mode on the GPU (verify.hpp)
// All modes accept --device D.
//
// Exit codes: 0 ok, 1 error, 2 bad arguments, 3 no CUDA device.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "build_info_cuda.hpp"
#include "check.cuh"
#include "device_info.cuh"
#include "hello.cuh"
#include "philox_gpu.cuh"
#include "verify_games_gpu.cuh"

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: cfbsim_cuda --build-info\n"
                 "       cfbsim_cuda --device-info\n"
                 "       cfbsim_cuda --hello [N] [--block B]\n"
                 "       cfbsim_cuda --philox-block C0,C1,C2,C3,K0,K1\n"
                 "       cfbsim_cuda --philox-stream SEED,SEASON,N[,FIRST]\n"
                 "       cfbsim_cuda --curand-stream SEED,SEASON,N[,FIRST]\n"
                 "       cfbsim_cuda --philox-selftest SEED,FIRST_SEASON,SEASONS,N\n"
                 "       cfbsim_cuda --verify-games IN --out OUT [--block B]\n"
                 "       (any mode: --device D)\n");
}

std::uint64_t parse_u64(std::string_view s, int base, const char* what) {
    const std::string str(s);
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(str.c_str(), &end, base);
    if (str.empty() || str[0] == '-' || *end != '\0' || errno == ERANGE) {
        throw std::invalid_argument(std::string("bad value for ") + what + ": '" + str + "'");
    }
    return v;
}

int parse_int(std::string_view s, const char* what) {
    const std::uint64_t v = parse_u64(s, 10, what);
    if (v > 1'000'000'000) throw std::invalid_argument(std::string("value too large for ") + what);
    return static_cast<int>(v);
}

std::vector<std::uint64_t> parse_list(std::string_view s, int base, const char* what) {
    std::vector<std::uint64_t> out;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = s.find(',', start);
        out.push_back(parse_u64(s.substr(start, comma - start), base, what));
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return out;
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

void print_numbers(const std::vector<std::uint32_t>& v) {
    for (std::uint32_t x : v) std::printf("%u\n", x);
}

// SEED,SEASON,N[,FIRST]
struct StreamArgs {
    std::uint64_t seed, season, first;
    int n;
};
StreamArgs parse_stream(std::string_view s, const char* what) {
    const auto v = parse_list(s, 10, what);
    if (v.size() != 3 && v.size() != 4) throw std::invalid_argument(std::string(what) + " needs SEED,SEASON,N[,FIRST]");
    if (v[2] > 100'000'000) throw std::invalid_argument(std::string(what) + ": N too large");
    return {v[0], v[1], v.size() == 4 ? v[3] : 0, static_cast<int>(v[2])};
}

}  // namespace

int main(int argc, char** argv) {
    enum class Mode { None, BuildInfo, DeviceInfo, Hello, PhiloxBlock, PhiloxStream, CurandStream, Selftest, Verify };
    Mode mode = Mode::None;
    int device = 0, n = 100'000, block = 256;
    std::string value, out_path;  // the mode's argument, --out
    try {
        auto set_mode = [&](Mode m) {
            if (mode != Mode::None) throw std::invalid_argument("more than one mode given");
            mode = m;
        };
        for (int i = 1; i < argc; ++i) {
            const std::string_view a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(std::string(a) + " needs a value");
                return argv[++i];
            };
            if (a == "--build-info") set_mode(Mode::BuildInfo);
            else if (a == "--device-info") set_mode(Mode::DeviceInfo);
            else if (a == "--hello") {
                set_mode(Mode::Hello);
                if (i + 1 < argc && argv[i + 1][0] != '-') n = parse_int(argv[++i], "--hello");
            } else if (a == "--philox-block") { set_mode(Mode::PhiloxBlock); value = next(); }
            else if (a == "--philox-stream") { set_mode(Mode::PhiloxStream); value = next(); }
            else if (a == "--curand-stream") { set_mode(Mode::CurandStream); value = next(); }
            else if (a == "--philox-selftest") { set_mode(Mode::Selftest); value = next(); }
            else if (a == "--verify-games") { set_mode(Mode::Verify); value = next(); }
            else if (a == "--out") out_path = next();
            else if (a == "--block") block = parse_int(next(), "--block");
            else if (a == "--device") device = parse_int(next(), "--device");
            else throw std::invalid_argument("unknown argument '" + std::string(a) + "'");
        }
        if (mode == Mode::None) throw std::invalid_argument("no mode given");
        if (mode == Mode::Verify && out_path.empty()) throw std::invalid_argument("--verify-games needs --out");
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

        switch (mode) {
        case Mode::DeviceInfo: std::printf("%s\n", cfb::cuda::device_info_json(device).c_str()); break;
        case Mode::Hello: std::printf("%s\n", cfb::cuda::hello(n, block).c_str()); break;
        case Mode::PhiloxBlock: {
            const auto v = parse_list(value, 16, "--philox-block");
            if (v.size() != 6) throw std::invalid_argument("--philox-block needs 6 words");
            for (std::uint64_t w : v) {
                if (w > 0xFFFFFFFFu) throw std::invalid_argument("--philox-block words are 32-bit");
            }
            const cfb::PhiloxBlock b = cfb::cuda::philox_block_gpu(
                cfb::PhiloxBlock{{static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
                                  static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3])}},
                static_cast<std::uint32_t>(v[4]), static_cast<std::uint32_t>(v[5]));
            std::printf("%08x %08x %08x %08x\n", b[0], b[1], b[2], b[3]);
            break;
        }
        case Mode::PhiloxStream: {
            const StreamArgs s = parse_stream(value, "--philox-stream");
            print_numbers(cfb::cuda::philox_stream_gpu(s.seed, s.season, s.first, s.n));
            break;
        }
        case Mode::CurandStream: {
            const StreamArgs s = parse_stream(value, "--curand-stream");
            print_numbers(cfb::cuda::curand_stream_gpu(s.seed, s.season, s.first, s.n));
            break;
        }
        case Mode::Selftest: {
            const auto v = parse_list(value, 10, "--philox-selftest");
            if (v.size() != 4 || v[2] > 1'000'000'000 || v[3] > 1'000'000'000) {
                throw std::invalid_argument("--philox-selftest needs SEED,FIRST_SEASON,SEASONS,N");
            }
            std::printf("%s\n", cfb::cuda::philox_selftest(v[0], v[1], static_cast<int>(v[2]),
                                                           static_cast<int>(v[3])).c_str());
            break;
        }
        case Mode::Verify: cfb::cuda::verify_games_gpu(value, out_path, block); break;
        default: break;
        }
        return 0;
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
