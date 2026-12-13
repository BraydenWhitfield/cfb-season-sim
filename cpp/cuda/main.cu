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
//   cfbsim_cuda --snapshot DIR --sims N [options]
//                                               fast mode on the GPU: one thread per season,
//                                               the same seasons as cfbsim --sims (run_gpu.cuh)
//       --seed S          Philox seed (default 1)
//       --rule R          sor (default) or losses
//       --block B         threads (= seasons) per block, a multiple of 32 (default 128)
//       --batch K         seasons per kernel launch (default 262144; Windows stops kernels
//                         that run longer than ~2 s)
//       --home-field X    override the snapshot's home-field points (power checks)
//       --warmup W        untimed warm-up seasons first (seed + 1)
//       --odds F / --counts F / --season-out F   the same files as cfbsim
//       --timing F        timing, kernel and device information as JSON
// All modes accept --device D.
//
// Exit codes: 0 ok, 1 error, 2 bad arguments, 3 no CUDA device.
#include <cerrno>
#include <charconv>
#include <chrono>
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
#include "league.hpp"
#include "output.hpp"
#include "philox_gpu.cuh"
#include "platform.hpp"
#include "run_gpu.cuh"
#include "snapshot.hpp"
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
                 "       cfbsim_cuda --snapshot DIR --sims N [--seed S] [--rule sor|losses] [--block B]\n"
                 "              [--batch K] [--home-field X] [--warmup W] [--odds F] [--counts F]\n"
                 "              [--season-out F] [--timing F]\n"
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

// Minimal JSON object writer for --timing.
class Json {
public:
    Json& str(const char* key, std::string_view v) { return raw(key, json_str(v)); }
    Json& num(const char* key, double v) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", v);
        return raw(key, buf);
    }
    Json& raw(const char* key, const std::string& v) {
        out_ += (out_.empty() ? "{" : ", ") + json_str(key) + ": " + v;
        return *this;
    }
    std::string done() const { return out_ + "}\n"; }

private:
    std::string out_;
};

struct FastArgs {
    std::string snapshot, sims, seed = "1", rule = "sor", batch = "262144", home_field, warmup = "0";
    std::string odds, counts, season_out, timing;
};

int run_fast_mode(const FastArgs& a, int block, int device) {
    cfb::cuda::GpuRunOptions opt;
    opt.n_sims = static_cast<std::int64_t>(parse_u64(a.sims, 10, "--sims"));
    opt.seed = parse_u64(a.seed, 10, "--seed");
    if (a.rule != "sor" && a.rule != "losses") throw std::invalid_argument("--rule must be sor or losses");
    opt.rule = cfb::parse_rule(a.rule);
    opt.block = block;
    opt.batch = static_cast<std::int64_t>(parse_u64(a.batch, 10, "--batch"));
    opt.keep_outcomes = !a.season_out.empty();
    const auto n_warmup = static_cast<std::int64_t>(parse_u64(a.warmup, 10, "--warmup"));
    if (opt.n_sims < 1 || opt.batch < 1) throw std::invalid_argument("--sims and --batch must be >= 1");
    (void)cfb::cuda::kernel_info(block);  // reject a bad block size before loading anything

    const auto t0 = std::chrono::steady_clock::now();
    const cfb::Snapshot snap = cfb::load_snapshot(a.snapshot);
    cfb::GameParams params = cfb::GameParams::from_meta(snap.meta);
    if (!a.home_field.empty()) {
        double hf = 0.0;
        const char* b = a.home_field.data();
        const char* e = b + a.home_field.size();
        auto [end, ec] = std::from_chars(b, e, hf);
        if (ec != std::errc() || end != e) throw std::invalid_argument("bad --home-field '" + a.home_field + "'");
        params.home_field = hf;
    }
    const cfb::League lg = cfb::League::from_snapshot(snap, params);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (n_warmup > 0) {  // untimed: first-launch costs (local memory allocation, clocks ramping up)
        cfb::cuda::GpuRunOptions w = opt;
        w.n_sims = n_warmup;
        w.seed = opt.seed + 1;
        w.keep_outcomes = false;
        (void)cfb::cuda::run_gpu(lg, w);
    }
    cfb::cuda::GpuRunInfo info;
    const cfb::RunResult r = cfb::cuda::run_gpu(lg, opt, &info);
    std::printf("%s\n", snap.meta.label.c_str());
    std::printf("%lld seasons, GPU, blocks of %d, %lld launches: %.3f s (%.0f seasons/s; kernels %.3f s)\n",
                static_cast<long long>(opt.n_sims), block, static_cast<long long>(info.launches), r.sim_seconds,
                opt.n_sims / r.sim_seconds, info.kernel_seconds);
    if (!a.odds.empty()) cfb::write_odds_csv(a.odds, snap, lg, r.counts);
    if (!a.counts.empty()) cfb::write_counts_csv(a.counts, snap, r.counts);
    if (!a.season_out.empty()) cfb::write_season_results(a.season_out, lg, r);
    if (!a.timing.empty()) {
        namespace bi = cfb::cuda_build_info;
        Json j;
        j.str("impl", "cuda").str("snapshot", a.snapshot).num("n_sims", static_cast<double>(opt.n_sims));
        j.num("seed", static_cast<double>(opt.seed)).str("rule", a.rule).num("block", block);
        j.num("batch", static_cast<double>(opt.batch)).num("launches", static_cast<double>(info.launches));
        j.num("warmup_seasons", static_cast<double>(n_warmup)).num("home_field", lg.params.home_field);
        j.num("load_seconds", load_s).num("setup_seconds", info.setup_seconds);
        j.num("sim_seconds", r.sim_seconds).num("kernel_seconds", info.kernel_seconds);
        j.num("seasons_per_second", opt.n_sims / r.sim_seconds);
        j.num("kernel_seasons_per_second", opt.n_sims / info.kernel_seconds);
        j.num("peak_mem_mib", cfb::peak_memory_mib());  // host process, like cfbsim
        j.num("registers_per_thread", info.registers_per_thread);
        j.num("local_bytes_per_thread", static_cast<double>(info.local_bytes_per_thread));
        j.num("shared_bytes_per_block", static_cast<double>(info.shared_bytes_per_block));
        j.num("blocks_per_sm", info.blocks_per_sm).num("theoretical_occupancy", info.occupancy);
        j.raw("device", cfb::cuda::device_info_json(device));
        j.str("nvcc_version", bi::nvcc_version).str("cuda_flags", bi::cuda_flags);
        j.str("host_compiler", std::string(bi::host_compiler_id) + " " + bi::host_compiler_version);
        j.str("build_type", bi::build_type);
        std::FILE* f = std::fopen(a.timing.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + a.timing);
        const std::string text = j.done();
        std::fwrite(text.data(), 1, text.size(), f);
        std::fclose(f);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    enum class Mode { None, BuildInfo, DeviceInfo, Hello, PhiloxBlock, PhiloxStream, CurandStream, Selftest, Verify, Fast };
    Mode mode = Mode::None;
    int device = 0, n = 100'000, block = -1;  // block: each mode has its own default
    std::string value, out_path;  // the mode's argument, --out
    FastArgs fast;
    const std::pair<const char*, std::string*> fast_valued[] = {
        {"--snapshot", &fast.snapshot}, {"--seed", &fast.seed}, {"--rule", &fast.rule},
        {"--batch", &fast.batch},       {"--home-field", &fast.home_field}, {"--warmup", &fast.warmup},
        {"--odds", &fast.odds},         {"--counts", &fast.counts},         {"--season-out", &fast.season_out},
        {"--timing", &fast.timing},
    };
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
            else if (a == "--sims") { set_mode(Mode::Fast); fast.sims = next(); }
            else if (a == "--out") out_path = next();
            else if (a == "--block") block = parse_int(next(), "--block");
            else if (a == "--device") device = parse_int(next(), "--device");
            else {
                std::string* target = nullptr;
                for (const auto& [name, t] : fast_valued) {
                    if (a == name) target = t;
                }
                if (!target) throw std::invalid_argument("unknown argument '" + std::string(a) + "'");
                *target = next();
            }
        }
        if (mode == Mode::Fast && fast.snapshot.empty()) throw std::invalid_argument("--sims needs --snapshot");
        if (block < 0) block = mode == Mode::Fast ? 128 : 256;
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
        case Mode::Fast: return run_fast_mode(fast, block, device);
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
