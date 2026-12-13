#include "verify.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game.hpp"

namespace cfb {

namespace {

// Reads fixed-size values from a byte buffer in order. memcpy (not a pointer
// cast) is the portable way to read a double from arbitrary bytes.
class Reader {
public:
    explicit Reader(std::vector<char> bytes) : b_(std::move(bytes)) {}

    template <class T>
    T get() {
        T v;
        take(&v, sizeof v);
        return v;
    }

    template <class T>
    std::vector<T> array(std::size_t n) {
        std::vector<T> v(n);
        take(v.data(), n * sizeof(T));
        return v;
    }

    void take(void* dst, std::size_t n) {
        if (n > b_.size() - pos_) throw std::runtime_error("game cases file is truncated");
        std::memcpy(dst, b_.data() + pos_, n);
        pos_ += n;
    }

    bool at_end() const { return pos_ == b_.size(); }

private:
    std::vector<char> b_;
    std::size_t pos_ = 0;
};

std::vector<char> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

template <class T>
void put(std::ofstream& f, const T* data, std::size_t n) {
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(T)));
}

}  // namespace

void verify_games(const std::filesystem::path& in_path, const std::filesystem::path& out_path) {
    Reader r(read_bytes(in_path));
    char magic[8];
    r.take(magic, 8);
    if (std::memcmp(magic, "CFBGAME1", 8) != 0) throw std::runtime_error("not a game cases file (bad magic)");

    const auto n_games = r.get<std::int32_t>();
    GameParams p;
    p.poss_min = r.get<std::int32_t>();
    p.poss_max = r.get<std::int32_t>();
    p.max_ot_rounds = r.get<std::int32_t>();
    p.avg_off = r.get<double>();
    p.avg_def = r.get<double>();
    p.home_field = r.get<double>();
    p.fg_per_td = r.get<double>();
    p.min_expected = r.get<double>();
    p.max_score_prob = r.get<double>();
    p.late_fg_prob = r.get<double>();
    p.ot_td_avg = r.get<double>();
    p.ot_fg_share = r.get<double>();
    p.two_pt_avg = r.get<double>();
    if (n_games < 0 || p.poss_min < 1 || p.poss_max < p.poss_min || p.max_ot_rounds < 0) {
        throw std::runtime_error("game cases file has invalid sizes or parameters");
    }

    const auto n = static_cast<std::size_t>(n_games);
    const auto size = static_cast<std::size_t>(DrawLayout(p).size());
    const auto home_off = r.array<double>(n), home_def = r.array<double>(n), home_st = r.array<double>(n);
    const auto away_off = r.array<double>(n), away_def = r.array<double>(n), away_st = r.array<double>(n);
    const auto draws = r.array<double>(n * size);
    const auto neutral = r.array<std::uint8_t>(n);
    if (!r.at_end()) throw std::runtime_error("game cases file has extra bytes");

    // The model assumes draws in [0, 1); 1.0 would make an out-of-range
    // possession count and read past this game's draws.
    for (std::size_t i = 0; i < draws.size(); ++i) {
        if (!(draws[i] >= 0.0 && draws[i] < 1.0)) {
            throw std::runtime_error("draw " + std::to_string(i) + " is outside [0, 1)");
        }
    }

    std::vector<std::int32_t> home_pts(n), away_pts(n), ot_rounds(n);
    for (std::size_t g = 0; g < n; ++g) {
        const Team home{home_off[g], home_def[g], home_st[g]};
        const Team away{away_off[g], away_def[g], away_st[g]};
        const GameResult res = simulate_game(home, away, neutral[g] != 0, p, draws.data() + g * size);
        home_pts[g] = res.home_pts;
        away_pts[g] = res.away_pts;
        ot_rounds[g] = res.ot_rounds;
    }

    std::ofstream f(out_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + out_path.string());
    f.write("CFBGRES1", 8);
    put(f, &n_games, 1);
    put(f, home_pts.data(), n);
    put(f, away_pts.data(), n);
    put(f, ot_rounds.data(), n);
    if (!f) throw std::runtime_error("error writing " + out_path.string());
}

}  // namespace cfb
