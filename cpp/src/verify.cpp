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
#include "league.hpp"
#include "season.hpp"
#include "snapshot.hpp"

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

void check_draws(const std::vector<double>& d, std::int32_t season) {
    for (std::size_t i = 0; i < d.size(); ++i) {
        if (!(d[i] >= 0.0 && d[i] < 1.0)) {
            throw std::runtime_error("season " + std::to_string(season) + ": draw " + std::to_string(i) +
                                     " is outside [0, 1)");
        }
    }
}

}  // namespace

GameCases read_game_cases(const std::filesystem::path& in_path) {
    Reader r(read_bytes(in_path));
    char magic[8];
    r.take(magic, 8);
    if (std::memcmp(magic, "CFBGAME1", 8) != 0) throw std::runtime_error("not a game cases file (bad magic)");

    GameCases c;
    GameParams& p = c.params;
    const auto n_games = r.get<std::int32_t>();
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
    c.size = DrawLayout(p).size();
    const auto home_off = r.array<double>(n), home_def = r.array<double>(n), home_st = r.array<double>(n);
    const auto away_off = r.array<double>(n), away_def = r.array<double>(n), away_st = r.array<double>(n);
    c.draws = r.array<double>(n * static_cast<std::size_t>(c.size));
    c.neutral = r.array<std::uint8_t>(n);
    if (!r.at_end()) throw std::runtime_error("game cases file has extra bytes");

    // The model assumes draws in [0, 1); 1.0 would make an out-of-range
    // possession count and read past this game's draws.
    for (std::size_t i = 0; i < c.draws.size(); ++i) {
        if (!(c.draws[i] >= 0.0 && c.draws[i] < 1.0)) {
            throw std::runtime_error("draw " + std::to_string(i) + " is outside [0, 1)");
        }
    }

    c.home.resize(n);
    c.away.resize(n);
    for (std::size_t g = 0; g < n; ++g) {
        c.home[g] = Team{home_off[g], home_def[g], home_st[g]};
        c.away[g] = Team{away_off[g], away_def[g], away_st[g]};
    }
    return c;
}

void write_game_results(const std::filesystem::path& out_path, const std::vector<GameResult>& results) {
    const auto n_games = static_cast<std::int32_t>(results.size());
    const auto n = results.size();
    std::vector<std::int32_t> home_pts(n), away_pts(n), ot_rounds(n);
    for (std::size_t g = 0; g < n; ++g) {
        home_pts[g] = results[g].home_pts;
        away_pts[g] = results[g].away_pts;
        ot_rounds[g] = results[g].ot_rounds;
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

void verify_games(const std::filesystem::path& in_path, const std::filesystem::path& out_path) {
    const GameCases c = read_game_cases(in_path);
    std::vector<GameResult> results(c.home.size());
    for (std::size_t g = 0; g < results.size(); ++g) {
        results[g] = simulate_game(c.home[g], c.away[g], c.neutral[g] != 0, c.params,
                                   c.draws.data() + g * static_cast<std::size_t>(c.size));
    }
    write_game_results(out_path, results);
}

void verify_seasons(const std::filesystem::path& snapshot_dir, const std::filesystem::path& draws_path,
                    std::string_view rule_name, const std::filesystem::path& out_path) {
    const Rule rule = parse_rule(rule_name);
    const League lg = League::from_snapshot(load_snapshot(snapshot_dir));
    const std::int32_t k = DrawLayout(lg.params).size();

    // The draws file can be large, so it is read one season at a time.
    std::ifstream in(draws_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + draws_path.string());
    auto read = [&](void* dst, std::size_t n) {
        in.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (static_cast<std::size_t>(in.gcount()) != n) throw std::runtime_error("season draws file is truncated");
    };
    char magic[8];
    read(magic, 8);
    if (std::memcmp(magic, "CFBSDRW1", 8) != 0) throw std::runtime_error("not a season draws file (bad magic)");
    std::int32_t dims[6];
    read(dims, sizeof dims);
    const std::int32_t n_seasons = dims[0];
    const std::int32_t want[5] = {lg.n_games, lg.n_conf, kPlayoffGames, lg.n_teams, k};
    for (int i = 0; i < 5; ++i) {
        if (dims[i + 1] != want[i]) {
            throw std::runtime_error("season draws file does not fit this snapshot (dimension " + std::to_string(i + 1) +
                                     ": file " + std::to_string(dims[i + 1]) + ", league " + std::to_string(want[i]) +
                                     ")");
        }
    }
    if (n_seasons < 0) throw std::runtime_error("season draws file has a negative season count");

    const std::size_t n_game_draws = static_cast<std::size_t>(lg.n_games) * k;
    const std::size_t n_ccg_draws = static_cast<std::size_t>(lg.n_conf) * k;
    const std::size_t n_po_draws = static_cast<std::size_t>(kPlayoffGames) * k;
    std::vector<double> d(n_game_draws + n_ccg_draws + n_po_draws + lg.n_teams);

    std::ofstream f(out_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + out_path.string());
    f.write("CFBSRES1", 8);
    const std::int32_t header[4] = {n_seasons, lg.n_teams, lg.n_conf, kFieldSize};
    put(f, header, 4);

    SeasonWork work(lg);
    SeasonOutcome out(lg);
    Counts counts(lg.n_teams);
    for (std::int32_t s = 0; s < n_seasons; ++s) {
        read(d.data(), d.size() * sizeof(double));
        check_draws(d, s);
        ExactSeasonDraws draws{d.data(), d.data() + n_game_draws, d.data() + n_game_draws + n_ccg_draws,
                               d.data() + n_game_draws + n_ccg_draws + n_po_draws, k, &lg};
        simulate_season(lg, draws, rule, work, out);
        counts.add(out);
        put(f, out.reg_wins.data(), out.reg_wins.size());
        put(f, out.finalists.data(), out.finalists.size());
        put(f, out.champions.data(), out.champions.size());
        put(f, out.seeds.data(), out.seeds.size());
        put(f, &out.champion, 1);
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("season draws file has extra bytes");

    put(f, &counts.n_sims, 1);
    for (const auto* v : {&counts.wins_sum, &counts.made_ccg, &counts.conf_champ, &counts.cfp, &counts.bye,
                          &counts.title}) {
        put(f, v->data(), v->size());
    }
    if (!f) throw std::runtime_error("error writing " + out_path.string());
}

}  // namespace cfb
