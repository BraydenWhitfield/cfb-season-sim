// One simulated season on the GPU: the device twin of cpp/src/season.cpp.
//
// Each GPU thread runs one season start to finish with these functions. They
// follow season.cpp step by step (same keys, same order of operations, same
// stable ordering), so the GPU reproduces the C++ fast mode season for season
// (tests/test_cuda_season.py):
//
//   regular season -> records -> conference standings -> title games
//   -> committee ranking -> CFP field and seeds -> playoff -> champion
//
// Differences from the C++ code are only in *how*, never in *what*:
//   - Scratch lives in fixed-size arrays (SeasonScratch) instead of
//     std::vector: a GPU thread can't allocate memory.
//   - std::stable_sort becomes an insertion sort, which is also stable. Any
//     stable sort with the same comparator and the same starting order gives
//     the same result, so the orders are identical.
//   - The random tiebreak is compared as the raw uint32 (the C++ code converts
//     it to a double first: same order).
#pragma once

#include <cstdint>

#include "game.hpp"
#include "league.hpp"
#include "league_gpu.cuh"
#include "philox.hpp"
#include "season.hpp"

namespace cfb::cuda {

// One committee-ranking entry: the team's sort key stored next to its id, so a
// comparison reads the key from the element itself instead of looking it up in
// a separate array through the id (optimization round 2, docs/cuda.md).
// "Higher key first": key = SOR for rule sor, -(losses) for rule losses.
struct alignas(16) RankEntry {
    double key;
    std::int32_t team;
};

// One thread's scratch for one season (SeasonWork + SeasonOutcome).
// Declared as a local variable in the kernel, so it lives in "local memory":
// private to the thread, physically in GPU DRAM, cached in L1/L2.
struct SeasonScratch {
    std::uint32_t tiebreak[kMaxTeams];
    std::int32_t wins[kMaxTeams], losses[kMaxTeams], conf_wins[kMaxTeams], conf_games[kMaxTeams];
    std::int32_t h2h[kMaxH2H];  // conference-game wins by member pair
    std::int32_t c_wins[kMaxTeams], c_losses[kMaxTeams];  // committee record: title game included
    double ccg_p[kMaxTeams];
    RankEntry ranking[kMaxFbs];  // committee ranking, best first
    std::uint8_t is_champion[kMaxTeams], in_field[kMaxTeams];
    // outcome (reg_wins = wins)
    std::int32_t finalists[2 * kMaxConf], champions[kMaxConf];
    std::int32_t seeds[kFieldSize];
    std::int32_t champion;
};

// ---- random numbers: one Philox block cached in registers
//
// PhiloxStream (philox.hpp) keeps its cached block in an array indexed by
// n % 4 at run time. A GPU thread can't index its registers, so the compiler
// puts such an array in local memory (DRAM, behind L1/L2). RegisterStream
// keeps the 4 words in 4 named variables and picks one with selects
// (k == 0 ? w0 : ...), which the compiler can keep in registers. Same numbers,
// same stream layout.
class RegisterStream {
public:
    __device__ RegisterStream(std::uint64_t seed, std::uint64_t season)
        : k0_(static_cast<std::uint32_t>(seed)), k1_(static_cast<std::uint32_t>(seed >> 32)),
          s0_(static_cast<std::uint32_t>(season)), s1_(static_cast<std::uint32_t>(season >> 32)) {}

    __device__ std::uint32_t operator()(std::uint64_t n) {
        const std::uint64_t block = n >> 2;
        if (block != block_) {
            const PhiloxBlock b = philox4x32_10(
                PhiloxBlock{{static_cast<std::uint32_t>(block), static_cast<std::uint32_t>(block >> 32), s0_, s1_}},
                k0_, k1_);
            w0_ = b[0];
            w1_ = b[1];
            w2_ = b[2];
            w3_ = b[3];
            block_ = block;
        }
        const std::uint32_t k = static_cast<std::uint32_t>(n) & 3u;
        return k == 0 ? w0_ : (k == 1 ? w1_ : (k == 2 ? w2_ : w3_));
    }

private:
    std::uint32_t k0_, k1_, s0_, s1_;
    std::uint64_t block_ = ~std::uint64_t{0};  // no block computed yet
    std::uint32_t w0_ = 0, w1_ = 0, w2_ = 0, w3_ = 0;
};

// The device twin of FastSeasonDraws (season.hpp): the same numbers.
//
// Season s reads Philox stream (seed, s); game slot j owns numbers
// j*K .. j*K+K-1 (regular games, then one slot per conference, then the 11
// playoff games), followed by one tiebreak number per team.
//
// Unlike FastSeasonDraws, a game's numbers are not generated into a buffer
// first: they come straight from the register cache, in the order the game
// reads them (0, 31, then the possessions). That costs about 2 extra Philox
// blocks per game (blocks 0 and 7 are computed twice) but keeps the whole
// game out of local memory (docs/cuda.md, optimization round 1).
class GpuDraws {
public:
    __device__ GpuDraws(const DeviceLeague& lg, std::uint64_t seed, std::uint64_t season)
        : lg_(lg), stream_(seed, season) {}

    __device__ GameResult regular(std::int32_t g) { return play(g, lg_.game_thresholds[g]); }
    __device__ GameResult title(std::int32_t c, const Matchup& m) { return play(lg_.n_games + c, to_thresholds(m)); }
    __device__ GameResult playoff(std::int32_t slot, const Matchup& m) {
        return play(lg_.n_games + lg_.n_conf + slot, to_thresholds(m));
    }
    __device__ std::uint32_t tiebreak(std::int32_t t) {
        const std::uint64_t base = static_cast<std::uint64_t>(lg_.n_games + lg_.n_conf + kPlayoffGames) *
                                   static_cast<std::uint64_t>(lg_.draws_per_game);
        return stream_(base + static_cast<std::uint64_t>(t));
    }

private:
    __device__ GameResult play(std::int32_t slot, const MatchupThresholds& m) {
        const std::uint64_t base = static_cast<std::uint64_t>(slot) * static_cast<std::uint64_t>(lg_.draws_per_game);
        return play_game_t(m, [&](std::int32_t i) { return stream_(base + static_cast<std::uint64_t>(i)); },
                           lg_.params);
    }

    const DeviceLeague& lg_;
    RegisterStream stream_;
};

namespace detail {

// 0 games counts as 1/2 (season.cpp pct()).
__device__ inline void pct(std::int64_t w, std::int64_t g, std::int64_t& num, std::int64_t& den) {
    if (g) { num = w; den = g; } else { num = 1; den = 2; }
}

// Stable insertion sort of a[0..n) by less(x, y) ("x goes before y").
template <class T, class Less>
__device__ void insertion_sort(T* a, std::int32_t n, Less less) {
    for (std::int32_t i = 1; i < n; ++i) {
        const T x = a[i];
        std::int32_t j = i - 1;
        while (j >= 0 && less(x, a[j])) {  // strictly better only: equal keys keep their order
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = x;
    }
}

// ---- 1-2. regular season and records (season.cpp regular_season)
__device__ inline void regular_season(const DeviceLeague& lg, GpuDraws& draws, SeasonScratch& w) {
    for (std::int32_t t = 0; t < lg.n_teams; ++t) w.wins[t] = w.losses[t] = w.conf_wins[t] = w.conf_games[t] = 0;
    for (std::int32_t i = 0; i < lg.h2h_size; ++i) w.h2h[i] = 0;

    for (std::int32_t g = 0; g < lg.n_games; ++g) {
        std::int32_t hp, ap;
        if (lg.game_played[g]) {  // real result, fixed
            hp = lg.game_home_pts[g];
            ap = lg.game_away_pts[g];
        } else {
            const GameResult r = draws.regular(g);
            hp = r.home_pts;
            ap = r.away_pts;
        }
        const std::int32_t h = lg.game_home[g], a = lg.game_away[g];
        const std::int32_t win = hp > ap ? h : a, loss = hp > ap ? a : h;
        ++w.wins[win];
        ++w.losses[loss];
        if (lg.game_conf[g]) {
            ++w.conf_wins[win];
            ++w.conf_games[h];
            ++w.conf_games[a];
            const std::int32_t c = lg.team_conf[win];
            if (c >= 0 && c == lg.team_conf[loss]) {
                const std::int32_t m = lg.member_start[c + 1] - lg.member_start[c];
                ++w.h2h[lg.h2h_offset[c] + lg.member_pos[win] * m + lg.member_pos[loss]];
            }
        }
    }
}

// ---- 3. conference standings (season.cpp conference_standings)
// Writes conference c's members, best first, to order[0 .. m).
__device__ inline void conference_standings(const DeviceLeague& lg, const SeasonScratch& w, std::int32_t c,
                                            std::int32_t* order) {
    const std::int32_t base = lg.member_start[c], m = lg.member_start[c + 1] - base;
    const std::int32_t* mem = lg.members + base;
    const std::int32_t* h2h = w.h2h + lg.h2h_offset[c];
    std::int64_t cp_n[kMaxConfSize], cp_d[kMaxConfSize], hh_n[kMaxConfSize], hh_d[kMaxConfSize],
        op_n[kMaxConfSize], op_d[kMaxConfSize];

    // Key 1: conference win %.
    for (std::int32_t i = 0; i < m; ++i) pct(w.conf_wins[mem[i]], w.conf_games[mem[i]], cp_n[i], cp_d[i]);
    // Key 2: win % in games among the teams tied with i on key 1.
    for (std::int32_t i = 0; i < m; ++i) {
        std::int64_t won = 0, lost = 0;
        for (std::int32_t j = 0; j < m; ++j) {
            if (j != i && cp_n[j] * cp_d[i] == cp_n[i] * cp_d[j]) {
                won += h2h[i * m + j];
                lost += h2h[j * m + i];
            }
        }
        pct(won, won + lost, hh_n[i], hh_d[i]);
    }
    // Key 3: overall win %.
    for (std::int32_t i = 0; i < m; ++i) {
        pct(w.wins[mem[i]], w.wins[mem[i]] + w.losses[mem[i]], op_n[i], op_d[i]);
    }

    for (std::int32_t i = 0; i < m; ++i) order[i] = i;  // member positions, ascending team id
    insertion_sort(order, m, [&](std::int32_t a, std::int32_t b) {
        std::int64_t x = cp_n[a] * cp_d[b], y = cp_n[b] * cp_d[a];
        if (x != y) return x > y;
        x = hh_n[a] * hh_d[b];
        y = hh_n[b] * hh_d[a];
        if (x != y) return x > y;
        x = op_n[a] * op_d[b];
        y = op_n[b] * op_d[a];
        if (x != y) return x > y;
        const double ra = lg.team_rating[mem[a]], rb = lg.team_rating[mem[b]];  // key 4: rating
        if (ra != rb) return ra > rb;
        return w.tiebreak[mem[a]] < w.tiebreak[mem[b]];                         // key 5: random
    });
    for (std::int32_t i = 0; i < m; ++i) order[i] = mem[order[i]];  // positions -> team ids
}

// ---- 5. committee ranking (season.cpp committee_ranking)
__device__ inline void committee_ranking(const DeviceLeague& lg, SeasonScratch& w, Rule rule) {
    for (std::int32_t t = 0; t < lg.n_teams; ++t) {
        w.c_wins[t] = w.wins[t];
        w.c_losses[t] = w.losses[t];
        w.ccg_p[t] = 0.0;  // benchmark's win probability in the title game
    }
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        const std::int32_t s1 = w.finalists[2 * c], s2 = w.finalists[2 * c + 1];
        if (s1 < 0) continue;
        const bool host_is_seed1 = !lg.conf_ccg_neutral[c];
        const int site1 = host_is_seed1 ? 2 : 1;  // bench_p column for seed 1's site
        const int site2 = host_is_seed1 ? 0 : 1;
        w.ccg_p[s1] = lg.bench_p[s2 * 3 + site1];
        w.ccg_p[s2] = lg.bench_p[s1 * 3 + site2];
        const std::int32_t champ = w.champions[c];
        ++w.c_wins[champ];
        ++w.c_losses[champ == s1 ? s2 : s1];
    }

    // Entries in ascending team id, as std::stable_sort starts from iota.
    // The key gives the same order as season.cpp's comparator on the first
    // key: SOR higher first; for losses, -(losses) higher first is exactly
    // "fewer losses first" (small integers are exact doubles).
    for (std::int32_t t = 0; t < lg.n_fbs; ++t) {
        const double key = rule == Rule::Sor
                               ? static_cast<double>(w.c_wins[t]) - lg.bench_exp_reg[t] - w.ccg_p[t]
                               : -static_cast<double>(w.c_losses[t]);
        w.ranking[t] = RankEntry{key, t};
    }
    // Ties on the key (rare) fall back to rating, then the random tiebreak:
    // only then are other arrays read through the team id.
    insertion_sort(w.ranking, lg.n_fbs, [&](const RankEntry& x, const RankEntry& y) {
        if (x.key != y.key) return x.key > y.key;
        const double rx = lg.team_rating[x.team], ry = lg.team_rating[y.team];
        if (rx != ry) return rx > ry;
        return w.tiebreak[x.team] < w.tiebreak[y.team];
    });
}

// ---- 6. CFP field (season.cpp select_cfp): 5 best-ranked champions + 7 best others.
__device__ inline void select_cfp(const DeviceLeague& lg, SeasonScratch& w) {
    for (std::int32_t t = 0; t < lg.n_teams; ++t) w.is_champion[t] = w.in_field[t] = 0;
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        if (w.champions[c] >= 0) w.is_champion[w.champions[c]] = 1;
    }
    int n_auto = 0;
    for (std::int32_t i = 0; i < lg.n_fbs && n_auto < kAutoBids; ++i) {
        const std::int32_t t = w.ranking[i].team;
        if (w.is_champion[t]) { w.in_field[t] = 1; ++n_auto; }
    }
    int n_large = 0;
    for (std::int32_t i = 0; i < lg.n_fbs && n_large < kFieldSize - n_auto; ++i) {
        const std::int32_t t = w.ranking[i].team;
        if (!w.in_field[t]) { w.in_field[t] = 2; ++n_large; }  // 2: at-large
    }
    int s = 0;
    for (std::int32_t i = 0; i < lg.n_fbs && s < kFieldSize; ++i) {
        const std::int32_t t = w.ranking[i].team;
        if (w.in_field[t]) w.seeds[s++] = t;
    }
}

}  // namespace detail

// The whole season (season.cpp simulate_season). Results in w: wins (= the
// regular-season wins), finalists, champions, seeds, champion.
__device__ inline void simulate_season_gpu(const DeviceLeague& lg, GpuDraws& draws, Rule rule, SeasonScratch& w) {
    for (std::int32_t t = 0; t < lg.n_teams; ++t) w.tiebreak[t] = draws.tiebreak(t);

    // 1-2. Regular season and records.
    detail::regular_season(lg, draws, w);

    // 3-4. Standings, title games, champions.
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        w.finalists[2 * c] = w.finalists[2 * c + 1] = -1;
        w.champions[c] = -1;
    }
    std::int32_t order[kMaxConfSize];
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        if (!lg.conf_crowns[c]) continue;
        detail::conference_standings(lg, w, c, order);
        if (lg.conf_has_ccg[c]) {
            const std::int32_t s1 = order[0], s2 = order[1];
            const bool neutral = lg.conf_ccg_neutral[c] != 0;  // otherwise at #1's stadium
            const GameResult r = draws.title(c, prepare_matchup(lg.teams[s1], lg.teams[s2], neutral, lg.params));
            w.finalists[2 * c] = s1;
            w.finalists[2 * c + 1] = s2;
            w.champions[c] = r.home_pts > r.away_pts ? s1 : s2;
        } else {
            w.champions[c] = order[0];
        }
    }

    // 5-6. Committee ranking and CFP field.
    detail::committee_ranking(lg, w, rule);
    detail::select_cfp(lg, w);

    // 7. Playoff. The better seed is "home"; first-round games are at its stadium.
    // Seeds 5v12, 6v11, 7v10, 8v9; seed 1 meets the 8v9 winner (game 3), 2 the
    // 7v10 winner, ...; semifinals QF0 v QF3 and QF1 v QF2.
    auto game = [&](std::int32_t slot, int seed_a, int seed_b, bool neutral) {
        const int hi = seed_a < seed_b ? seed_a : seed_b, lo = seed_a < seed_b ? seed_b : seed_a;
        const std::int32_t h = w.seeds[hi - 1], a = w.seeds[lo - 1];
        const GameResult r = draws.playoff(slot, prepare_matchup(lg.teams[h], lg.teams[a], neutral, lg.params));
        return r.home_pts > r.away_pts ? hi : lo;
    };
    const int fr_hi[4] = {5, 6, 7, 8}, fr_lo[4] = {12, 11, 10, 9};
    const int qf_vs_fr[4] = {3, 2, 1, 0};
    int fr[4], qf[4], sf[2];
    for (int i = 0; i < 4; ++i) fr[i] = game(i, fr_hi[i], fr_lo[i], false);
    for (int i = 0; i < 4; ++i) qf[i] = game(4 + i, i + 1, fr[qf_vs_fr[i]], true);
    sf[0] = game(8, qf[0], qf[3], true);
    sf[1] = game(9, qf[1], qf[2], true);
    w.champion = w.seeds[game(10, sf[0], sf[1], true) - 1];
}

}  // namespace cfb::cuda
