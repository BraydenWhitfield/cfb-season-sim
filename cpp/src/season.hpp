// One simulated season, start to finish: the C++ twin of season_ref.simulate_season.
//
//   regular season -> records -> conference standings -> title games
//   -> committee ranking -> CFP field and seeds -> playoff -> champion
//
// simulate_season is a template over where the random numbers come from
// (the "draw source"), so the same pipeline runs in verification mode (draw
// lists exported by Python) and fast mode (Philox), both below. A draw source
// provides:
//
//   GameResult regular(g)            regular-season game g (counted games only)
//   GameResult title(c, matchup)     conference c's title game
//   GameResult playoff(slot, matchup)  playoff game 0..10 (docs/season_rules.md section 6)
//   double tiebreak(t)               team t's random tiebreak number (lower first)
#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include "game.hpp"
#include "league.hpp"
#include "philox.hpp"

namespace cfb {

enum class Rule { Sor, Losses };  // committee ranking stand-in (docs/season_rules.md section 4)

Rule parse_rule(std::string_view name);  // "sor" or "losses"; throws otherwise

// What one season produced (season_ref.SeasonOutcome).
struct SeasonOutcome {
    std::vector<std::int32_t> reg_wins;   // (n_teams) regular-season wins, title games excluded
    std::vector<std::int32_t> finalists;  // (n_conf x 2) #1 and #2 seeds, -1 if no title game
    std::vector<std::int32_t> champions;  // (n_conf) -1 if the conference crowns none
    std::array<std::int32_t, kFieldSize> seeds{};  // team ids in seed order
    std::int32_t champion = -1;           // national champion

    explicit SeasonOutcome(const League& lg)
        : reg_wins(lg.n_teams), finalists(static_cast<std::size_t>(lg.n_conf) * 2), champions(lg.n_conf) {}
};

// Scratch buffers for one season, allocated once and reused, so the season
// loop does no memory allocation. Each thread will own one (PR 4).
struct SeasonWork {
    std::vector<std::int32_t> wins, losses, conf_wins, conf_games;  // (n_teams)
    std::vector<std::int32_t> h2h;           // (League::h2h_size) conference-game wins by member pair
    std::vector<double> tiebreak;            // (n_teams)
    std::vector<std::int32_t> standings;     // (League::members) each conference's order, best first
    std::vector<std::int64_t> cp_num, cp_den, h2h_num, h2h_den, op_num, op_den;  // per member, scratch
    std::vector<std::int32_t> c_wins, c_losses;  // (n_teams) committee record: title game included
    std::vector<double> ccg_p, sor;              // (n_teams)
    std::vector<std::int32_t> ranking;           // (n_fbs) committee ranking, best first
    std::vector<std::uint8_t> is_champion, in_field;  // (n_teams)

    explicit SeasonWork(const League& lg);
};

template <class Draws>
void simulate_season(const League& lg, Draws& draws, Rule rule, SeasonWork& w, SeasonOutcome& out);

// Per-team tallies over many seasons (season_ref.Counts).
struct Counts {
    std::int64_t n_sims = 0;
    std::vector<std::int64_t> wins_sum, made_ccg, conf_champ, cfp, bye, title;  // (n_teams)
    std::vector<std::int64_t> wins_sq_sum;  // sum of squared wins, for the variance of mean wins

    explicit Counts(std::int32_t n_teams)
        : wins_sum(n_teams), made_ccg(n_teams), conf_champ(n_teams), cfp(n_teams), bye(n_teams), title(n_teams),
          wins_sq_sum(n_teams) {}
    void add(const SeasonOutcome& o);
    void merge(const Counts& other);  // integer sums: the result never depends on merge order
};

// ---- verification mode: draw lists exported by Python (season_ref.SeasonDraws)

struct ExactSeasonDraws {
    const double* games;     // (n_games x K)
    const double* ccg;       // (n_conf x K)
    const double* playoffs;  // (11 x K)
    const double* tiebreaks; // (n_teams)
    std::int32_t k;          // DrawLayout size (73)
    const League* lg;

    GameResult regular(std::int32_t g) const { return play_game(lg->game_matchup[g], games + g * k, lg->params); }
    GameResult title(std::int32_t c, const Matchup& m) const { return play_game(m, ccg + c * k, lg->params); }
    GameResult playoff(std::int32_t slot, const Matchup& m) const {
        return play_game(m, playoffs + slot * k, lg->params);
    }
    double tiebreak(std::int32_t t) const { return tiebreaks[t]; }
};

// ---- fast mode: one Philox stream per season, integer thresholds
//
// Season s reads stream (seed, s), numbered like SeasonDraws so the two modes
// are interchangeable: game slot j (regular games 0..G-1, then one per
// conference, then the 11 playoff games) owns numbers j*K .. j*K+K-1 (K = 73,
// DrawLayout positions), followed by one tiebreak number per team. A game only
// computes the numbers it uses (overtime numbers only if tied).
//
// Feeding u * 2^-32 for the same numbers to season_ref.simulate_season gives
// identical seasons (tests/test_cpp_fast.py), because integer thresholds make
// exactly the decisions the double comparisons would.
//
// CPU only: hidden from nvcc, which would otherwise instantiate the CFB_HD
// play_game_t with these host lambdas and warn. The GPU has its own twin,
// GpuDraws (cpp/cuda/season_gpu.cuh).
#if !defined(__CUDACC__)
class FastSeasonDraws {
public:
    FastSeasonDraws(const League& lg, std::uint64_t seed, std::uint64_t season)
        : lg_(lg), stream_(seed, season), k_(DrawLayout(lg.params).size()), n_reg_(DrawLayout(lg.params).ot()) {}

    GameResult regular(std::int32_t g) { return play(g, lg_.game_thresholds[g]); }
    GameResult title(std::int32_t c, const Matchup& m) { return play(lg_.n_games + c, to_thresholds(m)); }
    GameResult playoff(std::int32_t slot, const Matchup& m) {
        return play(lg_.n_games + lg_.n_conf + slot, to_thresholds(m));
    }
    double tiebreak(std::int32_t t) {
        const std::uint64_t base = static_cast<std::uint64_t>(lg_.n_games + lg_.n_conf + kPlayoffGames) * k_;
        return static_cast<double>(stream_(base + static_cast<std::uint64_t>(t)));  // exact: uint32 fits a double
    }

private:
    // Regulation numbers (DrawLayout positions before overtime: possession
    // count, possessions, who has the ball last; 32 with the defaults) are
    // generated together up front, in order. Overtime numbers, needed in about
    // 5% of games, come from the stream on demand.
    GameResult play(std::int32_t slot, const MatchupThresholds& m) {
        const std::uint64_t base = static_cast<std::uint64_t>(slot) * k_;
        if (n_reg_ > static_cast<std::int32_t>(reg_.size())) {  // unusual parameters: no buffer
            return play_game_t(m, [&](std::int32_t i) { return stream_(base + static_cast<std::uint64_t>(i)); },
                               lg_.params);
        }
        stream_.fill(base, reg_.data(), n_reg_);
        return play_game_t(
            m,
            [&](std::int32_t i) { return i < n_reg_ ? reg_[i] : stream_(base + static_cast<std::uint64_t>(i)); },
            lg_.params);
    }

    const League& lg_;
    PhiloxStream stream_;
    std::int64_t k_;
    std::int32_t n_reg_;
    std::array<std::uint32_t, 64> reg_{};
};
#endif  // !__CUDACC__

}  // namespace cfb
