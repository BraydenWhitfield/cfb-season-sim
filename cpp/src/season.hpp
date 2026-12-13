// One simulated season, start to finish: the C++ twin of season_ref.simulate_season.
//
//   regular season -> records -> conference standings -> title games
//   -> committee ranking -> CFP field and seeds -> playoff -> champion
//
// simulate_season is a template over where the random numbers come from
// (the "draw source"), so the same pipeline runs in verification mode (draw
// lists exported by Python, below) and, in PR 4, fast mode (Philox). A draw
// source provides:
//
//   GameResult regular(g, matchup)   regular-season game g (counted games only)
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
void simulate_season(const League& lg, const Draws& draws, Rule rule, SeasonWork& w, SeasonOutcome& out);

// Per-team tallies over many seasons (season_ref.Counts).
struct Counts {
    std::int64_t n_sims = 0;
    std::vector<std::int64_t> wins_sum, made_ccg, conf_champ, cfp, bye, title;  // (n_teams)

    explicit Counts(std::int32_t n_teams)
        : wins_sum(n_teams), made_ccg(n_teams), conf_champ(n_teams), cfp(n_teams), bye(n_teams), title(n_teams) {}
    void add(const SeasonOutcome& o);
};

// ---- verification mode: draw lists exported by Python (season_ref.SeasonDraws)

struct ExactSeasonDraws {
    const double* games;     // (n_games x K)
    const double* ccg;       // (n_conf x K)
    const double* playoffs;  // (11 x K)
    const double* tiebreaks; // (n_teams)
    std::int32_t k;          // DrawLayout size (73)
    const GameParams* params;

    GameResult regular(std::int32_t g, const Matchup& m) const { return play_game(m, games + g * k, *params); }
    GameResult title(std::int32_t c, const Matchup& m) const { return play_game(m, ccg + c * k, *params); }
    GameResult playoff(std::int32_t slot, const Matchup& m) const {
        return play_game(m, playoffs + slot * k, *params);
    }
    double tiebreak(std::int32_t t) const { return tiebreaks[t]; }
};

}  // namespace cfb
