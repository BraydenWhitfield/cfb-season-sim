// Verification mode: simulate games from draw lists exported by Python, so the
// results can be compared with game.simulate_game number for number.
//
// Files are little-endian binary, written and read by src/cfbsim/cpp.py:
//
// game cases ("CFBGAME1"):
//   char[8]  magic
//   int32    n_games, poss_min, poss_max, max_ot_rounds
//   float64  avg_off, avg_def, home_field, fg_per_td, min_expected,
//            max_score_prob, late_fg_prob, ot_td_avg, ot_fg_share, two_pt_avg
//   float64  home_off[n], home_def[n], home_st[n], away_off[n], away_def[n], away_st[n]
//   float64  draws[n][DrawLayout.size]
//   uint8    neutral[n]
//
// game results ("CFBGRES1"):
//   char[8]  magic
//   int32    n_games
//   int32    home_pts[n], away_pts[n], ot_rounds[n]
//
// season draws ("CFBSDRW1"), season_ref.SeasonDraws for each season:
//   char[8]  magic
//   int32    n_seasons, n_games (counted), n_conf, n_playoff (11), n_teams, K (DrawLayout size)
//   then per season, float64:
//            games[n_games][K], ccg[n_conf][K], playoff[11][K], tiebreak[n_teams]
//
// season results ("CFBSRES1"):
//   char[8]  magic
//   int32    n_seasons, n_teams, n_conf, field size (12)
//   then per season, int32:
//            reg_wins[n_teams], finalists[n_conf][2], champions[n_conf], seeds[12], champion
//   then the tallies over all seasons (Counts), int64:
//            n_sims, wins_sum[n_teams], made_ccg[], conf_champ[], cfp[], bye[], title[]
#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

#include "game.hpp"

namespace cfb {

// A game cases file, read and checked (also used by the CUDA program).
struct GameCases {
    GameParams params;
    std::vector<Team> home, away;       // (n)
    std::vector<std::uint8_t> neutral;  // (n)
    std::vector<double> draws;          // (n x DrawLayout(params).size()), game by game
    std::int32_t size = 0;              // DrawLayout(params).size()

    std::int32_t n() const { return static_cast<std::int32_t>(home.size()); }
};

// Throws std::runtime_error on a malformed file, invalid parameters or a draw
// outside [0, 1).
GameCases read_game_cases(const std::filesystem::path& in);
void write_game_results(const std::filesystem::path& out, const std::vector<GameResult>& results);

// Reads game cases from `in`, simulates each game, writes results to `out`.
void verify_games(const std::filesystem::path& in, const std::filesystem::path& out);

// Reads season draws, simulates each season of the snapshot's league with the
// given committee rule, writes per-season outcomes and tallies to `out`.
void verify_seasons(const std::filesystem::path& snapshot_dir, const std::filesystem::path& draws,
                    std::string_view rule, const std::filesystem::path& out);

}  // namespace cfb
