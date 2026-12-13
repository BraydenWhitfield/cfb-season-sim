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
#pragma once

#include <filesystem>

namespace cfb {

// Reads game cases from `in`, simulates each game, writes results to `out`.
// Throws std::runtime_error on a malformed file or a draw outside [0, 1).
void verify_games(const std::filesystem::path& in, const std::filesystem::path& out);

}  // namespace cfb
