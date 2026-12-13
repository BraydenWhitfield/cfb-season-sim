// Output files for fast-mode runs.
#pragma once

#include <filesystem>
#include <string>

#include "league.hpp"
#include "run.hpp"
#include "snapshot.hpp"

namespace cfb {

// Odds table in exactly the format of Python's season.write_csv (one row per
// FBS team, sorted by CFP odds): team, conference, rating, mean_wins, then
// p_ccg, p_conf, p_cfp, p_bye, p_title, each with its standard error.
void write_odds_csv(const std::filesystem::path& path, const Snapshot& snap, const League& lg, const Counts& c);

// Raw tallies, one row per team (all teams, by id), for exact statistics:
// team_id, team, n_sims, wins_sum, wins_sq_sum, made_ccg, conf_champ, cfp, bye, title.
void write_counts_csv(const std::filesystem::path& path, const Snapshot& snap, const Counts& c);

// Every season's outcome plus the tallies, in the verify_seasons format
// ("CFBSRES1", verify.hpp). Needs RunOptions::keep_outcomes.
void write_season_results(const std::filesystem::path& path, const League& lg, const RunResult& r);

}  // namespace cfb
