// A season snapshot in memory: the C++ twin of cfbsim.data.load.Snapshot.
//
// Struct-of-arrays layout: one std::vector per column instead of one struct
// per team. Simulation loops read one column at a time (all offense ratings,
// all home-team ids, ...), so keeping each column contiguous is cache-friendly,
// and the same arrays can be copied straight to the GPU in Phase 3.
//
// Flags are std::uint8_t (0/1), not bool: std::vector<bool> packs bits, which
// has no plain data() pointer to hand to other code or to the GPU.
//
// See docs/snapshot_format.md for what each column means. actual.json is never
// read: it is validation data only.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cfb {

// The fields of meta.json that simulators use.
struct SnapshotMeta {
    std::int32_t year = 0;
    std::string ratings;  // "A" (preseason backtest) or "E" (hindsight)
    std::string label;    // must be shown on any output
    std::int32_t as_of_week = 0;
    double avg_off = 0.0;  // national_average.off
    double avg_def = 0.0;  // national_average.def
    double avg_st = 0.0;   // national_average.st
    double home_field_pts = 0.0;  // tuning.home_field_pts
    std::int32_t last_regular_week = 0;
};

struct Snapshot {
    SnapshotMeta meta;

    // teams (FBS teams are ids 0..n_fbs-1)
    std::vector<std::string> team_name;
    std::vector<std::int32_t> team_conf;     // -1 for non-FBS
    std::vector<std::uint8_t> team_is_fbs;
    std::vector<double> team_off;            // ~points scored per game
    std::vector<double> team_def;            // ~points allowed per game (lower is better)
    std::vector<double> team_st;             // special teams points
    std::vector<double> team_rating;         // off - def + st

    // conferences
    std::vector<std::string> conf_name;
    std::vector<std::uint8_t> conf_is_conference;  // 0 for FBS Independents
    std::vector<std::uint8_t> conf_has_ccg;
    std::vector<std::uint8_t> conf_ccg_neutral;    // 0: higher seed hosts (or no title game)
    std::vector<std::int32_t> conf_ccg_week;       // -1 if no title game
    std::vector<std::int32_t> conf_n_teams;        // FBS members

    // games
    std::vector<std::int32_t> game_week;
    std::vector<std::int32_t> game_home;
    std::vector<std::int32_t> game_away;
    std::vector<std::uint8_t> game_neutral;
    std::vector<std::uint8_t> game_conf;      // counts in conference standings
    std::vector<std::uint8_t> game_played;    // result fixed to the real score
    std::vector<std::int32_t> game_home_pts;  // -1 if unplayed
    std::vector<std::int32_t> game_away_pts;

    std::size_t n_teams() const { return team_name.size(); }
    std::size_t n_conf() const { return conf_name.size(); }
    std::size_t n_games() const { return game_home.size(); }
    std::size_t n_fbs() const;
};

// Reads teams.csv, conferences.csv, games.csv and meta.json from a snapshot
// folder. Throws std::runtime_error naming the file and line if anything is
// missing or inconsistent (ids out of order, a game naming an unknown team, ...).
Snapshot load_snapshot(const std::filesystem::path& dir);

}  // namespace cfb
