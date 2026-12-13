// Everything about a season that is the same in every simulation: the C++
// twin of season_ref.League (rules: docs/season_rules.md). Built once from a
// snapshot, then shared read-only by every simulated season (and, in PR 4,
// by every thread).
#pragma once

#include <cstdint>
#include <vector>

#include "game.hpp"
#include "snapshot.hpp"

namespace cfb {

inline constexpr int kFieldSize = 12;
inline constexpr int kAutoBids = 5;
inline constexpr int kByes = 4;
inline constexpr int kMinChampionMembers = 4;  // smaller conferences crown no champion
inline constexpr int kBenchRank = 12;          // SOR benchmark: 12th-best FBS rating
inline constexpr double kSorSd = 15.0;         // margin noise SD for benchmark win probabilities
inline constexpr int kPlayoffGames = 11;

struct League {
    GameParams params;
    std::int32_t n_teams = 0, n_fbs = 0, n_conf = 0;
    std::int32_t selection_week = 0;

    // teams
    std::vector<Team> teams;
    std::vector<std::int32_t> team_conf;  // -1 for non-FBS
    std::vector<double> team_rating;

    // conferences
    std::vector<std::uint8_t> conf_crowns;  // crowns a champion
    std::vector<std::uint8_t> conf_has_ccg;
    std::vector<std::uint8_t> conf_ccg_neutral;
    // FBS members of conference c, ascending id: members[member_start[c] .. member_start[c+1])
    std::vector<std::int32_t> member_start;
    std::vector<std::int32_t> members;
    std::vector<std::int32_t> member_pos;  // team's index within its conference, -1 if none
    // Head-to-head counts live in one flat buffer: conference c owns an m x m
    // block starting at h2h_offset[c] (m = its member count).
    std::vector<std::int32_t> h2h_offset;
    std::int32_t h2h_size = 0;

    // counted games only (week <= selection week)
    std::int32_t n_games = 0;
    std::vector<std::int32_t> game_home, game_away;
    std::vector<std::uint8_t> game_neutral, game_conf, game_played;
    std::vector<std::int32_t> game_home_pts, game_away_pts;
    std::vector<Matchup> game_matchup;  // precomputed: the probabilities never change
    std::vector<MatchupThresholds> game_thresholds;  // the same, as integer thresholds (fast mode)

    // strength of record (committee rule "sor")
    double bench_rating = 0.0;
    std::vector<double> bench_p;        // (n_teams x 3): P(benchmark beats team), benchmark site -1/0/+1
    std::vector<double> bench_exp_reg;  // benchmark's expected wins vs each team's schedule

    std::int32_t conf_size(std::int32_t c) const { return member_start[c + 1] - member_start[c]; }
    const std::int32_t* conf_members(std::int32_t c) const { return members.data() + member_start[c]; }

    // Throws if the league has fewer than 12 FBS teams (the CFP field needs 12).
    // Game parameters come from the snapshot's meta (GameParams::from_meta)
    // unless given.
    static League from_snapshot(const Snapshot& snap);
    static League from_snapshot(const Snapshot& snap, const GameParams& params);
};

// Standard normal CDF, written exactly as season_ref.phi.
double phi(double x);

}  // namespace cfb
