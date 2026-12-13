// The League in GPU memory: every table a season reads, copied once.
//
// DeviceLeague is a plain struct of device pointers and sizes, passed to the
// kernel by value (kernel arguments sit in constant memory, read by every
// thread). DeviceLeagueStorage owns the GPU buffers behind it.
//
// All tables are read-only during the run and shared by every thread, like the
// League shared by all OpenMP threads in the C++ version.
#pragma once

#include <cstdint>

#include "device_buffer.cuh"
#include "game.hpp"
#include "league.hpp"

namespace cfb::cuda {

// Fixed sizes of each thread's scratch arrays (season_gpu.cuh). GPU threads
// can't allocate memory, so scratch is sized at compile time; snapshots that
// exceed these are rejected with a clear error. 2024/2025: 230 teams, 136 FBS,
// 11 conferences, at most 18 members, 1,982 head-to-head cells.
inline constexpr int kMaxTeams = 256;
inline constexpr int kMaxFbs = 192;
inline constexpr int kMaxConf = 16;
inline constexpr int kMaxConfSize = 32;
inline constexpr int kMaxH2H = 4096;

struct DeviceLeague {
    GameParams params;
    std::int32_t n_teams, n_fbs, n_conf, n_games;
    std::int32_t draws_per_game;  // DrawLayout size (73)
    std::int32_t reg_draws;       // regulation draws generated up front (DrawLayout::ot(), 32)

    // teams (n_teams)
    const Team* teams;
    const std::int32_t* team_conf;
    const double* team_rating;
    // conferences (n_conf; member_start n_conf + 1)
    const std::uint8_t* conf_crowns;
    const std::uint8_t* conf_has_ccg;
    const std::uint8_t* conf_ccg_neutral;
    const std::int32_t* member_start;
    const std::int32_t* members;
    const std::int32_t* member_pos;  // (n_teams)
    const std::int32_t* h2h_offset;
    std::int32_t h2h_size;
    // counted games (n_games)
    const std::int32_t* game_home;
    const std::int32_t* game_away;
    const std::uint8_t* game_conf;
    const std::uint8_t* game_played;
    const std::int32_t* game_home_pts;
    const std::int32_t* game_away_pts;
    const MatchupThresholds* game_thresholds;
    // strength of record
    const double* bench_p;        // (n_teams x 3)
    const double* bench_exp_reg;  // (n_teams)
};

class DeviceLeagueStorage {
public:
    // Checks the league against the limits above (throws std::runtime_error)
    // and copies its tables to the GPU.
    explicit DeviceLeagueStorage(const League& lg);
    const DeviceLeague& view() const { return view_; }

private:
    DeviceBuffer<Team> teams_;
    DeviceBuffer<std::int32_t> team_conf_, member_start_, members_, member_pos_, h2h_offset_;
    DeviceBuffer<std::int32_t> game_home_, game_away_, game_home_pts_, game_away_pts_;
    DeviceBuffer<double> team_rating_, bench_p_, bench_exp_reg_;
    DeviceBuffer<std::uint8_t> conf_crowns_, conf_has_ccg_, conf_ccg_neutral_, game_conf_, game_played_;
    DeviceBuffer<MatchupThresholds> game_thresholds_;
    DeviceLeague view_{};
};

}  // namespace cfb::cuda
