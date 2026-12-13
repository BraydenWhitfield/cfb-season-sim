#include "league.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

namespace cfb {

double phi(double x) { return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0))); }

League League::from_snapshot(const Snapshot& snap) { return from_snapshot(snap, GameParams::from_meta(snap.meta)); }

League League::from_snapshot(const Snapshot& snap, const GameParams& params) {
    League lg;
    lg.params = params;
    lg.n_teams = static_cast<std::int32_t>(snap.n_teams());
    lg.n_fbs = static_cast<std::int32_t>(snap.n_fbs());
    lg.n_conf = static_cast<std::int32_t>(snap.n_conf());
    if (lg.n_fbs < kFieldSize) {
        throw std::runtime_error("league has " + std::to_string(lg.n_fbs) + " FBS teams; the CFP field needs " +
                                 std::to_string(kFieldSize));
    }
    for (std::int32_t t = 0; t < lg.n_fbs; ++t) {
        if (!snap.team_is_fbs[t]) throw std::runtime_error("teams.csv must list FBS teams first");
    }

    // Selection week: the latest title game, else the last regular week.
    bool any_ccg = false;
    lg.selection_week = snap.meta.last_regular_week;
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        if (!snap.conf_has_ccg[c]) continue;
        lg.selection_week = any_ccg ? std::max(lg.selection_week, snap.conf_ccg_week[c]) : snap.conf_ccg_week[c];
        any_ccg = true;
    }

    // Teams.
    lg.team_conf = snap.team_conf;
    lg.team_rating = snap.team_rating;
    lg.teams.resize(lg.n_teams);
    for (std::int32_t t = 0; t < lg.n_teams; ++t) lg.teams[t] = {snap.team_off[t], snap.team_def[t], snap.team_st[t]};

    // Conferences and their members.
    lg.conf_has_ccg = snap.conf_has_ccg;
    lg.conf_ccg_neutral = snap.conf_ccg_neutral;
    lg.conf_crowns.resize(lg.n_conf);
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        lg.conf_crowns[c] = snap.conf_is_conference[c] && snap.conf_n_teams[c] >= kMinChampionMembers;
    }
    lg.member_start.assign(lg.n_conf + 1, 0);
    lg.member_pos.assign(lg.n_teams, -1);
    lg.h2h_offset.assign(lg.n_conf, 0);
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        lg.member_start[c] = static_cast<std::int32_t>(lg.members.size());
        for (std::int32_t t = 0; t < lg.n_fbs; ++t) {
            if (lg.team_conf[t] == c) {
                lg.member_pos[t] = static_cast<std::int32_t>(lg.members.size()) - lg.member_start[c];
                lg.members.push_back(t);
            }
        }
        const std::int32_t m = static_cast<std::int32_t>(lg.members.size()) - lg.member_start[c];
        lg.h2h_offset[c] = lg.h2h_size;
        lg.h2h_size += m * m;
    }
    lg.member_start[lg.n_conf] = static_cast<std::int32_t>(lg.members.size());

    // Counted games, with their matchup probabilities computed once.
    for (std::size_t g = 0; g < snap.n_games(); ++g) {
        if (snap.game_week[g] > lg.selection_week) continue;
        lg.game_home.push_back(snap.game_home[g]);
        lg.game_away.push_back(snap.game_away[g]);
        lg.game_neutral.push_back(snap.game_neutral[g]);
        lg.game_conf.push_back(snap.game_conf[g]);
        lg.game_played.push_back(snap.game_played[g]);
        lg.game_home_pts.push_back(snap.game_home_pts[g]);
        lg.game_away_pts.push_back(snap.game_away_pts[g]);
        lg.game_matchup.push_back(prepare_matchup(lg.teams[snap.game_home[g]], lg.teams[snap.game_away[g]],
                                                  snap.game_neutral[g] != 0, lg.params));
    }
    lg.n_games = static_cast<std::int32_t>(lg.game_home.size());
    for (const Matchup& m : lg.game_matchup) lg.game_thresholds.push_back(to_thresholds(m));

    // SOR benchmark: the 12th-best FBS rating (season_ref.League.from_snapshot).
    std::vector<double> ranked(lg.team_rating.begin(), lg.team_rating.begin() + lg.n_fbs);
    std::sort(ranked.begin(), ranked.end(), std::greater<>());
    lg.bench_rating = ranked[std::min(kBenchRank, lg.n_fbs) - 1];
    const double hfa = lg.params.home_field;
    lg.bench_p.resize(static_cast<std::size_t>(lg.n_teams) * 3);
    for (std::int32_t t = 0; t < lg.n_teams; ++t) {
        for (int s = -1; s <= 1; ++s) {
            lg.bench_p[t * 3 + (s + 1)] = phi((lg.bench_rating - lg.team_rating[t] + s * hfa) / kSorSd);
        }
    }
    // Benchmark's expected wins against each team's schedule, summed in game order.
    lg.bench_exp_reg.assign(lg.n_teams, 0.0);
    for (std::int32_t g = 0; g < lg.n_games; ++g) {
        const std::int32_t h = lg.game_home[g], a = lg.game_away[g];
        const int site = lg.game_neutral[g] ? 0 : 1;
        lg.bench_exp_reg[h] += lg.bench_p[a * 3 + (site + 1)];  // benchmark in h's place, at h's site
        lg.bench_exp_reg[a] += lg.bench_p[h * 3 + (1 - site)];  // benchmark in a's place
    }
    return lg;
}

}  // namespace cfb
