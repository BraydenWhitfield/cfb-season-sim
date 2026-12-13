#include "league_gpu.cuh"

#include <stdexcept>
#include <string>

namespace cfb::cuda {

namespace {

void check_limit(long long value, long long limit, const char* what) {
    if (value > limit) {
        throw std::runtime_error(std::string("league too large for the GPU build: ") + what + " = " +
                                 std::to_string(value) + " > " + std::to_string(limit) +
                                 " (raise the limit in cpp/cuda/league_gpu.cuh)");
    }
}

}  // namespace

DeviceLeagueStorage::DeviceLeagueStorage(const League& lg)
    : teams_(lg.teams), team_conf_(lg.team_conf), member_start_(lg.member_start), members_(lg.members),
      member_pos_(lg.member_pos), h2h_offset_(lg.h2h_offset), game_home_(lg.game_home), game_away_(lg.game_away),
      game_home_pts_(lg.game_home_pts), game_away_pts_(lg.game_away_pts), team_rating_(lg.team_rating),
      bench_p_(lg.bench_p), bench_exp_reg_(lg.bench_exp_reg), conf_crowns_(lg.conf_crowns),
      conf_has_ccg_(lg.conf_has_ccg), conf_ccg_neutral_(lg.conf_ccg_neutral), game_conf_(lg.game_conf),
      game_played_(lg.game_played), game_thresholds_(lg.game_thresholds) {
    check_limit(lg.n_teams, kMaxTeams, "teams");
    check_limit(lg.n_fbs, kMaxFbs, "FBS teams");
    check_limit(lg.n_conf, kMaxConf, "conferences");
    check_limit(lg.h2h_size, kMaxH2H, "head-to-head cells");
    for (std::int32_t c = 0; c < lg.n_conf; ++c) check_limit(lg.conf_size(c), kMaxConfSize, "conference members");
    const DrawLayout layout(lg.params);
    check_limit(layout.ot(), 64, "regulation draws per game");  // GpuDraws' buffer

    DeviceLeague& v = view_;
    v.params = lg.params;
    v.n_teams = lg.n_teams;
    v.n_fbs = lg.n_fbs;
    v.n_conf = lg.n_conf;
    v.n_games = lg.n_games;
    v.draws_per_game = layout.size();
    v.reg_draws = layout.ot();
    v.teams = teams_.get();
    v.team_conf = team_conf_.get();
    v.team_rating = team_rating_.get();
    v.conf_crowns = conf_crowns_.get();
    v.conf_has_ccg = conf_has_ccg_.get();
    v.conf_ccg_neutral = conf_ccg_neutral_.get();
    v.member_start = member_start_.get();
    v.members = members_.get();
    v.member_pos = member_pos_.get();
    v.h2h_offset = h2h_offset_.get();
    v.h2h_size = lg.h2h_size;
    v.game_home = game_home_.get();
    v.game_away = game_away_.get();
    v.game_conf = game_conf_.get();
    v.game_played = game_played_.get();
    v.game_home_pts = game_home_pts_.get();
    v.game_away_pts = game_away_pts_.get();
    v.game_thresholds = game_thresholds_.get();
    v.bench_p = bench_p_.get();
    v.bench_exp_reg = bench_exp_reg_.get();
}

}  // namespace cfb::cuda
