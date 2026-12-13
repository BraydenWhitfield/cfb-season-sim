#include "game.hpp"

#include <algorithm>

namespace cfb {

GameParams GameParams::from_meta(const SnapshotMeta& meta) {
    GameParams p;
    p.avg_off = meta.avg_off;
    p.avg_def = meta.avg_def;
    p.home_field = meta.home_field_pts;
    return p;
}

namespace {

// clip(x, lo, hi), written as Python's min(max(x, lo), hi).
double clip(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

// ---- step 1: expected points (game.expected_points)
double expected_points(const Team& team, const Team& opp, const GameParams& p) {
    return team.off + (opp.def - p.avg_def) + team.st;
}

// ---- step 2: per-possession odds (game.possession_probs)
// e = expected points per possession = 7 P(TD) + 3 P(FG), with P(FG) = r P(TD).
void possession_probs(double exp_pts, const GameParams& p, double& p_td, double& p_fg) {
    const double r = p.fg_per_td;
    const double max_pts = p.max_score_prob / (1.0 + r) * (7.0 + 3.0 * r) * p.mean_poss();
    const double e = std::min(std::max(exp_pts, p.min_expected), max_pts) / p.mean_poss();
    p_td = e / (7.0 + 3.0 * r);
    p_fg = r * p_td;
}

// ---- step 4 inputs: overtime strength (game._ot_strength), 1.0 = average matchup
double ot_strength(double exp_pts, const GameParams& p) { return std::max(exp_pts, p.min_expected) / p.avg_off; }

SideProbs side_probs(double exp_pts, const GameParams& p) {
    SideProbs s{};
    double p_td = 0.0, p_fg = 0.0;
    possession_probs(exp_pts, p, p_td, p_fg);
    s.td = p_td;
    s.score = p_td + p_fg;
    // End of game (game.final_possession): trailing by 3, play for the tying FG.
    s.late_score = p_td + std::max(p_fg, std::min(p.late_fg_prob, 1.0 - p_td));

    const double strength = ot_strength(exp_pts, p);
    const double ot_td = clip(p.ot_td_avg * strength, 0.10, 0.85);  // game._ot_possession
    s.ot_td = ot_td;
    s.ot_score = ot_td + (1 - ot_td) * p.ot_fg_share;
    s.two_pt = clip(p.two_pt_avg * strength, 0.10, 0.85);           // game._two_point_try
    return s;
}

// ---- step 3: regulation
// Points from `n` possessions (game.score_possessions).
std::int32_t score_possessions(const double* u, std::int32_t n, double td, double score) {
    std::int32_t pts = 0;
    for (std::int32_t i = 0; i < n; ++i) {
        if (u[i] < td) pts += 7;
        else if (u[i] < score) pts += 3;
    }
    return pts;
}

// Last possession of regulation; `deficit` = how far the team with the ball trails.
std::int32_t final_possession(double u, const SideProbs& s, std::int32_t deficit) {
    const double score = deficit == 3 ? s.late_score : s.score;
    return u < s.td ? 7 : (u < score ? 3 : 0);
}

std::int32_t ot_possession(double u, const SideProbs& s) { return u < s.ot_td ? 7 : (u < s.ot_score ? 3 : 0); }
std::int32_t two_point_try(double u, const SideProbs& s) { return u < s.two_pt ? 2 : 0; }

}  // namespace

Matchup prepare_matchup(const Team& home, const Team& away, bool neutral, const GameParams& p) {
    // Home field split evenly (game.matchup_expected_points).
    const double hf = neutral ? 0.0 : p.home_field / 2;
    const double exp_h = expected_points(home, away, p) + hf;
    const double exp_a = expected_points(away, home, p) - hf;
    return {side_probs(exp_h, p), side_probs(exp_a, p)};
}

GameResult play_game(const Matchup& m, const double* d, const GameParams& p) {
    const DrawLayout L(p);

    // Regulation: the same number of possessions for both teams
    // (game.possession_count: poss_min + floor(u * 5) with the defaults).
    const std::int32_t n = p.poss_min + static_cast<std::int32_t>(d[L.n()] * (p.poss_max - p.poss_min + 1));
    const double* u_home = d + L.home();
    const double* u_away = d + L.away();
    const bool home_last = d[L.last()] < 0.5;

    // Every possession except the final one, then the final one, which can
    // depend on the score.
    std::int32_t home_pts, away_pts;
    if (home_last) {
        away_pts = score_possessions(u_away, n, m.away.td, m.away.score);
        home_pts = score_possessions(u_home, n - 1, m.home.td, m.home.score);
        home_pts += final_possession(u_home[n - 1], m.home, away_pts - home_pts);
    } else {
        home_pts = score_possessions(u_home, n, m.home.td, m.home.score);
        away_pts = score_possessions(u_away, n - 1, m.away.td, m.away.score);
        away_pts += final_possession(u_away[n - 1], m.away, home_pts - away_pts);
    }

    // Overtime: rounds 1-2 are possessions, then two-point tries.
    std::int32_t rounds = 0;
    while (home_pts == away_pts && rounds < p.max_ot_rounds) {
        const double u_h = d[L.ot() + 2 * rounds];
        const double u_a = d[L.ot() + 2 * rounds + 1];
        ++rounds;
        if (rounds <= 2) {
            home_pts += ot_possession(u_h, m.home);
            away_pts += ot_possession(u_a, m.away);
        } else {
            home_pts += two_point_try(u_h, m.home);
            away_pts += two_point_try(u_a, m.away);
        }
    }
    if (home_pts == away_pts) {  // still tied after max_ot_rounds: coin flip
        if (d[L.coin()] < 0.5) home_pts += 2;
        else away_pts += 2;
    }
    return {home_pts, away_pts, rounds};
}

}  // namespace cfb
