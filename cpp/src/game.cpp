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

}  // namespace

Matchup prepare_matchup(const Team& home, const Team& away, bool neutral, const GameParams& p) {
    // Home field split evenly (game.matchup_expected_points).
    const double hf = neutral ? 0.0 : p.home_field / 2;
    const double exp_h = expected_points(home, away, p) + hf;
    const double exp_a = expected_points(away, home, p) - hf;
    return {side_probs(exp_h, p), side_probs(exp_a, p)};
}

MatchupThresholds to_thresholds(const Matchup& m) {
    auto side = [](const SideProbs& s) {
        return SideT<std::uint64_t>{threshold(s.td),     threshold(s.score),    threshold(s.late_score),
                                    threshold(s.ot_td), threshold(s.ot_score), threshold(s.two_pt)};
    };
    return {side(m.home), side(m.away)};
}

}  // namespace cfb
