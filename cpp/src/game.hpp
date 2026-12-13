// Possession-level simulation of one game: the C++ twin of src/cfbsim/game.py.
// Model and calibration: docs/game_model.md.
//
// Split into two steps, so the floating-point math happens once per matchup
// and the per-game work is only comparisons against random draws:
//
//   prepare_matchup()  expected points -> per-possession probabilities
//   play_game()        draws -> score
//
// Verification mode feeds play_game the exact draw lists Python used, so every
// expression here follows game.py's order of operations: with /fp:precise the
// doubles, and therefore the scores, are bit-identical.
//
// The model is CFB_HD (hd.hpp): the CUDA program compiles these same functions
// for the GPU (with --fmad=false, the GPU twin of /fp:precise), so a GPU game
// is the CPU game, not a port of it.
#pragma once

#include <math.h>  // ::ceil, which nvcc also provides in GPU code

#include <cmath>
#include <cstdint>

#include "hd.hpp"
#include "snapshot.hpp"

namespace cfb {

struct Team {
    double off;  // points scored vs an average defense
    double def;  // points allowed vs an average offense (lower is better)
    double st;   // special-teams points
};

// Same fields and defaults as game.GameParams (a test checks they match).
struct GameParams {
    // rating scale (from the snapshot's meta.json)
    double avg_off = 27.16;
    double avg_def = 26.46;
    double home_field = 4.0;
    // regulation
    std::int32_t poss_min = 11;
    std::int32_t poss_max = 15;
    double fg_per_td = 0.37;
    double min_expected = 3.0;
    double max_score_prob = 0.90;
    double late_fg_prob = 0.60;
    // overtime
    double ot_td_avg = 0.45;
    double ot_fg_share = 0.60;
    double two_pt_avg = 0.45;
    std::int32_t max_ot_rounds = 20;

    CFB_HD double mean_poss() const { return (poss_min + poss_max) / 2.0; }

    // Rating-scale values from a snapshot; everything else keeps its default.
    static GameParams from_meta(const SnapshotMeta& meta);
};

// Position of each random number in a game's draw list (game.DrawLayout):
//   [n]        possession count
//   [home..]   home possessions (poss_max slots, the first N used)
//   [away..]   away possessions
//   [last]     who has the final possession (< 0.5: home)
//   [ot..]     overtime: round r uses ot+2(r-1) (home) and ot+2(r-1)+1 (away)
//   [coin]     coin flip if still tied after max_ot_rounds
struct DrawLayout {
    std::int32_t poss_max;
    std::int32_t max_ot_rounds;

    CFB_HD explicit DrawLayout(const GameParams& p) : poss_max(p.poss_max), max_ot_rounds(p.max_ot_rounds) {}
    CFB_HD std::int32_t n() const { return 0; }
    CFB_HD std::int32_t home() const { return 1; }
    CFB_HD std::int32_t away() const { return 1 + poss_max; }
    CFB_HD std::int32_t last() const { return 1 + 2 * poss_max; }
    CFB_HD std::int32_t ot() const { return 2 + 2 * poss_max; }
    CFB_HD std::int32_t coin() const { return ot() + 2 * max_ot_rounds; }
    CFB_HD std::int32_t size() const { return coin() + 1; }  // 73 with the defaults
};

// One team's chances in one matchup, stored as cumulative thresholds for a
// draw u:  u < td -> touchdown;  td <= u < score -> field goal.
//
// Two forms of the same numbers (template parameter T):
//   double         probabilities, compared with uniform draws in [0, 1)
//                  (verification mode, Python's exact draws)
//   std::uint64_t  integer thresholds T = ceil(p * 2^32), compared with
//                  32-bit random integers (fast mode, Philox). For a 32-bit u,
//                  u < ceil(p * 2^32)  <=>  u * 2^-32 < p  exactly, so both
//                  forms make the same decisions for the same random bits.
//                  64-bit because p = 1 gives 2^32.
template <class T>
struct SideT {
    T td;          // regulation possession: P(TD)
    T score;       //   P(TD) + P(FG)
    T late_score;  // final possession when trailing by exactly 3: P(TD) + raised P(FG)
    T ot_td;       // overtime possession (rounds 1-2)
    T ot_score;
    T two_pt;      // two-point try (round 3 on)
};

template <class T>
struct MatchupT {
    SideT<T> home;
    SideT<T> away;
};

using SideProbs = SideT<double>;
using Matchup = MatchupT<double>;
using MatchupThresholds = MatchupT<std::uint64_t>;

struct GameResult {
    std::int32_t home_pts;
    std::int32_t away_pts;
    std::int32_t ot_rounds;  // 0 = decided in regulation
};

namespace detail {
// std::min / std::max are not available in GPU code. These return exactly
// what they return: min(a, b) = b < a ? b : a, max(a, b) = a < b ? b : a.
CFB_HD inline double dmin(double a, double b) { return b < a ? b : a; }
CFB_HD inline double dmax(double a, double b) { return a < b ? b : a; }

// clip(x, lo, hi), written as Python's min(max(x, lo), hi).
CFB_HD inline double clip(double x, double lo, double hi) { return dmin(dmax(x, lo), hi); }

// ---- step 1: expected points (game.expected_points)
CFB_HD inline double expected_points(const Team& team, const Team& opp, const GameParams& p) {
    return team.off + (opp.def - p.avg_def) + team.st;
}

// ---- step 2: per-possession odds (game.possession_probs)
// e = expected points per possession = 7 P(TD) + 3 P(FG), with P(FG) = r P(TD).
CFB_HD inline void possession_probs(double exp_pts, const GameParams& p, double& p_td, double& p_fg) {
    const double r = p.fg_per_td;
    const double max_pts = p.max_score_prob / (1.0 + r) * (7.0 + 3.0 * r) * p.mean_poss();
    const double e = dmin(dmax(exp_pts, p.min_expected), max_pts) / p.mean_poss();
    p_td = e / (7.0 + 3.0 * r);
    p_fg = r * p_td;
}

// ---- step 4 inputs: overtime strength (game._ot_strength), 1.0 = average matchup
CFB_HD inline double ot_strength(double exp_pts, const GameParams& p) {
    return dmax(exp_pts, p.min_expected) / p.avg_off;
}

CFB_HD inline SideProbs side_probs(double exp_pts, const GameParams& p) {
    SideProbs s{};
    double p_td = 0.0, p_fg = 0.0;
    possession_probs(exp_pts, p, p_td, p_fg);
    s.td = p_td;
    s.score = p_td + p_fg;
    // End of game (game.final_possession): trailing by 3, play for the tying FG.
    s.late_score = p_td + dmax(p_fg, dmin(p.late_fg_prob, 1.0 - p_td));

    const double strength = ot_strength(exp_pts, p);
    const double ot_td = clip(p.ot_td_avg * strength, 0.10, 0.85);  // game._ot_possession
    s.ot_td = ot_td;
    s.ot_score = ot_td + (1 - ot_td) * p.ot_fg_share;
    s.two_pt = clip(p.two_pt_avg * strength, 0.10, 0.85);           // game._two_point_try
    return s;
}
}  // namespace detail

CFB_HD inline Matchup prepare_matchup(const Team& home, const Team& away, bool neutral, const GameParams& p) {
    // Home field split evenly (game.matchup_expected_points).
    const double hf = neutral ? 0.0 : p.home_field / 2;
    const double exp_h = detail::expected_points(home, away, p) + hf;
    const double exp_a = detail::expected_points(away, home, p) - hf;
    return {detail::side_probs(exp_h, p), detail::side_probs(exp_a, p)};
}

// Integer threshold for a 32-bit draw (exact: multiplying by 2^32 is exact in
// floating point, and p is in [0, 1]).
CFB_HD inline std::uint64_t threshold(double p) { return static_cast<std::uint64_t>(::ceil(p * 4294967296.0)); }

CFB_HD inline MatchupThresholds to_thresholds(const Matchup& m) {
    auto side = [](const SideProbs& s) {
        return SideT<std::uint64_t>{threshold(s.td),     threshold(s.score),    threshold(s.late_score),
                                    threshold(s.ot_td), threshold(s.ot_score), threshold(s.two_pt)};
    };
    return {side(m.home), side(m.away)};
}

namespace detail {
// Possession count index floor(u * span), and "u < 0.5", for both draw forms.
// For a 32-bit u these equal the double versions applied to u * 2^-32.
CFB_HD inline std::int32_t span_index(double u, std::int32_t span) { return static_cast<std::int32_t>(u * span); }
CFB_HD inline std::int32_t span_index(std::uint32_t u, std::int32_t span) {
    return static_cast<std::int32_t>((std::uint64_t{u} * static_cast<std::uint64_t>(span)) >> 32);
}
CFB_HD inline bool low_half(double u) { return u < 0.5; }
CFB_HD inline bool low_half(std::uint32_t u) { return u < 0x80000000u; }

template <class T, class U>
CFB_HD std::int32_t score_possessions(const SideT<T>& s, std::int32_t first, std::int32_t n, U&& draw) {
    std::int32_t pts = 0;
    for (std::int32_t i = 0; i < n; ++i) {
        const auto u = draw(first + i);
        if (u < s.td) pts += 7;
        else if (u < s.score) pts += 3;
    }
    return pts;
}
}  // namespace detail

// Plays one game (game.simulate_game). draw(k) returns draw number k of this
// game's list (DrawLayout positions): a double in [0, 1) or a uint32,
// matching T. Only the numbers the game needs are requested.
template <class T, class DrawFn>
CFB_HD GameResult play_game_t(const MatchupT<T>& m, DrawFn&& draw, const GameParams& p) {
    const DrawLayout L(p);

    // Regulation: the same number of possessions for both teams
    // (game.possession_count: poss_min + floor(u * 5) with the defaults).
    const std::int32_t n = p.poss_min + detail::span_index(draw(L.n()), p.poss_max - p.poss_min + 1);
    const bool home_last = detail::low_half(draw(L.last()));

    // Every possession except the final one, then the final one, which can
    // depend on the score. Trailing by exactly 3, the team plays for the tying
    // field goal (game.final_possession).
    auto final_possession = [&](const SideT<T>& s, std::int32_t pos, std::int32_t deficit) -> std::int32_t {
        const auto u = draw(pos);
        const T score = deficit == 3 ? s.late_score : s.score;
        return u < s.td ? 7 : (u < score ? 3 : 0);
    };
    std::int32_t home_pts, away_pts;
    if (home_last) {
        away_pts = detail::score_possessions(m.away, L.away(), n, draw);
        home_pts = detail::score_possessions(m.home, L.home(), n - 1, draw);
        home_pts += final_possession(m.home, L.home() + n - 1, away_pts - home_pts);
    } else {
        home_pts = detail::score_possessions(m.home, L.home(), n, draw);
        away_pts = detail::score_possessions(m.away, L.away(), n - 1, draw);
        away_pts += final_possession(m.away, L.away() + n - 1, home_pts - away_pts);
    }

    // Overtime: rounds 1-2 are possessions, then two-point tries.
    std::int32_t rounds = 0;
    while (home_pts == away_pts && rounds < p.max_ot_rounds) {
        const auto u_h = draw(L.ot() + 2 * rounds);
        const auto u_a = draw(L.ot() + 2 * rounds + 1);
        ++rounds;
        if (rounds <= 2) {
            home_pts += u_h < m.home.ot_td ? 7 : (u_h < m.home.ot_score ? 3 : 0);
            away_pts += u_a < m.away.ot_td ? 7 : (u_a < m.away.ot_score ? 3 : 0);
        } else {
            home_pts += u_h < m.home.two_pt ? 2 : 0;
            away_pts += u_a < m.away.two_pt ? 2 : 0;
        }
    }
    if (home_pts == away_pts) {  // still tied after max_ot_rounds: coin flip
        if (detail::low_half(draw(L.coin()))) home_pts += 2;
        else away_pts += 2;
    }
    return {home_pts, away_pts, rounds};
}

// Verification mode: `draws` points at DrawLayout(p).size() uniforms in [0, 1).
CFB_HD inline GameResult play_game(const Matchup& m, const double* draws, const GameParams& p) {
    return play_game_t(m, [draws](std::int32_t k) { return draws[k]; }, p);
}

CFB_HD inline GameResult simulate_game(const Team& home, const Team& away, bool neutral, const GameParams& p,
                                const double* draws) {
    return play_game(prepare_matchup(home, away, neutral, p), draws, p);
}

}  // namespace cfb
