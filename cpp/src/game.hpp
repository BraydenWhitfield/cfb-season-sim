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
#pragma once

#include <cstdint>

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

    double mean_poss() const { return (poss_min + poss_max) / 2.0; }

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

    explicit DrawLayout(const GameParams& p) : poss_max(p.poss_max), max_ot_rounds(p.max_ot_rounds) {}
    std::int32_t n() const { return 0; }
    std::int32_t home() const { return 1; }
    std::int32_t away() const { return 1 + poss_max; }
    std::int32_t last() const { return 1 + 2 * poss_max; }
    std::int32_t ot() const { return 2 + 2 * poss_max; }
    std::int32_t coin() const { return ot() + 2 * max_ot_rounds; }
    std::int32_t size() const { return coin() + 1; }  // 73 with the defaults
};

// One team's chances in one matchup, stored as cumulative thresholds for a
// uniform draw u in [0, 1):  u < td -> touchdown;  td <= u < score -> field goal.
struct SideProbs {
    double td;          // regulation possession: P(TD)
    double score;       //   P(TD) + P(FG)
    double late_score;  // final possession when trailing by exactly 3: P(TD) + raised P(FG)
    double ot_td;       // overtime possession (rounds 1-2)
    double ot_score;
    double two_pt;      // two-point try (round 3 on)
};

struct Matchup {
    SideProbs home;
    SideProbs away;
};

struct GameResult {
    std::int32_t home_pts;
    std::int32_t away_pts;
    std::int32_t ot_rounds;  // 0 = decided in regulation
};

Matchup prepare_matchup(const Team& home, const Team& away, bool neutral, const GameParams& p);

// `draws` points at DrawLayout(p).size() uniforms in [0, 1).
GameResult play_game(const Matchup& m, const double* draws, const GameParams& p);

inline GameResult simulate_game(const Team& home, const Team& away, bool neutral, const GameParams& p,
                                const double* draws) {
    return play_game(prepare_matchup(home, away, neutral, p), draws, p);
}

}  // namespace cfb
