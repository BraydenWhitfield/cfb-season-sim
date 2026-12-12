# Phase 1 design (Python baseline)

Decisions agreed before writing code. Update this file when a decision changes.

## Simulation model: drive-level

Each game is simulated possession by possession:

- Each team gets a random number of possessions (about 10-14).
- Each possession is a categorical draw over {touchdown, field goal, no score},
  with probabilities from the offense rating vs the opposing defense rating.
- Home field is a small shift. Tied games go to overtime, repeated until one
  team leads.
- Calibration targets: about 28 points per team on average, and an expected
  margin that matches the rating gap.

Drive-level was chosen over game-level because the GPU version then has real
work per game (variable-length loops, divergence, RNG state per thread),
instead of one random number and a compare.

## Season pipeline (per simulation)

1. Play unplayed regular-season games; games already played keep their real result.
2. Conference standings and simplified tiebreakers.
3. Conference title games (top 2 in the standings, neutral site).
4. CFP selection via the documented proxy rule (`docs/cfp_rule.md`, to be written).
5. Accumulate counts; never store per-game results for every simulation
   (1M sims x ~800 games would not fit in memory).

## Ratings: SP+ offense/defense (v1), fitted model in Phase 1.5

CFBD's SP+ for a season is the end-of-season rating (verified; see
[ratings.md](ratings.md)). So the 2025 backtest uses **option A**: 2024 final
SP+, regressed toward the mean, with the shrinkage tuned on 2023->2024. Final
2025 SP+ (**option E**) is allowed only for benchmark runs and is labelled as
hindsight. Limitations are listed in ratings.md.

## Target: 2025 backtest

The 2025 season is used as a backtest because the actual CFP bracket is known,
so it can be compared against the simulator.

## Data layout

Snapshots are flat, struct-of-arrays files (team ids 0..N-1; game arrays
`home`, `away`, `neutral`, `conf_game`, `played`, scores; team arrays `off`,
`def`, `conf_id`), so the C++ and CUDA versions can load them directly.

## Verification

1. Unit tests on small hand-built leagues (tiebreakers, CFP selection).
2. Game-model calibration (points, margins, win probability vs rating gap, OT rate).
3. Invariants every run: conference title odds sum to 1; CFP odds sum to 12;
   games already played never change.
4. One-season-at-a-time reference implementation as the oracle for the vectorized one.
5. Cross-language: statistical agreement within a few standard errors, with a
   multiple-comparison correction, plus an exact mode using a shared
   counter-based RNG (Philox).

## Open questions

- None currently.
