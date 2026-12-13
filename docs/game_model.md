# Game model (possession level)

Code: `src/cfbsim/game.py`. Tests: `tests/test_game.py`. Calibration report:
`python tools/calibrate_game.py`.

## Steps

1. **Expected points.**
   `E_team = off_team + (def_opp - avg_def) + st_team`, then home field is
   split evenly (+hfa/2 home, -hfa/2 away). The expected margin is exactly the
   SP+ rating gap plus home field.
2. **Per-possession odds.**
   With `e = E / mean_possessions` and `P(FG) = r * P(TD)`, solving
   `7 P(TD) + 3 P(FG) = e` gives `P(TD) = e / (7 + 3r)`.
3. **Regulation.**
   - Possessions per team: N, uniform on 11..15, the same N for both teams.
   - Each possession draws one uniform number u: TD if u < P(TD), FG if
     u < P(TD) + P(FG), otherwise no score.
   - **End of game:** a coin flip decides which team has the final
     possession. If that team trails by exactly 3, it plays for the tying
     field goal: on that possession P(FG) rises to `late_fg_prob` (0.60),
     capped at 1 - P(TD). P(TD) is unchanged, so its chance of winning outright
     is unchanged; the extra field goals become ties and go to overtime.
4. **Overtime** (if tied).
   - Rounds 1-2: one possession each. TD (7) / FG (3) odds scale with matchup
     strength `E / avg_off`.
   - Round 3 and later: one two-point try each.
   - After 20 rounds, a coin flip decides. This keeps the loop bounded for the
     GPU version and is reached with probability below 1e-5.

## Random numbers: the draw list

Every game uses one fixed-length list of 73 uniform random numbers
(`DrawLayout` in game.py):

| Position | Use |
|---|---|
| 0 | possession count: `N = 11 + floor(u * 5)` |
| 1-15 | home possessions (only the first N used) |
| 16-30 | away possessions |
| 31 | who has the final possession (u < 0.5: home) |
| 32-71 | overtime: round r uses positions 32+2(r-1) (home) and 33+2(r-1) (away) |
| 72 | coin flip if still tied after 20 rounds |

A seed or a draw list fully determines a game. Because the layout is fixed,
the same list can be fed to any implementation, and the results must be
**bit-identical**. That is how the vectorized version is verified now, and how
C++ and CUDA will be verified later.

## Vectorized version (`src/cfbsim/vgame.py`)

`simulate_games(home, away, neutral, teams, params, rng=... | draws=...)`
simulates any array of games at once, e.g. (seasons x 879 games).

- **Fast mode (`rng`):** draws positions 0-31 in one block and generates
  overtime numbers only for tied games. This is statistically identical to the
  reference, but not draw-for-draw.
- **Verification mode (`draws`):** takes full 73-number lists and matches
  `game.simulate_game` exactly (tested on 20,000 random matchups, 20,000
  overtime-heavy games, a hand-built end-of-game case, and 5x the 2025
  schedule).

Rough speed (not the benchmark): about 0.6 us per game vectorized vs 12.5 us
one at a time.

## C++ version (`cpp/src/game.cpp`)

The same model in C++, split into `prepare_matchup` (all floating-point math,
once per game) and `play_game` (draws compared against the stored
probabilities). In verification mode it matches `game.simulate_game` exactly,
including on draws placed exactly on each probability threshold. Details and
tests: [cpp.md](cpp.md#game-model-and-verification-mode).

## Parameters and why

| Parameter | Value | Source |
|---|---|---|
| avg_off / avg_def | 27.16 / 26.46 | Snapshot national averages (rating scale, not tuned) |
| home_field | 4.02 pts | Snapshot `meta.json`: fit on 2023 SP+ -> 2024 results |
| possessions | 11-15 (mean 13) | About the FBS average number of drives per team. The range sets game-to-game noise and was chosen from a sweep (below) to match the betting-market margin noise |
| fg_per_td | 0.37 | Rough national average (about 1.3 FG and 3.5 TD per team per game). **Not fitted**: per-team scoring-play counts would need more API calls. The calibration targets are not sensitive to it (sweep) |
| min_expected | 3 pts | Guard rail. Active for 0.2% of team-games with option A ratings and 2.1% with option E, almost all FCS offenses against elite defenses |
| late_fg_prob | 0.60 | Chance of getting the tying field goal when playing for it on the final possession (reaching range and making the kick). Chosen from a sweep (below) to bring the overtime rate into the real range; plausible but **not measured directly** |
| max_score_prob | 0.90 | Guard rail; never reached in 2025 (max expected points seen 59, cap 69) |
| ot_td_avg / ot_fg_share | 0.45 / 0.60 | **Assumed** average OT possession: 45% TD, 33% FG, 22% nothing. Not fitted |
| two_pt_avg | 0.45 | **Assumed**, near typical two-point success rates. Not fitted |

## Calibration (2025 FBS-vs-FBS regular season, option E ratings)

Actual values come from 753 real games. The model figures come from 30
simulations of each game (seed 1). The noise SDs measure how far results land
from the expectation: for the real games, the expectation is the median
closing spread / over-under from CFBD's betting lines.

| Measure | Model | 2025 actual | Verdict |
|---|---|---|---|
| Points per team | 27.49 | 26.29 | OK. The model follows the SP+ scale; margins are unaffected |
| Margin noise SD | **15.01** | **15.08** | Matches (this is what decides winners) |
| Total-points noise SD | 16.20 | 15.34 | Slightly high: the shared possession count adds correlation between the two teams' scores (0.08). Doesn't affect who wins |
| Overtime rate | 5.02% | 5.44% | OK, inside the actual rate's 95% interval of about 3.8-7.1% (41/753). Was 3.3% before the end-of-game rule |
| Slope of margin on expected margin | 0.982 | n/a | Margins track the rating gap |

Sweep for `late_fg_prob` (30 sims/game, seed 1; at 0.0 the rule is off).
At 0.6, a larger run (113k games) gives 4.75% +/- 0.12%:

| late_fg_prob | OT rate | margin noise SD |
|---|---|---|
| 0.0 | 3.57% | 14.93 |
| 0.3 | 4.08% | 14.99 |
| 0.5 | 4.48% | 15.00 |
| **0.6** | **4.95%** | **15.01** |
| 0.7 | 5.21% | 15.06 |

Earlier sweep, before the end-of-game rule, used to choose the possession range
and FG ratio (30 sims/game):

| possessions | fg_per_td | margin noise SD | OT rate |
|---|---|---|---|
| 11-15 | 0.30 | 15.24 | 3.6% |
| **11-15** | **0.37** | **15.05** | **3.3%** |
| 11-15 | 0.45 | 14.88 | 3.0% |
| 12-14 | 0.37 | 14.90 | 3.5% |
| 10-16 | 0.37 | 15.07 | 3.3% |

## Known limitations

- **End-of-game strategy is only the "trailing by 3" case.** Real teams that
  are tied with the last possession also play for a winning field goal (which
  would end some games before overtime), and teams trailing by 4-8 need a
  touchdown (no change in the model). Only the final possession is
  score-aware; real end-game strategy starts earlier.
- Every TD is worth 7: no missed extra points, two-point tries in regulation,
  safeties or defensive scores.
- The FG/TD ratio is the same for every offense; really, weak offenses kick
  relatively more field goals.
- All teams have the same tempo (CFBD's SP+ pace field is empty).
- Overtime ignores that the second team knows what the first team scored.
- Teams don't have home/away splits beyond the single home-field value.
