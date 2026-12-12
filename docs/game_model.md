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
4. **Overtime** (if tied).
   - Rounds 1-2: one possession each. TD (7) / FG (3) odds scale with matchup
     strength `E / avg_off`.
   - Round 3 and later: one two-point try each.
   - After 20 rounds, a coin flip decides. This keeps the loop bounded for the
     GPU version and is reached with probability below 1e-5.

Random draws happen in a fixed order (N, home possessions, away possessions,
overtime), so a seed fully determines a game.

## Parameters and why

| Parameter | Value | Source |
|---|---|---|
| avg_off / avg_def | 27.16 / 26.46 | Snapshot national averages (rating scale, not tuned) |
| home_field | 4.02 pts | Snapshot `meta.json`: fit on 2023 SP+ -> 2024 results |
| possessions | 11-15 (mean 13) | About the FBS average number of drives per team. The range sets game-to-game noise and was chosen from a sweep (below) to match the betting-market margin noise |
| fg_per_td | 0.37 | Rough national average (about 1.3 FG and 3.5 TD per team per game). **Not fitted**: per-team scoring-play counts would need more API calls. The calibration targets are not sensitive to it (sweep) |
| min_expected | 3 pts | Guard rail. Active for 0.2% of team-games with option A ratings and 2.1% with option E, almost all FCS offenses against elite defenses |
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
| Points per team | 27.47 | 26.29 | OK. The model follows the SP+ scale; margins are unaffected |
| Margin noise SD | **15.05** | **15.08** | Matches (this is what decides winners) |
| Total-points noise SD | 16.27 | 15.34 | Slightly high: the shared possession count adds correlation between the two teams' scores (0.08). Doesn't affect who wins |
| Overtime rate | 3.28% | 5.44% | **Low.** The actual rate's 95% interval is about 3.8-7.1% (41/753). See limitations |
| Slope of margin on expected margin | 0.995 | n/a | Margins track the rating gap |

Sweep used to choose the possession range and FG ratio (30 sims/game):

| possessions | fg_per_td | margin noise SD | OT rate |
|---|---|---|---|
| 11-15 | 0.30 | 15.24 | 3.6% |
| **11-15** | **0.37** | **15.05** | **3.3%** |
| 11-15 | 0.45 | 14.88 | 3.0% |
| 12-14 | 0.37 | 14.90 | 3.5% |
| 10-16 | 0.37 | 15.07 | 3.3% |

## Known limitations

- **No end-of-game strategy.** Real teams trailing by 3 play for a tying field
  goal, which is why real games tie (and go to overtime) more often than
  independent possessions predict. Effect on season odds is small: it changes
  how often games reach overtime, not the expected margin. A possible later
  refinement: alternate possessions and let the last possession depend on the
  score.
- Every TD is worth 7: no missed extra points, two-point tries in regulation,
  safeties or defensive scores.
- The FG/TD ratio is the same for every offense; really, weak offenses kick
  relatively more field goals.
- All teams have the same tempo (CFBD's SP+ pace field is empty).
- Overtime ignores that the second team knows what the first team scored.
- Teams don't have home/away splits beyond the single home-field value.
