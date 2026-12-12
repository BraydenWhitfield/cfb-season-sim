# Team ratings and hindsight leakage

## What CFBD's `/ratings/sp` returns

- Query parameters are only `year` and `team`. There is no `week` parameter
  and no preseason option.
- For 2025, the response has 137 rows: 136 FBS teams plus a `nationalAverages`
  row. Only `rating`, `offense.rating`, `defense.rating`,
  `specialTeams.rating` and the rankings are filled in. Every detail field
  (`secondOrderWins`, `sos`, success rate, explosiveness, havoc, ...) is null.
- The docs don't say when the ratings are from, so this was tested (checked
  2026-12-12).

### Test: are 2025 ratings preseason or final?

A least-squares margin rating (home margin = rating_home - rating_away + home
field) was fit to all 762 completed 2025 regular-season FBS-vs-FBS games, then
compared with SP+:

| Ratings | Correlation with 2025 results-based rating | Game-margin RMSE |
|---|---|---|
| 2025 SP+ | **0.979** | 13.1 pts |
| 2024 SP+ (prior year) | 0.736 | 18.2 pts |

A 0.98 correlation with the same season's results means the 2025 values are
**end-of-season ratings**. Using them to forecast 2025 is hindsight.

## Ratings sources used

### Option A: preseason backtest (default)

Label: **"Preseason backtest: prior-year final SP+, regressed toward the mean"**

- Input: year Y-1 final SP+ offense/defense, pulled toward the national average
  by a shrinkage factor.
- The shrinkage factor is tuned on the previous season pair (2023 SP+ -> 2024
  results) and then applied to 2024 SP+ -> 2025. The 2025 season is never used
  to tune anything.

**Known limitations (option A):**

- **Transfers and recruiting:** roster turnover between seasons is ignored. The
  transfer portal makes year-to-year carryover weaker than it used to be.
- **Coaching changes:** a new staff (scheme, development, or a turnaround or
  collapse) is not reflected.
- **New FBS teams:** teams that were FCS in Y-1 have no prior SP+. For 2025
  these are **Delaware** and **Missouri State**. They get a fixed default rating
  (a low-FBS percentile, to be documented with the snapshot builder).
- **FCS opponents:** one shared low rating, not individual ratings.
- **Static within the season:** ratings don't update as results come in. Phase
  1.5 (fitted model through week N) addresses this.

### Option E: hindsight ratings (benchmark only)

Label: **"HINDSIGHT RATINGS: benchmarking only, not a forecast"**

- Input: year Y final SP+.
- Allowed for performance benchmarks, because runtime does not depend on which
  ratings are used.
- Never presented as a forecast or compared with actual results as evidence of
  accuracy.

## Other point-in-time data CFBD has (not used yet)

- `/ratings/elo?preseason=true`: opening-game Elo (overall only, no off/def split).
- Each game record has `homePregameElo` / `awayPregameElo`, giving week-by-week
  point-in-time Elo. This is a possible input for "as of week N" backtests.
