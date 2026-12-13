# 2025 backtest: preseason odds vs what happened

```
python tools/backtest.py [--markdown]
```

**Odds:** the 1M-season NumPy reference run on the 2025 preseason snapshot
(`bench/results/odds_numpy_2025_A_w00_1M.csv`): option A ratings (2024 final
SP+, regressed toward the mean, shrinkage tuned on 2023 -> 2024), committee
rule `sor`. Nothing from the 2025 season was used to build or tune it.
**Outcome:** `data/snapshots/2025_A_w00/actual.json` (real conference champions,
CFP field and final committee ranking). The simulators never read this file.

**Caveat:** one season is one draw from the odds. A 20% team that wins its
conference is not a miss in itself; these figures describe 2025, they do not
prove (or disprove) calibration.

## Summary

| | Result | No-information baseline |
|---|---|---|
| Real CFP teams in the preseason top 12 by CFP odds | **7 / 12** | |
| Brier score, CFP odds (136 FBS teams) | **0.0538** (skill **+33%**) | 0.0804 (every team 12/136) |
| Conference champions that were the preseason favorite | 2 / 9 | |
| Brier score, conference title odds | 0.0645 (skill **-2%**) | 0.0634 (every team 1 / conference size) |

- **CFP odds carried real information.** The top of the preseason board held
  up: Ohio State, Ole Miss, Oregon and Alabama were the model's top 4 and all
  made the field; 7 of the top 12 did. Missed: Texas A&M (#14), James Madison
  (#33), Oklahoma
  (#40), Tulane (#43) and Texas Tech (#59).
  In the top 12 but not the field: Notre Dame, Texas, Penn State, Tennessee, SMU.
- **Conference title odds were no better than giving every team in a
  conference the same chance.** Only Boise State and James Madison were favorites; Texas Tech (3.2%,
  10th of 16), Duke (3.6%) and Kennesaw State (0.2%, last of 12) won. Title
  odds depend on the whole conference's order, which last year's ratings
  predict poorly.
- **The likely cause is the ratings, not the season simulation.** Option A carries last
  season's SP+ forward with a uniform shrink. It ignores roster turnover
  (transfers, recruiting) and coaching changes ([ratings.md](ratings.md)),
  the most likely source of misses like these. Testing that needs roster
  data (future work). The committee stand-in
  itself reproduces 10 of 12 real CFP teams when given the real results
  ([cfp_validation.md](cfp_validation.md)).

## Real CFP field


| Real CFP team | Preseason CFP odds | Preseason rank |
|---|---|---|
| Ohio State | 79.6% | 1 |
| Ole Miss | 64.5% | 2 |
| Oregon | 60.4% | 3 |
| Alabama | 58.4% | 4 |
| Georgia | 54.8% | 6 |
| Miami | 43.6% | 9 |
| Indiana | 34.1% | 11 |
| Texas A&M | 24.5% | 14 |
| James Madison | 10.6% | 33 |
| Oklahoma | 7.3% | 40 |
| Tulane | 7.1% | 43 |

## Conference champions


| Conference | Champion | Preseason title odds | Rank in conference | Preseason favorite |
|---|---|---|---|---|
| ACC | Duke | 3.6% | 7 of 17 | Miami (30.3%) |
| American Athletic | Tulane | 14.6% | 3 of 14 | Memphis (26.9%) |
| Big 12 | Texas Tech | 3.2% | 10 of 16 | BYU (21.0%) |
| Big Ten | Indiana | 8.6% | 4 of 18 | Ohio State (44.6%) |
| Conference USA | Kennesaw State | 0.2% | 12 of 12 | Liberty (30.6%) |
| Mid-American | Western Michigan | 2.8% | 7 of 13 | Ohio (23.1%) |
| Mountain West | Boise State | 42.6% | 1 of 12 | Boise State (42.6%) |
| SEC | Georgia | 14.5% | 3 of 16 | Ole Miss (28.6%) |
| Sun Belt | James Madison | 21.1% | 1 of 14 | James Madison (21.1%) |
