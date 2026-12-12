# Season snapshot format

A snapshot is a folder of plain CSV and JSON files that every simulator
(Python, C++, CUDA) reads. It is built from cached CFBD data:

```
python -m cfbsim.data.fetch --year 2024 --year 2025     # target year + tuning year
python -m cfbsim.data.snapshot --year 2025 --ratings A  # -> data/snapshots/2025_A_w00/
```

Folder name: `<year>_<ratings>_w<as-of-week>`. Building is deterministic: the
same cache always produces byte-identical files. Python code loads a snapshot
with `cfbsim.data.load.load_snapshot(path)`, which returns NumPy arrays.

## teams.csv

| column | type | meaning |
|---|---|---|
| team_id | int | 0..n-1. **FBS teams first** (0..n_fbs-1, sorted by name), then non-FBS opponents |
| name | str | CFBD school name |
| conference | str | empty for non-FBS |
| conf_id | int | index into conferences.csv; -1 for non-FBS |
| is_fbs | 0/1 | |
| off | float | offense, about points scored per game vs an average defense |
| def | float | defense, about points allowed per game vs an average offense (**lower is better**) |
| st | float | special teams, points |
| rating | float | off - def + st (expected margin vs an average team, neutral site) |
| rating_source | str | `prior_sp`, `final_sp`, `new_fbs_default` or `fcs_shared` |

## games.csv

Regular-season games only. **Conference title games and cancelled games are
excluded.** Sorted by week, then CFBD id.

| column | type | meaning |
|---|---|---|
| game_id | int | 0..m-1 |
| cfbd_id | int | CFBD game id |
| week | int | |
| home_id, away_id | int | team ids (at a neutral site, "home" is only a label) |
| neutral | 0/1 | no home-field advantage |
| conf_game | 0/1 | counts in conference standings (CFBD's flag; e.g. Army-Navy is 0) |
| played | 0/1 | 1 = result fixed to the real score (week <= as-of week) |
| home_pts, away_pts | int | real score if played, else -1 |

## conferences.csv

| column | type | meaning |
|---|---|---|
| conf_id | int | 0..k-1, sorted by name |
| name | str | |
| is_conference | 0/1 | 0 for "FBS Independents" (no standings, no champion) |
| has_ccg | 0/1 | holds a conference title game (2025: 9 of 10 conferences; the Pac-12 has 2 teams and no title game) |
| ccg_week | int | week of the title game, -1 if none |
| ccg_neutral | int | 1 = title game at a neutral site, 0 = higher seed hosts, -1 = no title game |
| n_teams | int | FBS members |

## meta.json

Contains:
- the ratings option and its **label**, which must be shown on any output;
- the as-of week;
- the national averages;
- tuning results: shrinkage `k`, `home_field_pts`, fit size and RMSE;
- the shared FCS rating and the new-FBS-team default (both relative to the national average);
- counts;
- `last_regular_week`.

## actual.json: validation only

Real conference champions, the real title games (teams, scores, site), the
12-team CFP field, and the final committee ranking. **Simulators must never read this file**; `load_snapshot` does not
load it.

## Data quirks found in CFBD (2024-2025)

- Title games are listed as regular-season week 15 games with notes like
  "SEC Championship". CFBD's `conferenceGame` flag on them is true in 2024 but
  false in 2025, so they are identified by their notes plus "both teams in the
  same conference".
- Army-Navy is in week 16, **after** the title games and CFP selection, and is
  not a conference game. Games with `week > ccg_week` happen after selection.
- In 2025, 126 regular-season games have a non-FBS (FCS) opponent. All non-FBS
  opponents share one rating.
