# Season rules (simplified, documented)

These are the rules every implementation (Python reference, NumPy, C++, CUDA)
must follow exactly. Reference code: `src/cfbsim/season_ref.py`. C++ version:
`cpp/src/season.cpp` ([cpp.md](cpp.md#season-pipeline-and-verification-mode)).

## 1. Which games count

- **Selection week** = the latest conference title game week (2025: week 15).
- Regular-season games with `week <= selection week` count. Later games (2025:
  Army-Navy, week 16) are played after CFP selection and are not simulated.
- Games already played (`played = 1` in the snapshot) keep their real score.
- FCS games count in overall records.

## 2. Conference standings

Only FBS teams in a real conference (`is_conference = 1`) are ranked. Teams
are ordered by these keys, in order:

1. **Conference win %** (conference games only). Compared as exact
   fractions; 0 conference games counts as .500.
2. **Head-to-head among tied teams:** win % in conference games played
   between teams tied on key 1. If they played no games against each other,
   .500. This handles 2-way and multi-way ties the same way. It is applied
   once; real rules re-apply it after each team is separated.
3. **Overall win %** (all counted games, before title games).
4. **SP+ rating** from the snapshot (higher first). This stands in for the
   metrics and CFP-ranking tiebreakers several conferences end with.
5. **Random draw** (one uniform number per team per season; lower first).
   Needed because some teams have identical ratings (2025: Delaware and
   Missouri State share the new-FBS default).

**Simplifications:** no records against common opponents, no shared-opponent
rankings, no division structure. The Sun Belt still uses divisions, so its
real title game is East winner vs West winner; our rule takes the top two
overall. Validation reproduces 9/9 real title-game matchups in 2024 and 5/9 in
2025 ([cfp_validation.md](cfp_validation.md)).

## 3. Conference champions

- A conference **crowns a champion only if it has at least 4 FBS members**.
  In 2025 the Pac-12 has 2 (Oregon State, Washington State); no champion was
  crowned, and it is treated like the independents.
- **With a title game:** #1 vs #2 in the standings. At a neutral site if
  `ccg_neutral = 1`; otherwise at #1's stadium (2025: AAC, CUSA, Mountain West,
  Sun Belt). The winner is champion.
- **Without a title game:** #1 in the standings is champion.

## 4. CFP selection (12-team format, 2025 version)

**Committee ranking (stand-in).** All FBS teams are ranked. Two rules are
implemented. **The default is `sor`**, chosen on 2024 and reported on 2025 in
[cfp_validation.md](cfp_validation.md):

- **`sor` (strength of record)**:
  `SOR = wins - expected wins of a benchmark team against the same schedule`.
  - The benchmark team has the 12th-best FBS rating in the snapshot.
  - Its win probability in each game is `Phi((r_bench - r_opp + site * hfa) / 15)`,
    where site is +1 at home, -1 away and 0 neutral. 15 is the game model's
    margin noise SD.
  - Wins and the schedule include the title game, if the team played one.
  - Ties go to higher rating, then the random draw.
- **`losses`**: fewest losses (title game included), then higher rating, then
  the random draw.

**Field.**
1. The **5 highest-ranked conference champions** get automatic bids.
2. The **7 highest-ranked other teams** fill the field.
3. **Seeding is straight by ranking** (2025 rule); seeds 1-4 get byes.

## 5. Playoff bracket

| Round | Games | Site |
|---|---|---|
| First round | 5 v 12, 6 v 11, 7 v 10, 8 v 9 | higher seed's stadium |
| Quarterfinals | 1 v (8/9), 2 v (7/10), 3 v (6/11), 4 v (5/12) | neutral |
| Semifinals | (1 bracket) v (4 bracket), (2 bracket) v (3 bracket) | neutral |
| Final | | neutral |

In neutral-site games the better seed is listed as "home" (a label only).

## 6. Random numbers per season (for exact cross-checks)

One season uses (see `SeasonDraws`):

- one 73-number game draw list (`docs/game_model.md`) per counted
  regular-season game;
- one per conference (title game slot; unused if none);
- 11 for the playoff, in this order: first round 5v12, 6v11, 7v10, 8v9;
  quarterfinals 1, 2, 3, 4; semifinals; final;
- one tiebreak number per team.

Any implementation given the same numbers must produce the same champions,
CFP field, seeds and national champion.

## 7. Outputs (per team, over all simulated seasons)

- mean regular-season wins;
- P(play in conference title game);
- P(win conference);
- P(make CFP);
- P(first-round bye);
- P(win national title).
