# Committee stand-in: validation and choice

**Decision: `sor` (strength of record) is the default committee ranking rule.**
It was chosen on 2024; 2025 was run only after the choice and is reported here,
not used for tuning.

```
python -m cfbsim.validate_cfp data/snapshots/2024_A_w15 data/snapshots/2025_A_w15
```

## Method

Each real season is replayed through the selection rules with no randomness:

- all regular-season games use their real results (snapshots built as of the
  selection week, `*_w15`);
- conference title games use the real matchups and winners (`actual.json`);
- each rule ranks all FBS teams, then the field is picked as in
  [season_rules.md](season_rules.md) (5 highest-ranked champions plus 7 others).

**Metrics**, compared with the real outcome:

- **field**: real CFP teams in our 12;
- **top-12 overlap**: our top 12 vs the committee's final top 12;
- **top-25 rank error**: mean |our rank - committee rank| over the committee's top 25;
- **seeds**: positions matching straight seeding by the real ranking. Only
  meaningful for 2025; 2024 reserved byes for conference champions.

Option A ratings (no hindsight) are the primary result. Option E (hindsight) is
shown for reference only.

## 2024: used to choose

| Rule (option A ratings) | Field | Top-12 overlap | Top-25 rank error |
|---|---|---|---|
| **sor** | 10/12 | **11/12** | **3.4** |
| losses | **11/12** | 10/12 | 4.6 |

- **sor**: misses Clemson and SMU, adds Army and BYU.
- **losses**: misses Clemson, adds Army. It ranks Army #4 and Boise State #3;
  the committee had neither in its top 8, and Army outside the top 25.

**Choice and a change of criterion.** The plan said to pick the rule with the
better field match, which would be `losses` (11 vs 10). That is a one-team
difference in one season. Ranking accuracy over the top 25 uses far more data,
and under the 2025 format the ranking order also decides byes and seeds, which
drive title odds. `sor` is clearly better there. The project owner chose `sor`
with this changed criterion **before** 2025 was run.

Option E (hindsight), for reference: sor 10/12, top-12 11/12, rank error 2.7;
losses 10/12, 10/12, 3.9.

## 2025: held out, reported only

| Rule (option A ratings) | Field | Top-12 overlap | Top-25 rank error | Seeds |
|---|---|---|---|---|
| **sor** | 10/12 | 10/12 | **2.9** | 4/12 |
| losses | 10/12 | 11/12 | 4.5 | 3/12 |

- **sor**: misses Alabama and Miami, adds Notre Dame and Vanderbilt. Both
  misses were the committee's #9 and #10; Notre Dame was its #11.
- Option E (hindsight): sor 11/12 (misses Miami, adds BYU), rank error 3.2.

## Tiebreakers: real title-game matchups reproduced

| Season | Reproduced | Misses (real vs ours) |
|---|---|---|
| 2024 | 9/9 | - |
| 2025 | 5/9 | ACC: Virginia v Duke vs Virginia v SMU. MAC: W. Michigan v Miami (OH) vs W. Michigan v Ohio. Mountain West: Boise State v UNLV vs New Mexico v Boise State. Sun Belt: James Madison v Troy vs James Madison v Old Dominion |

The Sun Belt miss is structural: it still plays in two divisions (East winner
vs West winner), and our rules ignore divisions. The other misses come from
real multi-team tiebreak procedures (common opponents, conference-specific
metrics) that the simplified rule leaves out.

## Limitations

- **Two seasons is little evidence.** Each season contributes one field of 12.
- **Army 2024** shows the main weakness of a pure record-based score: an 11-1
  team with a weak schedule ranks higher than the committee ranked it. The
  real committee also weighs team quality ("eye test"). A blend of SOR and
  rating could help, but tuning its weight on one season would overfit.
  Possible later work.
- **Sun Belt divisions** are not modelled (see above). Adding a division field
  to the snapshot would fix it.
- Replays use real title-game winners; in simulations our standings choose
  the finalists, so the 2025 tiebreaker misses also affect simulated
  conference odds.
