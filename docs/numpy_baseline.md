# NumPy baseline: how the season is vectorized

Code: `src/cfbsim/season.py`. Rules: [season_rules.md](season_rules.md).
Reference it must match: `src/cfbsim/season_ref.py`.

```
python -m cfbsim.season --snapshot data/snapshots/2025_A_w00 --sims 100000 [--out odds.csv]
```

## Layout

Seasons are processed in batches of B (default 1000). Every array has the
season as its first axis. Python loops run only over conferences (9) and
playoff rounds (4), never over seasons or games.

| Step | Vectorized as |
|---|---|
| Regular season | `simulate_games` on (B, 878 games); games already played are filled from the snapshot |
| Records | `np.bincount` over flattened (season, team) ids; losses = games played - wins |
| Standings | per conference: head-to-head grid W (B, n, n) built by `np.bincount`; teams tied on conference % found by comparing (B, n, n); head-to-head record among the tied via `np.einsum`; order via `np.lexsort` on the five keys |
| Title games | one `simulate_games` call on (B, 9 conferences) |
| Committee ranking | `np.lexsort` over (B, 136 FBS teams) on (SOR or losses, rating, random draw) |
| CFP field | in rank order: auto bids = champions with cumulative count <= 5; at-large = others with cumulative count <= 12 - auto |
| Playoff | four `simulate_games` calls on (B, games in round), using gathers by seed number |
| Counting | `np.bincount` per output |

Exactness notes:
- Win percentages are compared as floats. Equal fractions (e.g. 2/4 and 1/2)
  give identical floats, and different ones differ by far more than rounding
  error, so the order is the same as the reference's exact fractions.
- `np.lexsort` is stable, like Python's `sorted`.

## Verification

| Check | Result |
|---|---|
| Same random numbers as the reference (verification mode), 2025 schedule, both committee rules, 40 seasons each | identical wins, title-game finalists, champions, CFP seeds, national champion |
| Same, with 400 games already played | identical |
| Same, with every rating set equal (random tiebreak decides often) | identical |
| Fast mode vs verification mode, 3000 seasons each | mean wins and CFP odds within 4.5 standard errors for every team |
| Invariants (fast mode, 3000 seasons) | champions only in conferences that crown one; 12 distinct FBS teams; >= 5 champions in the field; champion in the field |
| Mutation tests (head-to-head removed; 4 auto bids instead of 5) | caught by the exact-match tests |

## Baseline optimizations (applied before recording benchmarks)

The baseline should be a reasonable NumPy implementation, not a strawman.
Profiling one 1,000-season batch showed 85% of the time in `simulate_games`.
Four standard optimizations were applied, all keeping the same algorithm
(explicit per-possession draws):

1. **Per-matchup work done once.** Expected points and scoring probabilities
   for a regular-season game are the same in every simulated season, so they
   are computed for 878 matchups and broadcast, not for 878,000 games
   (`simulate_games(..., shape=)`). Same arithmetic, identical results.
2. **32-bit draws in fast mode.** Random numbers and the thresholds they are
   compared with are float32. Probabilities shift by at most about 6e-8.
   Verification mode stays float64, so the exact-match tests still hold.
3. **Counting with small integers.** Possession outcomes are summed as int16
   instead of `count_nonzero`.
4. **One gather for the final possession** instead of two `take_along_axis`
   calls and a select.

Effect, measured back to back (median of 7 batches of 1,000 seasons):

| | ms per 1,000 seasons | seasons/s |
|---|---|---|
| Before (PR 3 code) | 875 | 1,142 |
| After | 622 | 1,607 |

That is about 1.4x faster. All exact-match tests (verification mode) and
statistical tests (fast mode) pass after the change.

**Not applied:** drawing touchdown/field-goal counts directly
(`rng.multinomial`) would be much faster, but it changes the algorithm. If it
is ever used, it goes into every implementation as its own benchmark entry.

## Benchmarks

Recorded numbers: [benchmarks.md](benchmarks.md).
