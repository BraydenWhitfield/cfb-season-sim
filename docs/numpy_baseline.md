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

## First timings (rough; the recorded benchmark comes in PR 5)

| | |
|---|---|
| Reference (plain Python) | about 71 seasons/s |
| NumPy, batch 1000 | about 1,490 seasons/s (100,000 seasons in 67 s) |
| Peak NumPy memory per batch | 92 MiB (B=250), 365 MiB (B=1000), 1.46 GiB (B=4000) |

Memory depends on the batch size, not on the total number of seasons, so 1M
seasons runs in the same memory as 1,000.
