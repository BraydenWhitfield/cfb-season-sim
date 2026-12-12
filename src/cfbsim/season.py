"""Vectorized season simulator: the NumPy baseline.

Same rules as the reference (season_ref.py, docs/season_rules.md), but every
step works on a batch of B seasons at once:

    regular season  simulate_games on a (B, games) array
    records         np.bincount over (season, team) ids
    standings       per conference: head-to-head grids (B, n, n), np.einsum, np.lexsort
    title games     simulate_games on (B, conferences with a title game)
    committee       np.lexsort over (B, FBS teams)
    CFP field       cumulative counts in rank order
    playoff         four rounds of simulate_games on (B, games in round)

The only Python loops are over conferences and playoff rounds, never over
seasons or games.

Usage:
    python -m cfbsim.season --snapshot data/snapshots/2025_A_w00 --sims 100000
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cfbsim.data.load import load_snapshot
from cfbsim.game import DrawLayout
from cfbsim.season_ref import (AUTO_BIDS, BYES, FIELD_SIZE, FIRST_ROUND, N_PLAYOFF_GAMES,
                               QF_VS_FIRST_ROUND, RULES, DEFAULT_RULE, SEMIFINALS, Counts,
                               League)
from cfbsim.vgame import TeamArrays, simulate_games


# ---------------------------------------------------------------- precomputed structure

@dataclass(frozen=True)
class _Conf:
    conf: int
    members: np.ndarray      # team ids
    games: np.ndarray        # indices of this conference's conference games
    li: np.ndarray           # local index of each game's home team
    lj: np.ndarray           # local index of each game's away team


class VecLeague:
    """League plus the index arrays the vectorized steps need (built once)."""

    def __init__(self, league: League):
        self.lg = league
        self.teams = TeamArrays(np.array([t.off for t in league.teams]),
                                np.array([t.defense for t in league.teams]),
                                np.array([t.st for t in league.teams]))
        T, G = league.n_teams, league.n_games
        self.games_per_team = np.bincount(np.r_[league.game_home, league.game_away], minlength=T)
        conf_mask = league.game_conf
        self.conf_games_per_team = np.bincount(
            np.r_[league.game_home[conf_mask], league.game_away[conf_mask]], minlength=T)
        self.unplayed = np.flatnonzero(~league.game_played)
        self.confs = []
        for c in range(league.n_conf):
            if not league.conf_crowns[c]:
                continue
            members = np.flatnonzero(league.team_conf[: league.n_fbs] == c)
            loc = np.full(T, -1)
            loc[members] = np.arange(members.size)
            g = np.flatnonzero(conf_mask & (league.team_conf[league.game_home] == c))
            self.confs.append(_Conf(c, members, g, loc[league.game_home[g]],
                                    loc[league.game_away[g]]))
        self.ccg_confs = np.array([c.conf for c in self.confs if league.conf_has_ccg[c.conf]],
                                  dtype=int)


# ---------------------------------------------------------------- random numbers

@dataclass(frozen=True)
class BatchDraws:
    """SeasonDraws for B seasons stacked (verification mode)."""
    games: np.ndarray     # (B, n_games, 73)
    ccg: np.ndarray       # (B, n_conf, 73)
    playoff: np.ndarray   # (B, 11, 73)
    tiebreak: np.ndarray  # (B, n_teams)

    @classmethod
    def stack(cls, season_draws) -> "BatchDraws":
        return cls(*(np.stack([getattr(d, f) for d in season_draws])
                     for f in ("games", "ccg", "playoff", "tiebreak")))


class _Source:
    """Hands out game results / tiebreak numbers from either an rng (fast mode)
    or BatchDraws (verification mode)."""

    def __init__(self, vl: VecLeague, rng=None, draws: BatchDraws | None = None):
        self.vl, self.rng, self.draws = vl, rng, draws

    def games(self, b, home, away, neutral, kind, slots):
        """Simulate a (B, k) block of games; home/away/neutral broadcast to
        (B, k). kind/slots locate the draws in verification mode."""
        shape = (b, len(slots))
        if self.draws is None:
            return simulate_games(home, away, neutral, self.vl.teams, self.vl.lg.params,
                                  rng=self.rng, shape=shape)
        d = getattr(self.draws, kind)[:, slots]
        return simulate_games(home, away, neutral, self.vl.teams, self.vl.lg.params,
                              draws=d, shape=shape)

    def tiebreak(self, b):
        if self.draws is None:
            return self.rng.random((b, self.vl.lg.n_teams))
        return self.draws.tiebreak


# ---------------------------------------------------------------- one batch

@dataclass
class BatchOutcome:
    reg_wins: np.ndarray     # (B, n_teams)
    finalists: np.ndarray    # (B, n_conf, 2), -1 where none
    champions: np.ndarray    # (B, n_conf), -1 where none
    cfp_seeds: np.ndarray    # (B, 12)
    champion: np.ndarray     # (B,)


class _StageTimer:
    """Adds elapsed seconds per stage into a dict (no-op when stages is None)."""

    def __init__(self, stages: dict | None):
        self.stages = stages
        self.t = time.perf_counter() if stages is not None else 0.0

    def lap(self, name: str) -> None:
        if self.stages is not None:
            now = time.perf_counter()
            self.stages[name] = self.stages.get(name, 0.0) + now - self.t
            self.t = now


STAGES = ("regular season", "records", "standings", "title games", "committee ranking",
          "cfp field", "playoff")


def simulate_batch(vl: VecLeague, b: int, rule: str = DEFAULT_RULE, rng=None,
                   draws: BatchDraws | None = None, stages: dict | None = None) -> BatchOutcome:
    """Simulate b seasons. If `stages` is a dict, time spent per stage (seconds)
    is added into it."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    timer = _StageTimer(stages)
    lg = vl.lg
    T, n_fbs = lg.n_teams, lg.n_fbs
    src = _Source(vl, rng, draws)
    rows = np.arange(b)

    # 1. Regular season: real scores for played games, simulate the rest.
    home_pts = np.broadcast_to(lg.game_home_pts, (b, lg.n_games)).astype(np.int32)
    away_pts = np.broadcast_to(lg.game_away_pts, (b, lg.n_games)).astype(np.int32)
    u = vl.unplayed
    if u.size:
        r = src.games(b, lg.game_home[u], lg.game_away[u], lg.game_neutral[u], "games", u)
        home_pts[:, u] = r.home_pts
        away_pts[:, u] = r.away_pts
    home_won = home_pts > away_pts
    timer.lap("regular season")

    # 2. Records via bincount over flattened (season, team) ids.
    winner = np.where(home_won, lg.game_home, lg.game_away)
    offs = (rows * T)[:, None]
    wins = np.bincount((winner + offs).ravel(), minlength=b * T).reshape(b, T)
    conf_w = winner[:, lg.game_conf]
    conf_wins = np.bincount((conf_w + offs).ravel(), minlength=b * T).reshape(b, T)
    losses = vl.games_per_team - wins
    tiebreak = src.tiebreak(b)
    timer.lap("records")

    # 3-4. Standings and title games.
    finalists = np.full((b, lg.n_conf, 2), -1)
    champions = np.full((b, lg.n_conf), -1)
    for c in vl.confs:
        order = _standings(vl, c, home_won, wins, conf_wins, tiebreak, b)
        if lg.conf_has_ccg[c.conf]:
            finalists[:, c.conf] = order[:, :2]
        else:
            champions[:, c.conf] = order[:, 0]
    timer.lap("standings")
    ccg_w = np.zeros((b, T), dtype=np.int64)
    ccg_l = np.zeros((b, T), dtype=np.int64)
    ccg_p = np.zeros((b, T))
    if vl.ccg_confs.size:
        cc = vl.ccg_confs
        s1, s2 = finalists[:, cc, 0], finalists[:, cc, 1]
        neutral = lg.conf_ccg_neutral[cc]
        r = src.games(b, s1, s2, neutral, "ccg", cc)
        s1_won = r.home_pts > r.away_pts
        w, l = np.where(s1_won, s1, s2), np.where(s1_won, s2, s1)
        champions[:, cc] = w
        rr = rows[:, None]
        ccg_w[rr, w] = 1
        ccg_l[rr, l] = 1
        site1 = np.where(neutral, 1, 2)          # bench_p column for seed 1's site
        site2 = np.where(neutral, 1, 0)
        ccg_p[rr, s1] = lg.bench_p[s2, site1]
        ccg_p[rr, s2] = lg.bench_p[s1, site2]
    timer.lap("title games")

    # 5. Committee ranking over FBS teams (np.lexsort: last key is primary).
    tb = tiebreak[:, :n_fbs]
    neg_rating = np.broadcast_to(-lg.team_rating[:n_fbs], (b, n_fbs))
    if rule == "sor":
        sor = (wins + ccg_w)[:, :n_fbs] - lg.bench_exp_reg[:n_fbs] - ccg_p[:, :n_fbs]
        ranking = np.lexsort((tb, neg_rating, -sor), axis=-1)
    else:
        ranking = np.lexsort((tb, neg_rating, (losses + ccg_l)[:, :n_fbs]), axis=-1)
    timer.lap("committee ranking")

    # 6. Field: 5 best-ranked champions, then the best others, seeded by rank.
    is_champ = np.zeros((b, T), dtype=bool)
    cm = champions >= 0
    is_champ[np.nonzero(cm)[0], champions[cm]] = True
    champ_in_rank = np.take_along_axis(is_champ[:, :n_fbs], ranking, axis=1)
    auto = champ_in_rank & (np.cumsum(champ_in_rank, axis=1) <= AUTO_BIDS)
    n_at_large = FIELD_SIZE - auto.sum(axis=1, keepdims=True)
    others = ~auto
    at_large = others & (np.cumsum(others, axis=1) <= n_at_large)
    seeds = ranking[auto | at_large].reshape(b, FIELD_SIZE)
    timer.lap("cfp field")

    # 7. Playoff, round by round. Seed numbers are 1-based; better seed is "home".
    def play(slots, seed_a, seed_b, neutral):
        hi, lo = np.minimum(seed_a, seed_b), np.maximum(seed_a, seed_b)
        home = np.take_along_axis(seeds, hi - 1, axis=1)
        away = np.take_along_axis(seeds, lo - 1, axis=1)
        r = src.games(b, home, away, neutral, "playoff", slots)
        return np.where(r.home_pts > r.away_pts, hi, lo)

    fr_hi = np.broadcast_to([a for a, _ in FIRST_ROUND], (b, 4))
    fr_lo = np.broadcast_to([z for _, z in FIRST_ROUND], (b, 4))
    fr = play(np.arange(4), fr_hi, fr_lo, False)
    qf = play(np.arange(4, 8), np.broadcast_to(np.arange(1, 5), (b, 4)),
              fr[:, QF_VS_FIRST_ROUND], True)
    sf = play(np.arange(8, 10), qf[:, [x for x, _ in SEMIFINALS]],
              qf[:, [y for _, y in SEMIFINALS]], True)
    final = play(np.arange(10, 11), sf[:, :1], sf[:, 1:], True)
    champion = seeds[rows, final[:, 0] - 1]
    timer.lap("playoff")

    return BatchOutcome(wins, finalists, champions, seeds, champion)


def _standings(vl, c: _Conf, home_won, wins, conf_wins, tiebreak, b):
    """(B, n) team ids of conference c, best first (docs/season_rules.md section 2)."""
    n = c.members.size
    m = c.members
    # Head-to-head grid: W[s, i, j] = conference wins of member i over member j.
    hw = home_won[:, c.games]
    cell = np.where(hw, c.li * n + c.lj, c.lj * n + c.li) + (np.arange(b) * n * n)[:, None]
    W = np.bincount(cell.ravel(), minlength=b * n * n).reshape(b, n, n)

    cg = vl.conf_games_per_team[m]
    cp = np.where(cg > 0, conf_wins[:, m] / np.maximum(cg, 1), 0.5)            # key 1
    tied = (cp[:, :, None] == cp[:, None, :]) & ~np.eye(n, dtype=bool)
    h_w = np.einsum("sij,sij->si", W, tied)
    h_l = np.einsum("sji,sij->si", W, tied)
    h_g = h_w + h_l
    h2h = np.where(h_g > 0, h_w / np.maximum(h_g, 1), 0.5)                     # key 2
    gp = vl.games_per_team[m]
    op = np.where(gp > 0, wins[:, m] / np.maximum(gp, 1), 0.5)                 # key 3
    neg_rating = np.broadcast_to(-vl.lg.team_rating[m], (b, n))                # key 4
    order = np.lexsort((tiebreak[:, m], neg_rating, -op, -h2h, -cp), axis=-1)  # key 5 first
    return m[order]


# ---------------------------------------------------------------- many seasons

def add_batch(counts: Counts, o: BatchOutcome) -> None:
    T = counts.wins_sum.size
    counts.n_sims += o.champion.size
    counts.wins_sum += o.reg_wins.sum(axis=0)
    bc = lambda ids: np.bincount(ids[ids >= 0].ravel(), minlength=T)
    counts.made_ccg += bc(o.finalists)
    counts.conf_champ += bc(o.champions)
    counts.cfp += bc(o.cfp_seeds)
    counts.bye += bc(o.cfp_seeds[:, :BYES])
    counts.title += bc(o.champion)


def run(league: League, n_sims: int, seed: int, rule: str = DEFAULT_RULE, batch: int = 1000,
        stages: dict | None = None) -> Counts:
    """Simulate n_sims seasons in batches (fast mode)."""
    vl = VecLeague(league)
    rng = np.random.default_rng(seed)
    counts = Counts.zeros(league.n_teams)
    done = 0
    while done < n_sims:
        b = min(batch, n_sims - done)
        add_batch(counts, simulate_batch(vl, b, rule, rng=rng, stages=stages))
        done += b
    return counts


# ---------------------------------------------------------------- output

COLUMNS = [("mean_wins", "wins_sum"), ("p_ccg", "made_ccg"), ("p_conf", "conf_champ"),
           ("p_cfp", "cfp"), ("p_bye", "bye"), ("p_title", "title")]


def odds_rows(league: League, counts: Counts) -> list[dict]:
    """One row per FBS team: odds and their standard errors, sorted by CFP odds."""
    n = counts.n_sims
    rows = []
    for t in range(league.n_fbs):
        c = league.team_conf[t]
        row = {"team": league.names[t], "conference": league.conf_names[c],
               "rating": round(float(league.team_rating[t]), 2)}
        for name, field in COLUMNS:
            v = getattr(counts, field)[t] / n
            row[name] = v
            if name != "mean_wins":
                row[name + "_se"] = float(np.sqrt(v * (1 - v) / n))
        rows.append(row)
    return sorted(rows, key=lambda r: (-r["p_cfp"], -r["p_title"], r["team"]))


def write_csv(rows, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate a season many times (NumPy baseline).")
    ap.add_argument("--snapshot", required=True, help="snapshot folder")
    ap.add_argument("--sims", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1000, help="seasons per NumPy batch")
    ap.add_argument("--rule", choices=RULES, default=DEFAULT_RULE, help="committee ranking stand-in")
    ap.add_argument("--top", type=int, default=25, help="rows to print")
    ap.add_argument("--out", help="write all FBS teams to this CSV")
    args = ap.parse_args()

    snap = load_snapshot(args.snapshot)
    league = League.from_snapshot(snap)
    t0 = time.perf_counter()
    counts = run(league, args.sims, args.seed, args.rule, args.batch)
    dt = time.perf_counter() - t0
    rows = odds_rows(league, counts)

    print(f"{snap.meta['label']}")
    print(f"{snap.meta['year']} season, as of week {snap.meta['as_of_week']}, rule={args.rule}, "
          f"{args.sims:,} seasons, seed {args.seed}: {dt:.1f} s ({args.sims / dt:,.0f} seasons/s)\n")
    print(f"{'team':20s}{'conf':>18s}{'wins':>6s}{'CCG':>7s}{'conf':>7s}{'CFP':>7s}{'bye':>7s}{'title':>7s}")
    for r in rows[: args.top]:
        print(f"{r['team']:20s}{r['conference']:>18s}{r['mean_wins']:6.1f}{r['p_ccg']:7.1%}"
              f"{r['p_conf']:7.1%}{r['p_cfp']:7.1%}{r['p_bye']:7.1%}{r['p_title']:7.1%}")
    if args.out:
        write_csv(rows, args.out)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
