"""Reference season simulator: one season at a time, plain Python loops.

Implements docs/season_rules.md. Written for clarity, not speed: it is the
oracle the vectorized NumPy version (and later C++ / CUDA) must match exactly
when given the same random numbers (SeasonDraws).

Pipeline for one season:
    regular season -> records -> conference standings -> title games
    -> committee ranking -> CFP field and seeds -> playoff -> champion
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np

from cfbsim.game import DrawLayout, GameParams, Team, simulate_game

FIELD_SIZE = 12
AUTO_BIDS = 5
BYES = 4
MIN_CHAMPION_MEMBERS = 4   # conferences smaller than this crown no champion
BENCH_RANK = 12            # SOR benchmark: the 12th-best FBS rating
SOR_SD = 15.0              # margin noise SD used for benchmark win probabilities
RULES = ("sor", "losses")
DEFAULT_RULE = "sor"       # chosen on 2024, reported on 2025: docs/cfp_validation.md

FIRST_ROUND = [(5, 12), (6, 11), (7, 10), (8, 9)]  # seeds (home = better seed)
QF_VS_FIRST_ROUND = [3, 2, 1, 0]   # seed 1 meets winner of 8v9 (game 3), ...
SEMIFINALS = [(0, 3), (1, 2)]      # quarterfinal indices: 1-bracket v 4-bracket, 2 v 3
N_PLAYOFF_GAMES = 11

# play(home, away, neutral, draw_list) -> (home_pts, away_pts)
PlayFn = Callable[[int, int, bool, np.ndarray], tuple[int, int]]


def phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------- league

@dataclass(frozen=True)
class League:
    """Everything about a season that doesn't change between simulations."""
    names: list[str]
    n_fbs: int
    team_conf: np.ndarray        # int, -1 for non-FBS
    team_rating: np.ndarray      # float, SP+ overall (snapshot)
    teams: list[Team]            # ratings in the form the game model takes
    conf_names: list[str]
    conf_crowns: np.ndarray      # bool: crowns a champion
    conf_has_ccg: np.ndarray     # bool
    conf_ccg_neutral: np.ndarray # bool
    # counted games only (week <= selection week)
    game_home: np.ndarray
    game_away: np.ndarray
    game_neutral: np.ndarray
    game_conf: np.ndarray
    game_played: np.ndarray
    game_home_pts: np.ndarray
    game_away_pts: np.ndarray
    selection_week: int
    bench_rating: float
    bench_p: np.ndarray          # (n_teams, 3): P(benchmark beats team) by benchmark site -1/0/+1
    bench_exp_reg: np.ndarray    # (n_teams,): benchmark's expected wins vs each team's schedule
    params: GameParams

    @property
    def n_teams(self) -> int:
        return len(self.names)

    @property
    def n_games(self) -> int:
        return len(self.game_home)

    @property
    def n_conf(self) -> int:
        return len(self.conf_names)

    @classmethod
    def from_snapshot(cls, snap, params: GameParams | None = None) -> "League":
        params = params or GameParams.from_meta(snap.meta)
        has = snap.conf_has_ccg
        sel = int(snap.conf_ccg_week[has].max()) if has.any() else int(snap.meta["last_regular_week"])
        keep = snap.game_week <= sel
        rating = snap.team_rating
        ranked = np.sort(rating[: snap.n_fbs])[::-1]
        bench = float(ranked[min(BENCH_RANK, len(ranked)) - 1])  # tiny test leagues: weakest
        hfa = params.home_field
        bench_p = np.array([[phi((bench - r + s * hfa) / SOR_SD) for s in (-1, 0, 1)]
                            for r in rating])
        home, away, neutral = snap.game_home[keep], snap.game_away[keep], snap.game_neutral[keep]
        exp = np.zeros(snap.n_teams)
        for h, a, n in zip(home, away, neutral):
            site = 0 if n else 1
            exp[h] += bench_p[a, site + 1]   # benchmark in h's place, at h's site
            exp[a] += bench_p[h, 1 - site]   # benchmark in a's place
        return cls(
            names=list(snap.team_name), n_fbs=snap.n_fbs, team_conf=snap.team_conf,
            team_rating=rating,
            teams=[Team(snap.team_off[i], snap.team_def[i], snap.team_st[i])
                   for i in range(snap.n_teams)],
            conf_names=list(snap.conf_name),
            conf_crowns=snap.conf_is_conference & (snap.conf_n_teams >= MIN_CHAMPION_MEMBERS),
            conf_has_ccg=snap.conf_has_ccg, conf_ccg_neutral=snap.conf_ccg_neutral,
            game_home=home, game_away=away, game_neutral=neutral,
            game_conf=snap.game_conf[keep], game_played=snap.game_played[keep],
            game_home_pts=snap.game_home_pts[keep], game_away_pts=snap.game_away_pts[keep],
            selection_week=sel, bench_rating=bench, bench_p=bench_p, bench_exp_reg=exp,
            params=params,
        )


# ---------------------------------------------------------------- random numbers

@dataclass(frozen=True)
class SeasonDraws:
    """All random numbers for one season (docs/season_rules.md section 6)."""
    games: np.ndarray     # (n_games, 73)
    ccg: np.ndarray       # (n_conf, 73)
    playoff: np.ndarray   # (11, 73)
    tiebreak: np.ndarray  # (n_teams,)

    @classmethod
    def from_rng(cls, rng: np.random.Generator, league: League) -> "SeasonDraws":
        k = DrawLayout.of(league.params).size
        return cls(rng.random((league.n_games, k)), rng.random((league.n_conf, k)),
                   rng.random((N_PLAYOFF_GAMES, k)), rng.random(league.n_teams))


def game_player(league: League) -> PlayFn:
    def play(home, away, neutral, draws):
        r = simulate_game(league.teams[home], league.teams[away], neutral=neutral,
                          params=league.params, draws=draws)
        return r.home_pts, r.away_pts
    return play


# ---------------------------------------------------------------- 1-2. regular season

@dataclass
class Records:
    wins: np.ndarray        # regular season (counted games)
    losses: np.ndarray
    conf_wins: np.ndarray
    conf_games: np.ndarray
    h2h: dict               # (winner, loser) -> number of conference-game wins


def regular_season(league: League, draws: SeasonDraws, play: PlayFn):
    home_pts = league.game_home_pts.astype(np.int64).copy()
    away_pts = league.game_away_pts.astype(np.int64).copy()
    for g in range(league.n_games):
        if not league.game_played[g]:
            home_pts[g], away_pts[g] = play(int(league.game_home[g]), int(league.game_away[g]),
                                            bool(league.game_neutral[g]), draws.games[g])
    return home_pts, away_pts


def compute_records(league: League, home_pts, away_pts) -> Records:
    n = league.n_teams
    rec = Records(np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), {})
    for g in range(league.n_games):
        h, a = int(league.game_home[g]), int(league.game_away[g])
        w, l = (h, a) if home_pts[g] > away_pts[g] else (a, h)
        rec.wins[w] += 1
        rec.losses[l] += 1
        if league.game_conf[g]:
            rec.conf_wins[w] += 1
            rec.conf_games[h] += 1
            rec.conf_games[a] += 1
            rec.h2h[(w, l)] = rec.h2h.get((w, l), 0) + 1
    return rec


# ---------------------------------------------------------------- 3. standings

def _pct(w: int, g: int) -> Fraction:
    return Fraction(int(w), int(g)) if g else Fraction(1, 2)


def conference_standings(league: League, rec: Records, conf: int, tiebreak) -> list[int]:
    """Member team ids, best first (docs/season_rules.md section 2)."""
    members = [t for t in range(league.n_fbs) if league.team_conf[t] == conf]
    cp = {t: _pct(rec.conf_wins[t], rec.conf_games[t]) for t in members}
    h2h = {}
    for t in members:
        tied = [o for o in members if o != t and cp[o] == cp[t]]
        w = sum(rec.h2h.get((t, o), 0) for o in tied)
        l = sum(rec.h2h.get((o, t), 0) for o in tied)
        h2h[t] = _pct(w, w + l)
    op = {t: _pct(rec.wins[t], rec.wins[t] + rec.losses[t]) for t in members}
    return sorted(members, key=lambda t: (-cp[t], -h2h[t], -op[t],
                                          -league.team_rating[t], tiebreak[t]))


# ---------------------------------------------------------------- 4. champions

@dataclass
class TitleGames:
    finalists: np.ndarray   # (n_conf, 2): #1 and #2 seeds, -1 if no title game
    champions: np.ndarray   # (n_conf,): -1 if the conference crowns none
    winner: np.ndarray      # (n_conf,): title game winner, -1 if none
    loser: np.ndarray
    host_is_seed1: np.ndarray  # (n_conf,) bool: game at #1's stadium (not neutral)


def title_games(league: League, standings: dict, draws: SeasonDraws, play: PlayFn) -> TitleGames:
    c = league.n_conf
    tg = TitleGames(np.full((c, 2), -1), np.full(c, -1), np.full(c, -1), np.full(c, -1),
                    np.zeros(c, bool))
    for conf in range(c):
        if not league.conf_crowns[conf]:
            continue
        order = standings[conf]
        if league.conf_has_ccg[conf]:
            s1, s2 = order[0], order[1]
            neutral = bool(league.conf_ccg_neutral[conf])
            hp, ap = play(s1, s2, neutral, draws.ccg[conf])
            w, l = (s1, s2) if hp > ap else (s2, s1)
            tg.finalists[conf] = (s1, s2)
            tg.winner[conf], tg.loser[conf] = w, l
            tg.host_is_seed1[conf] = not neutral
            tg.champions[conf] = w
        else:
            tg.champions[conf] = order[0]
    return tg


# ---------------------------------------------------------------- 5. committee ranking

def committee_ranking(league: League, rec: Records, tg: TitleGames, tiebreak,
                      rule: str = DEFAULT_RULE) -> list[int]:
    """All FBS team ids, best first (docs/season_rules.md section 4)."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    wins = rec.wins.copy()
    losses = rec.losses.copy()
    ccg_p = np.zeros(league.n_teams)  # benchmark's win probability in the title game
    for conf in range(league.n_conf):
        if tg.winner[conf] < 0:
            continue
        s1, s2 = tg.finalists[conf]
        site1 = 2 if tg.host_is_seed1[conf] else 1   # bench_p column for seed 1's site
        site2 = 0 if tg.host_is_seed1[conf] else 1
        ccg_p[s1] = league.bench_p[s2, site1]
        ccg_p[s2] = league.bench_p[s1, site2]
        wins[tg.winner[conf]] += 1
        losses[tg.loser[conf]] += 1
    fbs = range(league.n_fbs)
    if rule == "sor":
        sor = {t: wins[t] - league.bench_exp_reg[t] - ccg_p[t] for t in fbs}
        key = lambda t: (-sor[t], -league.team_rating[t], tiebreak[t])
    else:
        key = lambda t: (losses[t], -league.team_rating[t], tiebreak[t])
    return sorted(fbs, key=key)


# ---------------------------------------------------------------- 6. field

def select_cfp(ranking: list[int], champions) -> list[int]:
    """12 team ids in seed order: 5 best-ranked champions + 7 best others."""
    champs = {int(t) for t in champions if t >= 0}
    auto = [t for t in ranking if t in champs][:AUTO_BIDS]
    at_large = [t for t in ranking if t not in auto][: FIELD_SIZE - len(auto)]
    field = set(auto) | set(at_large)
    return [t for t in ranking if t in field]


# ---------------------------------------------------------------- 7. playoff

def playoff(seeds: list[int], draws: SeasonDraws, play: PlayFn) -> int:
    """National champion's team id (docs/season_rules.md section 5)."""
    def game(slot, seed_a, seed_b, neutral):
        hi, lo = min(seed_a, seed_b), max(seed_a, seed_b)   # better seed is "home"
        hp, ap = play(seeds[hi - 1], seeds[lo - 1], neutral, draws.playoff[slot])
        return hi if hp > ap else lo

    fr = [game(i, a, b, neutral=False) for i, (a, b) in enumerate(FIRST_ROUND)]
    qf = [game(4 + i, i + 1, fr[QF_VS_FIRST_ROUND[i]], neutral=True) for i in range(4)]
    sf = [game(8 + k, qf[x], qf[y], neutral=True) for k, (x, y) in enumerate(SEMIFINALS)]
    return seeds[game(10, sf[0], sf[1], neutral=True) - 1]


# ---------------------------------------------------------------- season

@dataclass
class SeasonOutcome:
    reg_wins: np.ndarray     # (n_teams,)
    finalists: np.ndarray    # (n_conf, 2)
    champions: np.ndarray    # (n_conf,)
    cfp_seeds: np.ndarray    # (12,)
    champion: int


def simulate_season(league: League, draws: SeasonDraws, rule: str = DEFAULT_RULE,
                    play: PlayFn | None = None) -> SeasonOutcome:
    play = play or game_player(league)
    home_pts, away_pts = regular_season(league, draws, play)
    rec = compute_records(league, home_pts, away_pts)
    standings = {c: conference_standings(league, rec, c, draws.tiebreak)
                 for c in range(league.n_conf) if league.conf_crowns[c]}
    tg = title_games(league, standings, draws, play)
    ranking = committee_ranking(league, rec, tg, draws.tiebreak, rule)
    seeds = select_cfp(ranking, tg.champions)
    champion = playoff(seeds, draws, play)
    return SeasonOutcome(rec.wins, tg.finalists, tg.champions, np.array(seeds), champion)


# ---------------------------------------------------------------- many seasons

@dataclass
class Counts:
    """Per-team tallies over n_sims seasons (docs/season_rules.md section 7)."""
    n_sims: int
    wins_sum: np.ndarray
    made_ccg: np.ndarray
    conf_champ: np.ndarray
    cfp: np.ndarray
    bye: np.ndarray
    title: np.ndarray

    @classmethod
    def zeros(cls, n_teams: int) -> "Counts":
        z = lambda: np.zeros(n_teams, dtype=np.int64)
        return cls(0, z(), z(), z(), z(), z(), z())

    def add(self, o: SeasonOutcome) -> None:
        self.n_sims += 1
        self.wins_sum += o.reg_wins
        for t in o.finalists[o.finalists >= 0]:
            self.made_ccg[t] += 1
        for t in o.champions[o.champions >= 0]:
            self.conf_champ[t] += 1
        self.cfp[o.cfp_seeds] += 1
        self.bye[o.cfp_seeds[:BYES]] += 1
        self.title[o.champion] += 1


def run_reference(league: League, n_sims: int, seed: int, rule: str = DEFAULT_RULE) -> Counts:
    rng = np.random.default_rng(seed)
    counts = Counts.zeros(league.n_teams)
    play = game_player(league)
    for _ in range(n_sims):
        counts.add(simulate_season(league, SeasonDraws.from_rng(rng, league), rule, play))
    return counts
