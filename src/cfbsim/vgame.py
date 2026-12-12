"""Vectorized game model: many games at once with NumPy.

Same model as cfbsim.game (read that module for what each step means). Here
each step works on whole arrays of games, e.g. every game of the season for
thousands of simulated seasons at once, instead of one game at a time.

Two ways to get random numbers:
  * rng given: regulation draws are generated in one block; overtime draws
    are generated only for the (few) tied games. Fast; statistically the same
    as cfbsim.game.
  * draws given: a full (n_games, DrawLayout.size) array, laid out exactly as
    in cfbsim.game. Results are then bit-identical to calling
    cfbsim.game.simulate_game on each row. Used to verify this module (and,
    later, the C++ and CUDA versions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cfbsim.game import DrawLayout, GameParams


@dataclass(frozen=True)
class TeamArrays:
    """Ratings for all teams, indexed by team id."""
    off: np.ndarray
    defense: np.ndarray
    st: np.ndarray

    @classmethod
    def from_snapshot(cls, snap) -> "TeamArrays":
        return cls(snap.team_off, snap.team_def, snap.team_st)


@dataclass
class GameResults:
    home_pts: np.ndarray   # int32, same shape as the inputs
    away_pts: np.ndarray
    ot_rounds: np.ndarray  # int32, 0 = decided in regulation


def simulate_games(home, away, neutral, teams: TeamArrays, params: GameParams,
                   rng: np.random.Generator | None = None,
                   draws: np.ndarray | None = None, shape: tuple | None = None) -> GameResults:
    """Simulate games given arrays of home ids, away ids and neutral flags,
    broadcast together (and to `shape`, if given), e.g. (n_sims, n_games).

    Pass un-broadcast inputs with `shape` when the same matchups repeat across
    seasons: expected points and probabilities are then computed once per
    distinct matchup instead of once per game per season."""
    home, away = np.asarray(home), np.asarray(away)
    neutral = np.asarray(neutral, dtype=bool)
    shape = np.broadcast_shapes(home.shape, away.shape, neutral.shape, *([shape] if shape else []))
    m = int(np.prod(shape))
    L = DrawLayout.of(params)
    P = params.poss_max
    if draws is not None:
        draws = np.asarray(draws, dtype=np.float64).reshape(m, L.size)
        reg = draws[:, : L.ot]
        dt = np.float64            # verification mode: exact, same floats as game.py
    else:
        dt = np.float32            # fast mode: 32-bit draws and thresholds
        reg = rng.random((m, L.ot), dtype=dt)  # possession count, possessions, who is last

    def full(x):                   # broadcast a per-matchup array to one value per game
        return np.broadcast_to(x, shape).ravel()

    # Step 1: expected points (same operation order as game.py, so floats match).
    hf = np.where(neutral, 0.0, params.home_field / 2)
    exp_h = teams.off[home] + (teams.defense[away] - params.avg_def) + teams.st[home] + hf
    exp_a = teams.off[away] + (teams.defense[home] - params.avg_def) + teams.st[away] - hf

    # Step 2: per-possession probabilities, and the thresholds draws are compared with.
    td_h, fg_h = _possession_probs(exp_h, params)
    td_a, fg_a = _possession_probs(exp_a, params)
    thr_td_h, thr_sc_h = full(td_h.astype(dt)), full((td_h + fg_h).astype(dt))
    thr_td_a, thr_sc_a = full(td_a.astype(dt)), full((td_a + fg_a).astype(dt))

    # Step 3: regulation.
    n = params.poss_min + (reg[:, L.n] * (params.poss_max - params.poss_min + 1)).astype(np.int64)
    home_last = reg[:, L.last] < 0.5

    # Possessions before the final one: index < n, minus the last one for
    # the team that has the ball at the end.
    k = np.arange(P)
    valid_h = k < (n - home_last)[:, None]
    valid_a = k < (n - ~home_last)[:, None]
    home_pts = _score(reg[:, L.home:L.home + P], thr_td_h, thr_sc_h, valid_h)
    away_pts = _score(reg[:, L.away:L.away + P], thr_td_a, thr_sc_a, valid_a)

    # Final possession (index n-1 of whoever has the ball last).
    u_last = reg[np.arange(m), np.where(home_last, L.home, L.away) + n - 1]
    p_td = np.where(home_last, full(td_h), full(td_a))
    p_fg = np.where(home_last, full(fg_h), full(fg_a))
    deficit = np.where(home_last, away_pts - home_pts, home_pts - away_pts)
    p_fg = np.where(deficit == 3, np.maximum(p_fg, np.minimum(params.late_fg_prob, 1.0 - p_td)), p_fg)
    last_pts = np.where(u_last < p_td, 7, np.where(u_last < p_td + p_fg, 3, 0)).astype(np.int32)
    home_pts += np.where(home_last, last_pts, 0)
    away_pts += np.where(home_last, 0, last_pts)

    # Step 4: overtime, only for tied games; the active set shrinks each round.
    ot_rounds = np.zeros(m, dtype=np.int32)
    active = np.flatnonzero(home_pts == away_pts)
    s_h = full(np.maximum(exp_h, params.min_expected) / params.avg_off)
    s_a = full(np.maximum(exp_a, params.min_expected) / params.avg_off)
    r = 0
    while active.size and r < params.max_ot_rounds:
        if draws is not None:
            u = draws[active, L.ot + 2 * r: L.ot + 2 * r + 2]
        else:
            u = rng.random((active.size, 2))
        r += 1
        if r <= 2:
            home_pts[active] += _ot_possession(u[:, 0], s_h[active], params)
            away_pts[active] += _ot_possession(u[:, 1], s_a[active], params)
        else:
            home_pts[active] += _two_point_try(u[:, 0], s_h[active], params)
            away_pts[active] += _two_point_try(u[:, 1], s_a[active], params)
        ot_rounds[active] = r
        active = active[home_pts[active] == away_pts[active]]
    if active.size:  # still tied after max_ot_rounds: coin flip
        coin = draws[active, L.coin] if draws is not None else rng.random(active.size)
        home_pts[active] += np.where(coin < 0.5, 2, 0).astype(np.int32)
        away_pts[active] += np.where(coin < 0.5, 0, 2).astype(np.int32)

    return GameResults(home_pts.reshape(shape), away_pts.reshape(shape), ot_rounds.reshape(shape))


def _possession_probs(exp_pts, params):
    r = params.fg_per_td
    max_pts = params.max_score_prob / (1 + r) * (7 + 3 * r) * params.mean_poss
    e = np.minimum(np.maximum(exp_pts, params.min_expected), max_pts) / params.mean_poss
    p_td = e / (7 + 3 * r)
    return p_td, r * p_td


def _score(u, thr_td, thr_score, valid):
    """Points from possessions where `valid` is True (one row per game).
    thr_td = P(TD); thr_score = P(TD) + P(FG)."""
    tds = ((u < thr_td[:, None]) & valid).sum(axis=1, dtype=np.int16)
    scores = ((u < thr_score[:, None]) & valid).sum(axis=1, dtype=np.int16)
    return (7 * tds.astype(np.int32) + 3 * (scores - tds))


def _ot_possession(u, strength, params):
    p_td = np.minimum(np.maximum(params.ot_td_avg * strength, 0.10), 0.85)
    p_fg = (1 - p_td) * params.ot_fg_share
    return np.where(u < p_td, 7, np.where(u < p_td + p_fg, 3, 0)).astype(np.int32)


def _two_point_try(u, strength, params):
    p = np.minimum(np.maximum(params.two_pt_avg * strength, 0.10), 0.85)
    return np.where(u < p, 2, 0).astype(np.int32)
