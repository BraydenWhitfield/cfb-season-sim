"""Vectorized game model vs the one-game-at-a-time reference (cfbsim.game).

1. Exact: given the same draw list, both must give identical scores.
2. Statistical: in fast mode (overtime draws generated lazily) the
   distributions must match the reference.
"""

from pathlib import Path

import numpy as np
import pytest

from cfbsim.data.load import load_snapshot
from cfbsim.game import DrawLayout, GameParams, Team, simulate_game
from cfbsim.vgame import TeamArrays, simulate_games

P = GameParams()
L = DrawLayout.of(P)
SNAP = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "2025_E_w00"


def random_league(rng, n_teams=40):
    """Teams from far below to far above average, so the floor on expected
    points and lopsided games are exercised."""
    rel = rng.uniform(-45, 45, n_teams)
    off = P.avg_off + rel / 2 + rng.normal(0, 4, n_teams)
    dfn = P.avg_def - rel / 2 + rng.normal(0, 4, n_teams)
    st = rng.normal(0, 1, n_teams)
    return TeamArrays(off, dfn, st)


def scalar(teams, home, away, neutral, draws, params=P):
    out = []
    for i in range(len(home)):
        t_h = Team(teams.off[home[i]], teams.defense[home[i]], teams.st[home[i]])
        t_a = Team(teams.off[away[i]], teams.defense[away[i]], teams.st[away[i]])
        r = simulate_game(t_h, t_a, neutral=bool(neutral[i]), params=params, draws=draws[i])
        out.append((r.home_pts, r.away_pts, r.ot_rounds))
    return np.array(out)


def vector(teams, home, away, neutral, draws, params=P):
    r = simulate_games(home, away, neutral, teams, params, draws=draws)
    return np.column_stack([r.home_pts, r.away_pts, r.ot_rounds])


# ---------------------------------------------------------------- exact

def test_identical_to_reference_on_random_matchups():
    rng = np.random.default_rng(1)
    teams = random_league(rng)
    m = 20_000
    home = rng.integers(0, 40, m)
    away = (home + rng.integers(1, 40, m)) % 40
    neutral = rng.random(m) < 0.2
    draws = rng.random((m, L.size))
    np.testing.assert_array_equal(vector(teams, home, away, neutral, draws),
                                  scalar(teams, home, away, neutral, draws))


def test_identical_on_even_matchups_with_lots_of_overtime():
    rng = np.random.default_rng(2)
    teams = TeamArrays(np.full(2, P.avg_off), np.full(2, P.avg_def), np.zeros(2))
    m = 20_000
    home, away, neutral = np.zeros(m, int), np.ones(m, int), rng.random(m) < 0.5
    draws = rng.random((m, L.size))
    v = vector(teams, home, away, neutral, draws)
    np.testing.assert_array_equal(v, scalar(teams, home, away, neutral, draws))
    assert (v[:, 2] >= 3).sum() > 50  # two-point rounds were exercised


def test_identical_when_trailing_by_three_on_final_possession():
    """Hand-made draws: home has the ball last trailing 0-3; draw 0.5 is a
    field goal only because of the end-of-game rule."""
    teams = TeamArrays(np.full(2, P.avg_off), np.full(2, P.avg_def), np.zeros(2))
    d = np.full((1, L.size), 0.99)       # every possession: no score
    d[0, L.n] = 0.0                      # 11 possessions
    d[0, L.away] = 0.30                  # away: one FG (P(TD) ~ 0.258, P(FG) ~ 0.095)
    d[0, L.last] = 0.2                   # home has the final possession
    d[0, L.home + 10] = 0.5              # home's final possession: FG only via the rule
    d[0, L.ot:L.coin] = 0.99             # overtime: nobody scores ...
    d[0, L.coin] = 0.7                   # ... coin flip goes to away
    v = vector(teams, [0], [1], [True], d)
    np.testing.assert_array_equal(v, scalar(teams, [0], [1], [True], d))
    assert v[0].tolist() == [3 + 0, 3 + 2, P.max_ot_rounds]  # tied 3-3, 20 empty OT rounds, coin


def test_identical_on_2025_schedule():
    if not SNAP.exists():
        pytest.skip("snapshot not built")
    s = load_snapshot(SNAP)
    params = GameParams.from_meta(s.meta)
    teams = TeamArrays.from_snapshot(s)
    reps = 5
    home, away = np.tile(s.game_home, reps), np.tile(s.game_away, reps)
    neutral = np.tile(s.game_neutral, reps)
    draws = np.random.default_rng(3).random((home.size, L.size))
    np.testing.assert_array_equal(vector(teams, home, away, neutral, draws, params),
                                  scalar(teams, home, away, neutral, draws, params))


# ---------------------------------------------------------------- shapes, determinism

def test_broadcasts_sims_by_games():
    rng = np.random.default_rng(4)
    teams = random_league(rng)
    home, away = np.arange(0, 10), np.arange(10, 20)
    r = simulate_games(np.broadcast_to(home, (7, 10)), away, np.zeros(10, bool), teams, P, rng=rng)
    assert r.home_pts.shape == (7, 10) and r.ot_rounds.shape == (7, 10)
    assert r.home_pts.dtype == np.int32


def test_same_seed_same_result():
    teams = random_league(np.random.default_rng(5))
    home, away = np.arange(0, 20), np.arange(20, 40)
    a = simulate_games(home, away, False, teams, P, rng=np.random.default_rng(9))
    b = simulate_games(home, away, False, teams, P, rng=np.random.default_rng(9))
    np.testing.assert_array_equal(a.home_pts, b.home_pts)
    np.testing.assert_array_equal(a.away_pts, b.away_pts)


def test_games_never_tied():
    teams = TeamArrays(np.full(2, P.avg_off), np.full(2, P.avg_def), np.zeros(2))
    r = simulate_games(np.zeros(100_000, int), 1, False, teams, P, rng=np.random.default_rng(6))
    assert (r.home_pts != r.away_pts).all()


# ---------------------------------------------------------------- statistical (fast mode)

@pytest.mark.parametrize("gap,neutral", [(0, True), (0, False), (14, True)])
def test_fast_mode_matches_reference_distribution(gap, neutral):
    teams = TeamArrays(np.array([P.avg_off + gap / 4, P.avg_off - gap / 4]),
                       np.array([P.avg_def - gap / 4, P.avg_def + gap / 4]), np.zeros(2))
    m = 60_000
    fast = simulate_games(np.zeros(m, int), 1, neutral, teams, P, rng=np.random.default_rng(7))
    ref_draws = np.random.default_rng(8).random((m, L.size))
    ref = simulate_games(np.zeros(m, int), 1, neutral, teams, P, draws=ref_draws)  # = reference
    fm, rm = fast.home_pts - fast.away_pts, ref.home_pts - ref.away_pts
    se = 15 * np.sqrt(2 / m)
    assert fm.mean() == pytest.approx(rm.mean(), abs=5 * se)
    assert fm.std() == pytest.approx(rm.std(), rel=0.03)
    p_f, p_r = (fm > 0).mean(), (rm > 0).mean()
    assert p_f == pytest.approx(p_r, abs=5 * np.sqrt(0.25 * 2 / m))
    o_f, o_r = (fast.ot_rounds > 0).mean(), (ref.ot_rounds > 0).mean()
    assert o_f == pytest.approx(o_r, abs=5 * np.sqrt(0.06 * 2 / m))
