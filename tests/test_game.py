"""Game model tests: unit checks of each step, then calibration checks.

Calibration targets come from real 2025 FBS-vs-FBS games (753 games; see
docs/game_model.md and tools/calibrate_game.py): 26.3 points per team, actual
margin minus betting spread has SD 15.1, and 5.4% of games went to overtime.
Tolerances are several standard errors wide, so the tests are stable for the
fixed seeds used here.
"""

from pathlib import Path

import numpy as np
import pytest

from cfbsim.data.load import load_snapshot
from cfbsim.game import (GameParams, Team, expected_points, final_possession,
                         matchup_expected_points, possession_probs, score_possessions,
                         simulate_game)

P = GameParams()
AVG = Team(P.avg_off, P.avg_def, 0.0)
SNAP = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "2025_E_w00"


def team_with_rating(rel: float) -> Team:
    """A team `rel` points better than average, split evenly off/def."""
    return Team(P.avg_off + rel / 2, P.avg_def - rel / 2, 0.0)


def many(home, away, n, seed, neutral=True, params=P):
    rng = np.random.default_rng(seed)
    r = [simulate_game(home, away, rng, neutral, params) for _ in range(n)]
    h = np.array([x.home_pts for x in r])
    a = np.array([x.away_pts for x in r])
    ot = np.array([x.ot_rounds for x in r])
    return h, a, ot


# ---------------------------------------------------------------- unit

def test_expected_points_gap_equals_rating_gap():
    a, b = Team(35, 20, 1.0), Team(25, 30, -0.5)
    gap = (a.off - a.defense + a.st) - (b.off - b.defense + b.st)
    assert expected_points(a, b, P) - expected_points(b, a, P) == pytest.approx(gap)
    assert expected_points(AVG, AVG, P) == pytest.approx(P.avg_off)


def test_home_field_split_evenly():
    h, a = matchup_expected_points(AVG, AVG, neutral=False, params=P)
    assert h - a == pytest.approx(P.home_field)
    assert matchup_expected_points(AVG, AVG, neutral=True, params=P) == (P.avg_off, P.avg_off)


@pytest.mark.parametrize("pts", [10.0, 27.0, 45.0])
def test_possession_probs_reproduce_expected_points(pts):
    p_td, p_fg = possession_probs(pts, P)
    assert (7 * p_td + 3 * p_fg) * P.mean_poss == pytest.approx(pts)
    assert p_fg == pytest.approx(P.fg_per_td * p_td)


def test_possession_probs_are_clipped():
    lo = possession_probs(-50.0, P)
    hi = possession_probs(500.0, P)
    assert (7 * lo[0] + 3 * lo[1]) * P.mean_poss == pytest.approx(P.min_expected)
    assert sum(hi) == pytest.approx(P.max_score_prob)


def test_score_possessions():
    u = np.array([0.05, 0.25, 0.31, 0.95, 0.10])  # TD, FG, no score, no score, TD
    assert score_possessions(u, p_td=0.2, p_fg=0.1) == 7 + 3 + 7


def test_final_possession_trailing_by_3_plays_for_field_goal():
    p_td, p_fg = 0.25, 0.10
    # u between p_td + p_fg and p_td + late_fg_prob: a FG only when trailing by 3
    u = 0.5
    assert final_possession(u, p_td, p_fg, deficit=3, params=P) == 3
    for deficit in (-7, -3, 0, 1, 2, 4, 7):
        assert final_possession(u, p_td, p_fg, deficit, P) == 0
    # TD chance unchanged
    assert final_possession(0.2, p_td, p_fg, deficit=3, params=P) == 7
    assert final_possession(0.26, p_td, p_fg, deficit=3, params=P) == 3


def test_final_possession_fg_boost_is_capped_at_one_minus_td():
    # late_fg_prob 0.9 with P(TD) 0.5: P(FG) is capped at 0.5, so TD 50% / FG 50%
    params = GameParams(late_fg_prob=0.9)
    assert final_possession(0.49, 0.5, 0.1, deficit=3, params=params) == 7  # TD odds unchanged
    assert final_possession(0.999, 0.5, 0.1, deficit=3, params=params) == 3
    # with the default 0.6 and P(TD) 0.25, a quarter of draws still score nothing
    assert final_possession(0.86, 0.25, 0.1, deficit=3, params=P) == 0


def test_endgame_logic_raises_overtime_rate():
    no_endgame = GameParams(late_fg_prob=0.0)  # plain possession model
    _, _, ot_plain = many(AVG, AVG, 30_000, seed=60, params=no_endgame)
    _, _, ot_end = many(AVG, AVG, 30_000, seed=61)
    assert (ot_end > 0).mean() > (ot_plain > 0).mean() + 0.01


# ---------------------------------------------------------------- behaviour

def test_same_seed_same_result_and_different_seed_differs():
    a, b = team_with_rating(5), team_with_rating(-3)
    run = lambda seed: [simulate_game(a, b, rng, False) for rng in [np.random.default_rng(seed)]
                        for _ in range(200)]
    assert run(123) == run(123)
    assert run(123) != run(124)


def test_games_never_end_tied_and_ot_margins_are_legal():
    h, a, ot = many(AVG, AVG, 20_000, seed=1)
    margin = np.abs(h - a)
    assert (margin > 0).all()
    assert set(margin[(ot == 1) | (ot == 2)]) <= {3, 4, 7}  # 7-0, 3-0, 7-3
    assert set(margin[ot >= 3]) <= {2}                     # two-point rounds / coin flip


# ---------------------------------------------------------------- calibration

def test_average_matchup_scores_about_28():
    h, a, _ = many(AVG, AVG, 20_000, seed=2)
    assert 26.0 <= np.r_[h, a].mean() <= 30.0


@pytest.mark.parametrize("gap", [0, 7, 14, 21, 28])
def test_mean_margin_tracks_rating_gap(gap):
    h, a, _ = many(team_with_rating(gap / 2), team_with_rating(-gap / 2), 20_000, seed=3 + gap)
    # SE of the mean margin is about 15 / sqrt(20000) = 0.11 points
    assert (h - a).mean() == pytest.approx(gap, abs=0.5)


def test_bigger_gap_means_higher_win_probability():
    wins = [(lambda h, a, _: (h > a).mean())(*many(team_with_rating(g / 2), team_with_rating(-g / 2),
                                                    10_000, seed=10 + g))
            for g in (0, 7, 14, 21)]
    assert wins[0] == pytest.approx(0.5, abs=0.02)
    assert all(x < y for x, y in zip(wins, wins[1:]))


def test_home_field_edge():
    hn, an, _ = many(AVG, AVG, 30_000, seed=20, neutral=True)
    hh, ah, _ = many(AVG, AVG, 30_000, seed=21, neutral=False)
    assert ((hh - ah).mean() - (hn - an).mean()) == pytest.approx(P.home_field, abs=0.5)
    assert 0.55 <= (hh > ah).mean() <= 0.65


def test_margin_noise_matches_betting_market():
    h, a, _ = many(AVG, AVG, 30_000, seed=30)
    assert 13.5 <= (h - a).std() <= 16.5  # real 2025: SD of (margin - spread) = 15.1


def test_close_games_go_to_overtime_more_often():
    _, _, ot_even = many(AVG, AVG, 30_000, seed=40)
    _, _, ot_gap = many(team_with_rating(10.5), team_with_rating(-10.5), 30_000, seed=41)
    assert (ot_gap > 0).mean() < (ot_even > 0).mean()


@pytest.fixture(scope="module")
def schedule_runs():
    """Every 2025 FBS-vs-FBS game simulated 20 times (hindsight ratings,
    which is fine here: this checks the model's mechanics, not a forecast)."""
    if not SNAP.exists():
        pytest.skip("2025_E_w00 snapshot not built")
    s = load_snapshot(SNAP)
    params = GameParams.from_meta(s.meta)
    teams = [Team(s.team_off[i], s.team_def[i], s.team_st[i]) for i in range(s.n_teams)]
    games = np.flatnonzero((s.game_home < s.n_fbs) & (s.game_away < s.n_fbs))
    rng = np.random.default_rng(50)
    exp_margin, margin, pts, ot = [], [], [], []
    for _ in range(20):
        for g in games:
            h, a, neutral = teams[s.game_home[g]], teams[s.game_away[g]], bool(s.game_neutral[g])
            r = simulate_game(h, a, rng, neutral, params)
            eh, ea = matchup_expected_points(h, a, neutral, params)
            exp_margin.append(eh - ea)
            margin.append(r.home_pts - r.away_pts)
            pts += [r.home_pts, r.away_pts]
            ot.append(r.ot_rounds > 0)
    return np.array(exp_margin), np.array(margin), np.array(pts), np.array(ot)


def test_schedule_margin_slope_is_one(schedule_runs):
    exp_margin, margin, _, _ = schedule_runs
    slope = np.polyfit(exp_margin, margin, 1)[0]
    assert slope == pytest.approx(1.0, abs=0.05)


def test_schedule_points_per_team(schedule_runs):
    _, _, pts, _ = schedule_runs
    assert 26.0 <= pts.mean() <= 30.0  # real 2025: 26.3


def test_schedule_overtime_rate(schedule_runs):
    _, _, _, ot = schedule_runs
    # real 2025: 5.4% (41/753), 95% interval about 3.8-7.1%; model about 4.8%
    assert 0.038 <= ot.mean() <= 0.071
