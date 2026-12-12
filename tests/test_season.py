"""Vectorized season pipeline (season.py) vs the reference (season_ref.py).

Verification mode (same SeasonDraws) must match the reference exactly; fast
mode must match statistically and satisfy the per-run invariants."""

import csv
import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cfbsim.data.load import load_snapshot
from cfbsim.season import BatchDraws, VecLeague, add_batch, run, simulate_batch
from cfbsim.season_ref import Counts, League, SeasonDraws, simulate_season

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "snapshots" / "2025_A_w00"


@pytest.fixture(scope="module")
def league():
    if not SNAP.exists():
        pytest.skip("snapshot not built")
    return League.from_snapshot(load_snapshot(SNAP))


def assert_matches_reference(lg, n, seed, rule):
    rng = np.random.default_rng(seed)
    sd = [SeasonDraws.from_rng(rng, lg) for _ in range(n)]
    v = simulate_batch(VecLeague(lg), n, rule, draws=BatchDraws.stack(sd))
    for i, d in enumerate(sd):
        r = simulate_season(lg, d, rule)
        np.testing.assert_array_equal(v.reg_wins[i], r.reg_wins, err_msg=f"season {i} wins")
        np.testing.assert_array_equal(v.finalists[i], r.finalists, err_msg=f"season {i} finalists")
        np.testing.assert_array_equal(v.champions[i], r.champions, err_msg=f"season {i} champions")
        np.testing.assert_array_equal(v.cfp_seeds[i], r.cfp_seeds, err_msg=f"season {i} seeds")
        assert v.champion[i] == r.champion, f"season {i} champion"


# ---------------------------------------------------------------- exact

@pytest.mark.parametrize("rule", ["sor", "losses"])
def test_identical_to_reference_2025(league, rule):
    assert_matches_reference(league, 40, seed=11, rule=rule)


def test_identical_with_games_already_played(league):
    """First 400 games fixed to made-up real results."""
    rng = np.random.default_rng(12)
    k = 400
    played = league.game_played.copy()
    played[:k] = True
    hp, ap = league.game_home_pts.copy(), league.game_away_pts.copy()
    hp[:k] = rng.integers(0, 50, k)
    ap[:k] = np.where(rng.random(k) < 0.5, hp[:k] + 3, np.maximum(hp[:k] - 7, 0))
    lg = dataclasses.replace(league, game_played=played, game_home_pts=hp, game_away_pts=ap)
    assert_matches_reference(lg, 15, seed=13, rule="sor")
    # fixed games never change: every season has the same results for them
    v = simulate_batch(VecLeague(lg), 50, rng=np.random.default_rng(14))
    winners = np.where(hp[:k] > ap[:k], lg.game_home[:k], lg.game_away[:k])
    fixed_wins = np.bincount(winners, minlength=lg.n_teams)
    assert (v.reg_wins >= fixed_wins).all()


def test_identical_when_every_rating_ties(league):
    """All ratings equal: the random-draw tiebreak decides many orderings."""
    lg = dataclasses.replace(league, team_rating=np.zeros(league.n_teams))
    assert_matches_reference(lg, 15, seed=15, rule="sor")
    assert_matches_reference(lg, 15, seed=16, rule="losses")


# ---------------------------------------------------------------- fast mode

@pytest.fixture(scope="module")
def fast_batch(league):
    return simulate_batch(VecLeague(league), 3000, rng=np.random.default_rng(21))


def test_fast_mode_invariants(league, fast_batch):
    o = fast_batch
    crowns = league.conf_crowns
    assert (o.champions[:, ~crowns] == -1).all() and (o.champions[:, crowns] >= 0).all()
    has = league.conf_has_ccg & crowns
    assert ((o.champions[:, has] == o.finalists[:, has, 0])
            | (o.champions[:, has] == o.finalists[:, has, 1])).all()
    seeds = np.sort(o.cfp_seeds, axis=1)
    assert (np.diff(seeds, axis=1) > 0).all() and (seeds < league.n_fbs).all()  # 12 distinct FBS
    in_field = (o.champions[:, :, None] == o.cfp_seeds[:, None, :]).any(axis=2)
    assert (in_field.sum(axis=1) >= 5).all()                                   # >= 5 champions
    assert (o.cfp_seeds == o.champion[:, None]).any(axis=1).all()              # champ in field


def test_fast_mode_matches_reference_statistically(league, fast_batch):
    """Fast mode vs verification mode (which equals the reference) over 3000
    seasons each: mean wins and CFP odds agree within 4.5 standard errors."""
    vl = VecLeague(league)
    rng = np.random.default_rng(22)
    ref = []
    for _ in range(12):   # 12 x 250 seasons, full draw lists
        sd = [SeasonDraws.from_rng(rng, league) for _ in range(250)]
        ref.append(simulate_batch(vl, 250, draws=BatchDraws.stack(sd)))
    f = league.n_fbs
    w_ref = np.concatenate([r.reg_wins[:, :f] for r in ref])
    w_fast = fast_batch.reg_wins[:, :f]
    se = np.sqrt(w_ref.var(0) / len(w_ref) + w_fast.var(0) / len(w_fast))
    assert np.max(np.abs(w_ref.mean(0) - w_fast.mean(0)) / se) < 4.5

    def cfp_rate(outcomes):
        c = Counts.zeros(league.n_teams)
        for o in outcomes:
            add_batch(c, o)
        return c.cfp[:f] / c.n_sims

    p_r, p_f = cfp_rate(ref), cfp_rate([fast_batch])
    p = (p_r + p_f) / 2
    mask = (p > 0.02) & (p < 0.98)
    z = np.abs(p_r - p_f)[mask] / np.sqrt(p * (1 - p) * 2 / 3000)[mask]
    assert mask.sum() > 20 and z.max() < 4.5


def test_counts_add_up_and_runs_are_deterministic(league):
    a = run(league, 2500, seed=5, batch=1000)    # 1000 + 1000 + 500
    b = run(league, 2500, seed=5, batch=1000)
    assert a.n_sims == 2500
    for f in ("wins_sum", "made_ccg", "conf_champ", "cfp", "bye", "title"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    n = a.n_sims
    assert a.conf_champ.sum() == 9 * n and a.made_ccg.sum() == 18 * n
    assert a.cfp.sum() == 12 * n and a.bye.sum() == 4 * n and a.title.sum() == n
    assert (a.title <= a.cfp).all() and (a.bye <= a.cfp).all() and (a.conf_champ <= a.made_ccg).all()


# ---------------------------------------------------------------- command line

def test_cli_writes_odds_table(tmp_path):
    if not SNAP.exists():
        pytest.skip("snapshot not built")
    out = tmp_path / "odds.csv"
    res = subprocess.run([sys.executable, "-m", "cfbsim.season", "--snapshot", str(SNAP),
                          "--sims", "300", "--batch", "100", "--out", str(out)],
                         capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True)
    assert "Preseason backtest" in res.stdout and "seasons/s" in res.stdout
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 136
    assert {"team", "p_conf", "p_cfp", "p_title", "p_cfp_se"} <= set(rows[0])
    assert sum(float(r["p_cfp"]) for r in rows) == pytest.approx(12, abs=1e-3)
    assert float(rows[0]["p_cfp"]) >= float(rows[-1]["p_cfp"])
