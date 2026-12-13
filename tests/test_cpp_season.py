"""C++ season pipeline (cpp/src/season.cpp) vs the reference (season_ref.py).

Verification mode: Python exports SeasonDraws for many seasons, `cfbsim
--verify-seasons` simulates them, and every season's regular-season wins,
title-game finalists, champions, CFP seeds and national champion must be
identical to simulate_season, as must the Counts tallies over all seasons.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from cfbsim import cpp
from cfbsim.data.load import Snapshot, load_snapshot, save_snapshot
from cfbsim.season_ref import Counts, League, SeasonDraws, simulate_season

SNAPSHOTS = Path(__file__).resolve().parents[1] / "data" / "snapshots"
FIELDS = ("reg_wins", "finalists", "champions", "cfp_seeds")


def assert_seasons_match(snapshot, n, seed, tmp_path, rules=("sor", "losses")):
    lg = League.from_snapshot(load_snapshot(snapshot))
    rng = np.random.default_rng(seed)
    sd = [SeasonDraws.from_rng(rng, lg) for _ in range(n)]
    for rule in rules:
        got = cpp.verify_seasons(snapshot, lg, sd, rule, tmp_path)
        counts = Counts.zeros(lg.n_teams)
        for i, d in enumerate(sd):
            want = simulate_season(lg, d, rule)
            counts.add(want)
            for f in FIELDS:
                np.testing.assert_array_equal(got[f][i], getattr(want, f), err_msg=f"{rule} season {i} {f}")
            assert got["champion"][i] == want.champion, f"{rule} season {i} champion"
        assert got["n_sims"] == counts.n_sims == n
        for f in cpp.COUNT_FIELDS:
            np.testing.assert_array_equal(got[f], getattr(counts, f), err_msg=f"{rule} counts {f}")
    return lg


def synthetic_snapshot(seed, played_frac):
    """A small league built to stress the tiebreakers: integer ratings (many
    exact ties), every kind of conference, games after selection week, and a
    mix of played and unplayed games."""
    rng = np.random.default_rng(seed)
    confs = [("Big", True, True, True, 10), ("Mid", True, True, False, 8), ("NoGame", True, False, False, 6),
             ("Tiny", True, False, False, 3), ("FBS Independents", False, False, False, 2)]
    team_conf = np.concatenate([np.full(c[4], i) for i, c in enumerate(confs)] + [np.full(3, -1)]).astype(np.int32)
    n, n_fbs = len(team_conf), int((team_conf >= 0).sum())
    rating = np.where(team_conf >= 0, rng.integers(-6, 7, n), -25).astype(float)
    avg_off, avg_def = 27.0, 26.5

    games = []  # (week, home, away, neutral, conf_game)
    for c in range(len(confs)):
        mem = np.flatnonzero(team_conf == c)
        for i in range(len(mem)):
            for j in range(i + 1, len(mem)):
                h, a = (mem[i], mem[j]) if rng.random() < 0.5 else (mem[j], mem[i])
                games.append((int(rng.integers(3, 14)), h, a, rng.random() < 0.1, confs[c][1]))
    for t in range(n_fbs):
        for _ in range(2):
            o = int(rng.integers(0, n))
            if team_conf[o] != team_conf[t]:
                games.append((int(rng.integers(1, 6)), t, o, rng.random() < 0.2, False))
    games.append((16, 0, 1, False, False))  # after selection week: not counted
    games.sort(key=lambda g: g[0])
    m = len(games)
    played = rng.random(m) < played_frac
    home_pts = np.where(played, rng.integers(0, 40, m), -1)
    away_pts = np.where(played, np.where(rng.random(m) < 0.5, home_pts + 1, np.maximum(home_pts - 3, 0)), -1)
    away_pts = np.where(played & (away_pts == home_pts), home_pts + 2, away_pts)  # no ties

    col = lambda i, dt: np.array([g[i] for g in games], dt)
    return Snapshot(
        meta={"year": 2099, "ratings": "S", "label": "synthetic test league", "as_of_week": 8,
              "national_average": {"off": avg_off, "def": avg_def, "st": 0.0},
              "tuning": {"home_field_pts": 3.0}, "last_regular_week": 16},
        team_name=[f"T{i}" for i in range(n)], team_conf=team_conf, team_is_fbs=team_conf >= 0,
        team_off=avg_off + rating / 2, team_def=avg_def - rating / 2, team_st=np.zeros(n), team_rating=rating,
        conf_name=[c[0] for c in confs], conf_is_conference=np.array([c[1] for c in confs]),
        conf_has_ccg=np.array([c[2] for c in confs]), conf_ccg_neutral=np.array([c[3] for c in confs]),
        conf_ccg_week=np.array([14 if c[2] else -1 for c in confs], np.int32),
        conf_n_teams=np.array([c[4] for c in confs], np.int32),
        game_week=col(0, np.int32), game_home=col(1, np.int32), game_away=col(2, np.int32),
        game_neutral=col(3, bool), game_conf=col(4, bool), game_played=played,
        game_home_pts=home_pts.astype(np.int32), game_away_pts=away_pts.astype(np.int32),
    )


# ---------------------------------------------------------------- league tables

@pytest.mark.parametrize("name", ["2025_A_w00", "2025_E_w15", "2024_A_w15"])
def test_league_tables_match(cfbsim_exe, tmp_path, name):
    """Selection week, counted games, conference members and the SOR benchmark
    tables (which use erf) are bit-identical."""
    lg = League.from_snapshot(load_snapshot(SNAPSHOTS / name))
    c = cpp.dump_league(SNAPSHOTS / name, tmp_path)
    assert (c["selection_week"], c["n_games"], c["n_fbs"]) == (lg.selection_week, lg.n_games, lg.n_fbs)
    assert c["bench_rating"] == lg.bench_rating
    assert np.array_equal(np.array(c["bench_p"]).reshape(-1, 3), lg.bench_p)
    assert np.array_equal(c["bench_exp_reg"], lg.bench_exp_reg)
    assert c["conf_crowns"] == lg.conf_crowns.astype(int).tolist()
    members = [t for conf in range(lg.n_conf) for t in range(lg.n_fbs) if lg.team_conf[t] == conf]
    assert c["members"] == members


# ---------------------------------------------------------------- real snapshots

def test_2025_preseason(cfbsim_exe, tmp_path):
    assert_seasons_match(SNAPSHOTS / "2025_A_w00", 60, seed=31, tmp_path=tmp_path)


@pytest.mark.parametrize("name", ["2025_A_w15", "2024_A_w15", "2025_E_w00"])
def test_other_snapshots(cfbsim_exe, tmp_path, name):
    """w15: every regular-season game already played (real scores), so only
    title games, tiebreaks and the playoff are random."""
    assert_seasons_match(SNAPSHOTS / name, 25, seed=32, tmp_path=tmp_path)


def test_games_already_played(cfbsim_exe, tmp_path):
    """First 400 games fixed to made-up results, the rest simulated."""
    snap = load_snapshot(SNAPSHOTS / "2025_A_w00")
    rng = np.random.default_rng(33)
    k = 400
    played = snap.game_played.copy()
    played[:k] = True
    hp, ap = snap.game_home_pts.copy(), snap.game_away_pts.copy()
    hp[:k] = rng.integers(0, 50, k)
    ap[:k] = np.where(rng.random(k) < 0.5, hp[:k] + 3, np.maximum(hp[:k] - 7, 0))
    mod = dataclasses.replace(snap, game_played=played, game_home_pts=hp, game_away_pts=ap)
    assert_seasons_match(save_snapshot(mod, tmp_path / "snap"), 20, seed=34, tmp_path=tmp_path)


def test_every_rating_tied(cfbsim_exe, tmp_path):
    """All ratings equal: the random tiebreak decides standings and rankings."""
    snap = load_snapshot(SNAPSHOTS / "2025_A_w00")
    mod = dataclasses.replace(snap, team_rating=np.zeros(snap.n_teams))
    assert_seasons_match(save_snapshot(mod, tmp_path / "snap"), 20, seed=35, tmp_path=tmp_path)


# ---------------------------------------------------------------- synthetic leagues

@pytest.mark.parametrize("seed,played_frac", [(1, 0.5), (2, 0.0), (3, 1.0)])
def test_synthetic_tie_heavy_league(cfbsim_exe, tmp_path, seed, played_frac):
    snap_dir = save_snapshot(synthetic_snapshot(seed, played_frac), tmp_path / "snap")
    lg = assert_seasons_match(snap_dir, 150, seed=36, tmp_path=tmp_path)
    # the league really has every kind of conference
    assert lg.conf_crowns.tolist() == [True, True, True, False, False]
    assert lg.n_games == synthetic_snapshot(seed, played_frac).n_games - 1  # week-16 game dropped


def test_save_snapshot_round_trip(tmp_path):
    for snap in (load_snapshot(SNAPSHOTS / "2025_A_w15"), synthetic_snapshot(1, 0.5)):
        back = load_snapshot(save_snapshot(snap, tmp_path / "rt"))
        for f in dataclasses.fields(Snapshot):
            a, b = getattr(snap, f.name), getattr(back, f.name)
            if isinstance(a, np.ndarray):
                assert np.array_equal(a, b), f.name
            else:
                assert a == b, f.name


# ---------------------------------------------------------------- bad input

def test_rejects_draws_for_another_snapshot(cfbsim_exe, tmp_path):
    lg24 = League.from_snapshot(load_snapshot(SNAPSHOTS / "2024_A_w15"))
    sd = [SeasonDraws.from_rng(np.random.default_rng(0), lg24)]
    with pytest.raises(RuntimeError, match="does not fit this snapshot"):
        cpp.verify_seasons(SNAPSHOTS / "2025_A_w00", lg24, sd, "sor", tmp_path)


def test_rejects_bad_draw_and_rule(cfbsim_exe, tmp_path):
    snap = SNAPSHOTS / "2025_A_w00"
    lg = League.from_snapshot(load_snapshot(snap))
    d = SeasonDraws.from_rng(np.random.default_rng(0), lg)
    d.playoff[3, 7] = 1.0
    with pytest.raises(RuntimeError, match=r"season 0: draw .* outside \[0, 1\)"):
        cpp.verify_seasons(snap, lg, [d], "sor", tmp_path)
    d.playoff[3, 7] = 0.5
    with pytest.raises(RuntimeError, match="rule must be"):
        cpp.verify_seasons(snap, lg, [d], "coinflip", tmp_path)


def test_rejects_league_too_small_for_the_field(cfbsim_exe, tmp_path):
    """Only the first 10 teams stay FBS (one conference); the field needs 12."""
    snap = synthetic_snapshot(1, 0.5)
    fbs = np.arange(snap.n_teams) < 10
    small = dataclasses.replace(snap, team_conf=np.where(fbs, 0, -1).astype(np.int32), team_is_fbs=fbs)
    out = save_snapshot(small, tmp_path / "small")
    r = cpp.run(["--snapshot", str(out), "--dump-league", str(tmp_path / "l.json")])
    assert r.returncode == 1 and "the CFP field needs 12" in r.stderr
