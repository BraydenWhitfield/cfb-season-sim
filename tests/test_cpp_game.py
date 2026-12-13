"""C++ and CUDA game model (cpp/src/game.hpp) vs the Python reference (cfbsim.game).

Verification mode: Python writes games plus their exact 73-number draw lists,
`cfbsim --verify-games` (CPU) and `cfbsim_cuda --verify-games` (GPU, one
thread per game, the same CFB_HD code compiled for the device) simulate them,
and every score and overtime count must be identical to game.simulate_game.
Every exact-match and bad-input test runs on both (fixture `impl`). The threshold test puts draws exactly on
each probability (and one double below), so a probability computed even one
ulp differently in C++ would change a result.
"""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from cfbsim import cpp
from cfbsim.data.load import load_snapshot
from cfbsim.game import (DrawLayout, GameParams, Team, _ot_strength, matchup_expected_points,
                         possession_probs, simulate_game)

P = GameParams()
L = DrawLayout.of(P)
SNAP = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "2025_A_w00"


def random_teams(rng, n, spread=45.0, params=P):
    """(n, 3) ratings from far below to far above average (exercises the clips)."""
    rel = rng.uniform(-spread, spread, n)
    off = params.avg_off + rel / 2 + rng.normal(0, 4, n)
    dfn = params.avg_def - rel / 2 + rng.normal(0, 4, n)
    st = rng.normal(0, 1, n)
    return np.column_stack([off, dfn, st])


def reference(home, away, neutral, draws, params=P):
    out = []
    for h, a, nt, d in zip(home, away, neutral, draws):
        r = simulate_game(Team(*h), Team(*a), neutral=bool(nt), params=params, draws=d)
        out.append((r.home_pts, r.away_pts, r.ot_rounds))
    return np.array(out, dtype=np.int64).reshape(-1, 3)


@pytest.fixture(params=["cpp", "cuda"])
def impl(request, cfbsim_exe):
    """Which program runs the games; "cuda" is skipped without the toolkit or a GPU."""
    if request.param == "cuda":
        request.getfixturevalue("cfbsim_cuda_exe")
    return request.param


_REFERENCE_CACHE = {}


def check(impl, tmp_path, home, away, neutral, draws, params=P):
    got = cpp.verify_games(params, home, away, neutral, draws, tmp_path, impl=impl)
    # The Python reference is the slow part: compute it once for both programs.
    key = (np.asarray(home).tobytes(), np.asarray(away).tobytes(), np.asarray(neutral).tobytes(),
           np.asarray(draws).tobytes(), repr(params))
    if key not in _REFERENCE_CACHE:
        _REFERENCE_CACHE.clear()
        _REFERENCE_CACHE[key] = reference(home, away, neutral, draws, params)
    want = _REFERENCE_CACHE[key]
    mismatch = np.flatnonzero((got != want).any(axis=1))
    assert mismatch.size == 0, (f"{mismatch.size} games differ; first: game {mismatch[0]}, "
                                f"{impl} {got[mismatch[0]].tolist()} vs Python {want[mismatch[0]].tolist()}")
    return got


def random_games(rng, m, params=P, spread=45.0):
    home, away = random_teams(rng, m, spread, params), random_teams(rng, m, spread, params)
    neutral = rng.random(m) < 0.2
    draws = rng.random((m, DrawLayout.of(params).size))
    return home, away, neutral, draws


# ---------------------------------------------------------------- exact match

def test_random_matchups(impl, tmp_path):
    got = check(impl, tmp_path, *random_games(np.random.default_rng(10), 20_000))
    assert (got[:, 2] > 0).sum() > 300  # overtime happened


def test_even_matchups_with_lots_of_overtime(impl, tmp_path):
    rng = np.random.default_rng(11)
    m = 20_000
    avg = np.tile([P.avg_off, P.avg_def, 0.0], (m, 1))
    got = check(impl, tmp_path, avg, avg, rng.random(m) < 0.5, rng.random((m, L.size)))
    assert (got[:, 2] >= 3).sum() > 50  # two-point rounds exercised


def test_trailing_by_three_then_coin_flip(impl, tmp_path):
    """Home has the ball last trailing 0-3; draw 0.5 is a field goal only
    because of the end-of-game rule. Then 20 scoreless OT rounds and a coin."""
    avg = np.array([[P.avg_off, P.avg_def, 0.0]])
    d = np.full((1, L.size), 0.99)
    d[0, L.n] = 0.0              # 11 possessions
    d[0, L.away] = 0.30          # away: one FG
    d[0, L.last] = 0.2           # home has the final possession
    d[0, L.home + 10] = 0.5      # FG only via the trailing-by-3 rule
    d[0, L.coin] = 0.7           # coin flip to away
    got = check(impl, tmp_path, avg, avg, [True], d)
    assert got[0].tolist() == [3, 5, P.max_ot_rounds]


def threshold_draws(rng, home, away, neutral, params=P):
    """Draw lists where every draw is a probability threshold of that game (as
    game.py computes it) or the double just below it."""
    L_ = DrawLayout.of(params)

    def thresholds(exp_pts):
        p_td, p_fg = possession_probs(exp_pts, params)
        late = max(p_fg, min(params.late_fg_prob, 1.0 - p_td))
        s = _ot_strength(exp_pts, params)
        ot_td = min(max(params.ot_td_avg * s, 0.10), 0.85)
        two = min(max(params.two_pt_avg * s, 0.10), 0.85)
        vals = [p_td, p_td + p_fg, p_td + late, ot_td, ot_td + (1 - ot_td) * params.ot_fg_share, two]
        vals = [v for v in vals if v < 1.0]  # p_td + late can reach exactly 1
        return vals + [np.nextafter(v, 0.0) for v in vals]

    k = params.poss_max - params.poss_min + 1
    counts = [i / k for i in range(k)] + [np.nextafter(i / k, 0.0) for i in range(1, k)]
    halves = [0.5, np.nextafter(0.5, 0.0)]
    R = params.max_ot_rounds
    draws = np.empty((len(home), L_.size))
    for g in range(len(home)):
        e_h, e_a = matchup_expected_points(Team(*home[g]), Team(*away[g]), bool(neutral[g]), params)
        th_h, th_a = thresholds(e_h), thresholds(e_a)
        draws[g, L_.home:L_.away] = rng.choice(th_h, params.poss_max)
        draws[g, L_.away:L_.last] = rng.choice(th_a, params.poss_max)
        draws[g, L_.ot:L_.coin:2] = rng.choice(th_h, R)
        draws[g, L_.ot + 1:L_.coin:2] = rng.choice(th_a, R)
        draws[g, L_.n] = rng.choice(counts)
        draws[g, L_.last] = rng.choice(halves)
        draws[g, L_.coin] = rng.choice(halves)
    return draws


def test_draws_exactly_on_thresholds(impl, tmp_path):
    rng = np.random.default_rng(12)
    m = 20_000
    home, away = random_teams(rng, m, spread=12), random_teams(rng, m, spread=12)
    neutral = rng.random(m) < 0.3
    got = check(impl, tmp_path, home, away, neutral, threshold_draws(rng, home, away, neutral))
    assert (got[:, 2] > 0).sum() > 500


def test_thresholds_at_the_clips_with_other_parameters(impl, tmp_path):
    """Lopsided teams push expected points past the floor (min_expected) and
    the cap (max_score_prob), with non-default constants."""
    params = GameParams(avg_off=30.0, avg_def=24.0, home_field=2.5, poss_min=9, poss_max=16,
                        fg_per_td=0.45, min_expected=5.0, max_score_prob=0.65, late_fg_prob=0.75,
                        ot_td_avg=0.4, ot_fg_share=0.7, two_pt_avg=0.5, max_ot_rounds=6)
    rng = np.random.default_rng(19)
    m = 10_000
    home, away = random_teams(rng, m, 90, params), random_teams(rng, m, 90, params)
    neutral = rng.random(m) < 0.3
    exp = np.array([matchup_expected_points(Team(*h), Team(*a), bool(n), params)
                    for h, a, n in zip(home, away, neutral)])
    r = params.fg_per_td
    cap = params.max_score_prob / (1 + r) * (7 + 3 * r) * params.mean_poss
    # Chosen so that computing the cap in another order gives a different double
    # (with the defaults both orders happen to round the same way).
    assert cap != params.max_score_prob * (7 + 3 * r) / (1 + r) * params.mean_poss
    assert (exp < params.min_expected).sum() > 1000 and (exp > cap).sum() > 1000
    check(impl, tmp_path, home, away, neutral, threshold_draws(rng, home, away, neutral, params), params)


def test_other_parameters_and_layout(impl, tmp_path):
    """Non-default parameters change the draw layout (poss_max, max_ot_rounds)
    and every constant; C++ must follow them, not its own defaults."""
    params = GameParams(avg_off=30.0, avg_def=24.0, home_field=2.5, poss_min=8, poss_max=18,
                        fg_per_td=0.5, min_expected=6.0, max_score_prob=0.7, late_fg_prob=0.9,
                        ot_td_avg=0.3, ot_fg_share=0.8, two_pt_avg=0.6, max_ot_rounds=4)
    assert DrawLayout.of(params).size != L.size
    got = check(impl, tmp_path, *random_games(np.random.default_rng(13), 10_000, params, spread=20), params=params)
    assert (got[:, 2] == params.max_ot_rounds).any()  # coin flips happened


def test_2025_schedule(impl, tmp_path):
    s = load_snapshot(SNAP)
    params = GameParams.from_meta(s.meta)
    ratings = np.column_stack([s.team_off, s.team_def, s.team_st])
    reps = 5
    home, away = np.tile(s.game_home, reps), np.tile(s.game_away, reps)
    draws = np.random.default_rng(14).random((home.size, L.size))
    check(impl, tmp_path, ratings[home], ratings[away], np.tile(s.game_neutral, reps), draws, params)


def test_extreme_draws(impl, tmp_path):
    """0.0 and the largest double below 1.0 are valid draws."""
    rng = np.random.default_rng(15)
    home, away, neutral, draws = random_games(rng, 2_000)
    edge = rng.random(draws.shape) < 0.5
    draws[edge] = np.where(rng.random(edge.sum()) < 0.5, 0.0, np.nextafter(1.0, 0.0))
    check(impl, tmp_path, home, away, neutral, draws)


# ---------------------------------------------------------------- parameters

def test_default_parameters_match_python(cfbsim_exe):
    c = cpp.game_params()
    assert c.pop("draw_layout_size") == L.size
    assert c == asdict(P)


def test_snapshot_parameters_match_python(cfbsim_exe):
    s = load_snapshot(SNAP)
    c = cpp.game_params(SNAP)
    c.pop("draw_layout_size")
    assert c == asdict(GameParams.from_meta(s.meta))
    assert c != asdict(P)


# ---------------------------------------------------------------- bad input

def test_rejects_draw_of_one(impl, tmp_path):
    home, away, neutral, draws = random_games(np.random.default_rng(16), 3)
    draws[1, 5] = 1.0
    with pytest.raises(RuntimeError, match=r"outside \[0, 1\)"):
        cpp.verify_games(P, home, away, neutral, draws, tmp_path, impl=impl)


def test_rejects_truncated_and_foreign_files(impl, tmp_path):
    cases = tmp_path / "cases.bin"
    cpp.write_game_cases(cases, P, *random_games(np.random.default_rng(17), 3))
    data = cases.read_bytes()
    for bad, msg in ((data[:-10], "truncated"), (data + b"x", "extra bytes"), (b"NOTAGAME" + data[8:], "bad magic")):
        cases.write_bytes(bad)
        runner = cpp.run if impl == "cpp" else cpp.run_cuda
        r = runner(["--verify-games", str(cases), "--out", str(tmp_path / "out.bin")])
        assert r.returncode == 1 and msg in r.stderr, r.stderr


def test_rejects_invalid_parameters(impl, tmp_path):
    params = replace(P, poss_min=0)
    with pytest.raises(RuntimeError, match="invalid sizes or parameters"):
        cpp.verify_games(params, *random_games(np.random.default_rng(18), 3, params), tmp_path, impl=impl)


# ---------------------------------------------------------------- GPU only

@pytest.mark.parametrize("block", [1, 32, 96, 1024])
def test_gpu_block_size_does_not_change_results(cfbsim_cuda_exe, tmp_path, block):
    """Any block size (one thread per block, partial warps, the maximum) gives
    the same results: games are independent and each thread writes only its own."""
    games = random_games(np.random.default_rng(20), 3_001)
    got = cpp.verify_games(P, *games, tmp_path, impl="cuda", extra_args=("--block", str(block)))
    np.testing.assert_array_equal(got, cpp.verify_games(P, *games, tmp_path, impl="cpp"))


def test_gpu_no_games(cfbsim_cuda_exe, tmp_path):
    empty = np.empty((0, 3))
    got = cpp.verify_games(P, empty, empty, np.empty(0, bool), np.empty((0, L.size)), tmp_path, impl="cuda")
    assert got.shape == (0, 3)
