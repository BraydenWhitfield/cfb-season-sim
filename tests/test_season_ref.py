"""Reference season logic on small hand-built leagues with known answers,
plus invariants on the real 2025 snapshot.

Game tuples are (home, away, home_pts, away_pts, conference_game[, week, neutral]);
all hand-built games are already played, so no randomness is involved.
"""

from pathlib import Path

import numpy as np
import pytest

from cfbsim.data.load import Snapshot, load_snapshot
from cfbsim.season_ref import (BYES, FIELD_SIZE, League, SeasonDraws, TitleGames,
                               committee_ranking, compute_records, conference_standings, phi,
                               playoff, regular_season, run_reference, select_cfp,
                               simulate_season, title_games)

SNAP = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "2025_A_w00"
HFA = 4.0
ONE_CONF = [("Alpha", True, True, True)]  # (name, is_conference, has_ccg, ccg_neutral)


def make_league(teams, confs, games, ccg_week=15):
    """teams: [(name, conf_id, rating)], conf_id -1 = non-FBS (list FBS first)."""
    n = len(teams)
    rating = np.array([t[2] for t in teams], float)
    conf = np.array([t[1] for t in teams], np.int32)
    g = [(x[0], x[1], x[2], x[3], x[4], x[5] if len(x) > 5 else 1, x[6] if len(x) > 6 else False)
         for x in games]
    col = lambda i, dt: np.array([x[i] for x in g], dt)
    snap = Snapshot(
        meta={"national_average": {"off": 27.0, "def": 27.0, "st": 0.0},
              "tuning": {"home_field_pts": HFA}, "last_regular_week": ccg_week},
        team_name=[t[0] for t in teams], team_conf=conf, team_is_fbs=conf >= 0,
        team_off=27.0 + rating / 2, team_def=27.0 - rating / 2, team_st=np.zeros(n),
        team_rating=rating,
        conf_name=[c[0] for c in confs],
        conf_is_conference=np.array([c[1] for c in confs], bool),
        conf_has_ccg=np.array([c[2] for c in confs], bool),
        conf_ccg_neutral=np.array([c[3] for c in confs], bool),
        conf_ccg_week=np.array([ccg_week if c[2] else -1 for c in confs], np.int32),
        conf_n_teams=np.array([(conf == i).sum() for i in range(len(confs))], np.int32),
        game_home=col(0, np.int32), game_away=col(1, np.int32),
        game_home_pts=col(2, np.int32), game_away_pts=col(3, np.int32),
        game_conf=col(4, bool), game_week=col(5, np.int32), game_neutral=col(6, bool),
        game_played=np.ones(len(g), bool),
    )
    return League.from_snapshot(snap)


def no_play(*args):
    raise AssertionError("play() must not be called for games already played")


def records(league):
    hp, ap = regular_season(league, None, no_play)
    return compute_records(league, hp, ap)


def standings(league, conf=0, tiebreak=None):
    tb = np.zeros(league.n_teams) if tiebreak is None else np.asarray(tiebreak, float)
    return conference_standings(league, records(league), conf, tb)


def conf_teams(names, ratings=None, conf=0):
    ratings = ratings or [0] * len(names)
    return [(n, conf, r) for n, r in zip(names, ratings)]


def no_title_games(n_conf):
    return TitleGames(np.full((n_conf, 2), -1), np.full(n_conf, -1), np.full(n_conf, -1),
                      np.full(n_conf, -1), np.zeros(n_conf, bool))


class Recorder:
    """play() stand-in: records each call; the home team wins unless told otherwise."""
    def __init__(self, home_wins=True):
        self.calls, self.home_wins = [], home_wins

    def __call__(self, home, away, neutral, draws):
        self.calls.append((home, away, neutral))
        return (1, 0) if self.home_wins else (0, 1)


def draws_for(lg):
    return SeasonDraws.from_rng(np.random.default_rng(0), lg)


A, B, C, D, E, F, G, H = range(8)

# ---------------------------------------------------------------- records

def test_records_and_selection_week():
    teams = conf_teams("ABCD") + [("Fcs", -1, -30)]
    games = [(A, B, 30, 20, True), (C, A, 10, 14, True), (A, 4, 50, 0, False),
             (D, A, 21, 7, False, 16, False)]   # week 16: after selection, not counted
    lg = make_league(teams, ONE_CONF, games)
    rec = records(lg)
    assert lg.selection_week == 15 and lg.n_games == 3 and lg.n_fbs == 4
    assert (rec.wins[A], rec.losses[A], rec.conf_wins[A], rec.conf_games[A]) == (3, 0, 2, 2)
    assert rec.h2h == {(A, B): 1, (A, C): 1}


# ---------------------------------------------------------------- standings

def test_standings_by_conference_win_pct():
    # A 2-0, B 1-1, D 1-0 ... make D 1-1 by losing to A? keep simple: no ties.
    games = [(A, B, 1, 0, True), (A, C, 1, 0, True), (B, C, 1, 0, True), (C, D, 1, 0, True)]
    # A 2-0 (1.0), B 1-1 (.5), C 1-2 (.333), D 0-1 (0)
    assert standings(make_league(conf_teams("ABCD"), ONE_CONF, games)) == [A, B, C, D]


def test_two_way_tie_broken_by_head_to_head():
    # A 2-1 and B 2-1, B beat A. C 1-2 and D 1-2, C beat D.
    games = [(B, A, 1, 0, True), (A, C, 1, 0, True), (A, D, 1, 0, True),
             (B, C, 1, 0, True), (D, B, 1, 0, True), (C, D, 1, 0, True)]
    lg = make_league(conf_teams("ABCD", [10, 0, 0, 5]), ONE_CONF, games)
    assert standings(lg) == [B, A, C, D]   # head-to-head beats rating in both pairs


def test_four_way_tie_with_split_results_falls_to_rating():
    # A beat B, B beat C, C beat D, D beat A: everyone 1-1, and 1-1 among the tied.
    games = [(A, B, 1, 0, True), (B, C, 1, 0, True), (C, D, 1, 0, True), (D, A, 1, 0, True)]
    lg = make_league(conf_teams("ABCD", [1, 4, 3, 2]), ONE_CONF, games)
    assert standings(lg) == [B, C, D, A]


def test_three_way_circular_tie_falls_to_overall_pct():
    # A beat B, B beat C, C beat A: each 1-1 in conference and among themselves.
    # D played no conference games (.500), so it is tied too, with no games vs the
    # others (.500 head-to-head). C has an extra non-conference win.
    teams = conf_teams("ABCD", [3, 2, 1, 0]) + [("Fcs", -1, -30)]
    games = [(A, B, 1, 0, True), (B, C, 1, 0, True), (C, A, 1, 0, True), (C, 4, 1, 0, False)]
    lg = make_league(teams, ONE_CONF, games)
    # overall: C 2-1 (.667); A, B 1-1 and D 0-0 (.500) -> rating: A, B, D
    assert standings(lg) == [C, A, B, D]


def test_tied_teams_that_did_not_meet_use_overall_pct():
    # A and B both 1-0 in conference and never met; A also beat an FCS team, B lost to one.
    teams = conf_teams("ABCD", [0, 9, 0, 0]) + [("Fcs", -1, -30)]
    games = [(A, C, 1, 0, True), (B, D, 1, 0, True), (A, 4, 1, 0, False), (4, B, 1, 0, False)]
    assert standings(make_league(teams, ONE_CONF, games))[:2] == [A, B]


def test_one_team_beat_both_other_tied_teams():
    # A, B, C all at .667 in conference (A 2-1, B 2-1, C 4-2).
    # Among them: A beat B and C (2-0), B beat C (1-1), C 0-2.
    games = [(A, B, 1, 0, True), (A, C, 1, 0, True), (B, C, 1, 0, True),
             (D, A, 1, 0, True), (B, D, 1, 0, True),
             (C, D, 1, 0, True), (C, E, 1, 0, True), (C, F, 1, 0, True), (C, G, 1, 0, True)]
    lg = make_league(conf_teams("ABCDEFG", [0, 0, 9, 0, 0, 0, 0]), ONE_CONF, games)
    rec = records(lg)
    for t, (w, g) in {A: (2, 3), B: (2, 3), C: (4, 6)}.items():
        assert (rec.conf_wins[t], rec.conf_games[t]) == (w, g)
    assert standings(lg)[:3] == [A, B, C]


def test_rating_then_random_tiebreak():
    # A and B split two games, C and D split two games: all 1-1, 1-1 among the tied.
    games = [(A, B, 1, 0, True), (B, A, 1, 0, True), (C, D, 1, 0, True), (D, C, 1, 0, True)]
    lg = make_league(conf_teams("ABCD", [5, 5, 5, 5]), ONE_CONF, games)
    assert standings(lg, tiebreak=[0.4, 0.1, 0.3, 0.2]) == [B, D, C, A]
    lg = make_league(conf_teams("ABCD", [5, 6, 5, 5]), ONE_CONF, games)
    assert standings(lg, tiebreak=[0.4, 0.9, 0.3, 0.2])[0] == B   # rating before random


# ---------------------------------------------------------------- champions

def test_title_game_top_two_and_host():
    confs = [("Alpha", True, True, False), ("Beta", True, True, True)]
    teams = conf_teams("ABCD") + conf_teams("EFGH", conf=1)
    games = [(A, B, 1, 0, True), (A, C, 1, 0, True), (B, C, 1, 0, True), (C, D, 1, 0, True),
             (F, E, 1, 0, True), (F, G, 1, 0, True), (E, G, 1, 0, True), (G, H, 1, 0, True)]
    lg = make_league(teams, confs, games)
    rec = records(lg)
    st = {c: conference_standings(lg, rec, c, np.zeros(lg.n_teams)) for c in (0, 1)}
    play = Recorder(home_wins=False)
    tg = title_games(lg, st, draws_for(lg), play)
    assert play.calls == [(A, B, False), (F, E, True)]   # #1 hosts in Alpha; Beta neutral
    assert tg.finalists.tolist() == [[A, B], [F, E]]
    assert tg.champions.tolist() == [B, E]               # the #2 seed won both
    assert tg.host_is_seed1.tolist() == [True, False]


def test_no_title_game_and_small_conferences():
    confs = [("Alpha", True, False, False), ("Tiny", True, False, False),
             ("FBS Independents", False, False, False)]
    teams = conf_teams("ABCD") + conf_teams("EF", conf=1) + conf_teams("G", conf=2)
    games = [(A, B, 1, 0, True), (A, C, 1, 0, True), (C, D, 1, 0, True), (B, D, 1, 0, True),
             (E, F, 1, 0, True), (G, A, 1, 0, False)]
    lg = make_league(teams, confs, games)
    assert lg.conf_crowns.tolist() == [True, False, False]   # Tiny has 2 members
    st = {0: conference_standings(lg, records(lg), 0, np.zeros(lg.n_teams))}
    play = Recorder()
    tg = title_games(lg, st, draws_for(lg), play)
    assert play.calls == []
    assert tg.champions.tolist() == [A, -1, -1]


# ---------------------------------------------------------------- committee ranking

def sor_league():
    # A and B both 2-0 (non-conference): A beat two strong teams, B two weak ones.
    # Eight average fillers make the 12th-best rating 0.
    teams = ([("A", 0, 0), ("B", 0, 0), ("S1", 0, 20), ("S2", 0, 20), ("W1", 0, -20),
              ("W2", 0, -20)] + [(f"X{i}", 0, 0) for i in range(8)])
    games = [(0, 2, 1, 0, False), (0, 3, 1, 0, False), (1, 4, 1, 0, False), (1, 5, 1, 0, False)]
    return make_league(teams, [("Alpha", True, True, True)], games)


def test_sor_benchmark_and_schedule_strength():
    lg = sor_league()
    assert lg.bench_rating == 0.0
    p_strong = phi((0 - 20 + HFA) / 15.0)   # benchmark at home vs a +20 team
    assert lg.bench_exp_reg[0] == pytest.approx(2 * p_strong)
    rank = committee_ranking(lg, records(lg), no_title_games(1), np.zeros(lg.n_teams), "sor")
    assert rank[:2] == [0, 1]               # same record, harder schedule first


def test_title_game_counts_in_committee_record():
    lg = sor_league()
    # B beat A in the title game at a neutral site: B 3-0, A 2-1.
    tg = TitleGames(np.array([[0, 1]]), np.array([1]), np.array([1]), np.array([0]),
                    np.zeros(1, bool))
    tb = np.full(lg.n_teams, 0.5)
    tb[6:] = 0.0                            # fillers win random tiebreaks against B
    rank = committee_ranking(lg, records(lg), tg, tb, "losses")
    # 0 losses: fillers (0-0) then B (3-0); 1 loss: S1, S2 (+20), A (0), W1, W2 (-20)
    assert rank[8] == 1 and rank[9:] == [2, 3, 0, 4, 5]


def test_losses_rule():
    teams = [("A", 0, 1), ("B", 0, 5), ("C", 0, 3)]
    games = [(A, B, 1, 0, False), (C, B, 1, 0, False)]   # A 1-0, C 1-0, B 0-2
    lg = make_league(teams, [("Alpha", True, False, False)], games)
    assert committee_ranking(lg, records(lg), no_title_games(1), np.zeros(3), "losses") == [C, A, B]


# ---------------------------------------------------------------- field and bracket

def test_select_cfp_auto_bids_and_straight_seeding():
    ranking = list(range(30))           # team id = rank - 1
    champions = [0, 3, 18, 25, 27, 29]  # five best-ranked champions: 0, 3, 18, 25, 27
    seeds = select_cfp(ranking, champions)
    assert len(seeds) == FIELD_SIZE == len(set(seeds))
    assert seeds == [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 25, 27]   # straight by ranking
    assert seeds[:BYES] == [0, 1, 2, 3]                       # byes not reserved for champions


def test_select_cfp_with_few_champions():
    assert select_cfp(list(range(20)), [15]) == list(range(11)) + [15]
    assert select_cfp(list(range(20)), [-1, -1]) == list(range(12))


def test_playoff_bracket_order_and_sites():
    seeds = list(range(100, 112))       # seed k is team 99 + k
    t = lambda s: 99 + s
    draws = SeasonDraws(None, None, np.zeros((11, 73)), None)
    fav = Recorder(home_wins=True)      # better seed always wins
    assert playoff(seeds, draws, fav) == t(1)
    assert fav.calls == [
        (t(5), t(12), False), (t(6), t(11), False), (t(7), t(10), False), (t(8), t(9), False),
        (t(1), t(8), True), (t(2), t(7), True), (t(3), t(6), True), (t(4), t(5), True),
        (t(1), t(4), True), (t(2), t(3), True), (t(1), t(2), True)]
    dog = Recorder(home_wins=False)     # every upset
    assert playoff(seeds, draws, dog) == t(12)
    assert dog.calls[4:] == [
        (t(1), t(9), True), (t(2), t(10), True), (t(3), t(11), True), (t(4), t(12), True),
        (t(9), t(12), True), (t(10), t(11), True), (t(11), t(12), True)]


# ---------------------------------------------------------------- real 2025 snapshot

@pytest.fixture(scope="module")
def league2025():
    if not SNAP.exists():
        pytest.skip("snapshot not built")
    return League.from_snapshot(load_snapshot(SNAP))


def test_2025_league_setup(league2025):
    lg = league2025
    assert lg.selection_week == 15 and lg.n_games == 878     # Army-Navy (week 16) dropped
    crowns = dict(zip(lg.conf_names, lg.conf_crowns.tolist()))
    assert not crowns["Pac-12"] and not crowns["FBS Independents"]
    assert sum(crowns.values()) == 9


def test_2025_season_invariants(league2025):
    lg = league2025
    rng = np.random.default_rng(1)
    for _ in range(20):
        o = simulate_season(lg, SeasonDraws.from_rng(rng, lg))
        for c in range(lg.n_conf):
            if lg.conf_crowns[c]:
                assert o.champions[c] in o.finalists[c]
                assert all(lg.team_conf[t] == c for t in o.finalists[c])
            else:
                assert o.champions[c] == -1
        assert len(set(o.cfp_seeds.tolist())) == 12 and (o.cfp_seeds < lg.n_fbs).all()
        assert sum(t in o.cfp_seeds for t in o.champions if t >= 0) >= 5
        assert o.champion in o.cfp_seeds


def test_2025_counts_add_up_and_are_deterministic(league2025):
    n = 30
    a, b = run_reference(league2025, n, seed=7), run_reference(league2025, n, seed=7)
    for f in ("wins_sum", "made_ccg", "conf_champ", "cfp", "bye", "title"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert a.conf_champ.sum() == 9 * n and a.made_ccg.sum() == 18 * n
    assert a.cfp.sum() == 12 * n and a.bye.sum() == 4 * n and a.title.sum() == n
    assert (a.title <= a.cfp).all() and (a.conf_champ <= a.made_ccg).all()
