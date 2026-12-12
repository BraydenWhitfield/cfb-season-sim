"""Snapshot builder tests on a small synthetic league written into a fake
CFBD cache. The client gets no API key, so any uncached request would fail:
the builder must work from the cache alone."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from cfbsim.data import snapshot as S
from cfbsim.data.cfbd import CFBDClient, cache_path
from cfbsim.data.load import load_snapshot

K_TRUE, HFA_TRUE, FCS_REL_TRUE = 0.5, 3.0, -20.0
AVG = (27.0, 27.0, 0.0)  # national average off/def/st -> overall 0
CONF = {"A": "Alpha", "B": "Alpha", "C": "Alpha", "D": "Alpha",
        "E": "Beta", "F": "Beta", "G": "FBS Independents"}
PRIOR = {"A": (35, 18, 1), "B": (31, 22, 0), "C": (27, 27, -1), "D": (22, 30, 0),
         "E": (30, 25, 0.5), "F": (24, 29, 0), "G": (29, 23, 0)}


def sp_rows(table, avg=AVG):
    rows = [{"team": t, "offense": {"rating": o}, "defense": {"rating": d},
             "specialTeams": {"rating": s}} for t, (o, d, s) in table.items()]
    rows.append({"team": "nationalAverages", "offense": {"rating": avg[0]},
                 "defense": {"rating": avg[1]}, "specialTeams": {"rating": avg[2]}})
    return rows


def game(gid, week, home, away, hp, ap, neutral=False, conf=False, notes=None,
         completed=True, season_type="regular"):
    return {"id": gid, "week": week, "homeTeam": home, "awayTeam": away,
            "homePoints": hp, "awayPoints": ap, "neutralSite": neutral,
            "conferenceGame": conf, "notes": notes, "completed": completed,
            "seasonType": season_type}


def overall(v):
    return v[0] - v[1] + v[2]


def put(cache, endpoint, params, data):
    p = cache_path(cache, endpoint, params)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))


@pytest.fixture
def cache(tmp_path):
    shrunk = {t: overall(v) * K_TRUE for t, v in PRIOR.items()}  # avg overall is 0

    # Tuning season 2023: margins generated exactly from the model.
    tune, gid = [], 1
    for i, (h, a) in enumerate(combinations(sorted(CONF), 2)):
        neutral = i % 5 == 0
        m = K_TRUE * (overall(PRIOR[h]) - overall(PRIOR[a])) + (0 if neutral else HFA_TRUE)
        tune.append(game(gid, 1 + i % 10, h, a, 30 + m, 30, neutral=neutral)); gid += 1
    # Title game with an absurd margin: must be excluded from tuning.
    tune.append(game(gid, 12, "A", "B", 100, 0, neutral=True, conf=True,
                     notes="Alpha Championship")); gid += 1
    # FBS vs FCS games consistent with FCS rating = avg + FCS_REL_TRUE.
    for team, fbs_home in (("A", True), ("D", False), ("E", True)):
        m_fbs = shrunk[team] - FCS_REL_TRUE + (HFA_TRUE if fbs_home else -HFA_TRUE)
        home, away = (team, "Fcs U") if fbs_home else ("Fcs U", team)
        hp, ap = (40 + m_fbs, 40) if fbs_home else (40, 40 + m_fbs)
        tune.append(game(gid, 2, home, away, hp, ap)); gid += 1

    put(tmp_path, "teams/fbs", {"year": 2023},
        [{"school": t, "conference": c} for t, c in CONF.items()])
    put(tmp_path, "games", {"year": 2023, "seasonType": "regular", "classification": "fbs"}, tune)
    put(tmp_path, "ratings/sp", {"year": 2022}, sp_rows(PRIOR))

    # Target season 2024: H is new to FBS (no 2023 SP+).
    conf24 = dict(CONF, H="Beta")
    put(tmp_path, "teams/fbs", {"year": 2024},
        [{"school": t, "conference": c} for t, c in conf24.items()])
    put(tmp_path, "ratings/sp", {"year": 2023}, sp_rows(PRIOR))
    final24 = {t: (v[0] + 1, v[1], v[2]) for t, v in PRIOR.items()} | {"H": (20, 35, 0)}
    put(tmp_path, "ratings/sp", {"year": 2024}, sp_rows(final24))
    target = [
        game(101, 1, "A", "Fcs U", 45, 7),
        game(102, 1, "E", "F", 21, 24, conf=True),
        game(103, 2, "B", "C", 28, 27, conf=True),
        game(104, 2, "H", "G", 10, 31),
        game(105, 3, "A", "D", 0, 0, conf=True, completed=False),   # cancelled
        game(106, 3, "D", "C", 17, 14, conf=True),
        game(107, 4, "A", "B", 24, 31, neutral=True, conf=False, notes="Alpha Championship"),
    ]
    put(tmp_path, "games", {"year": 2024, "seasonType": "regular", "classification": "fbs"}, target)
    post = [game(201, 1, "B", "E", 20, 10, notes="College Football Playoff First Round Game",
                 season_type="postseason"),
            game(202, 1, "A", "G", 20, 10, notes="Some Other Bowl", season_type="postseason")]
    put(tmp_path, "games", {"year": 2024, "seasonType": "postseason", "classification": "fbs"}, post)
    put(tmp_path, "rankings", {"year": 2024, "seasonType": "regular"}, [
        {"week": 3, "polls": [{"poll": "Playoff Committee Rankings",
                               "ranks": [{"rank": 1, "school": "A"}]}]},
        {"week": 4, "polls": [{"poll": "AP Top 25", "ranks": []},
                              {"poll": "Playoff Committee Rankings",
                               "ranks": [{"rank": 2, "school": "A"}, {"rank": 1, "school": "B"}]}]},
    ])
    return tmp_path


def offline(cache):
    return CFBDClient(api_key="", cache_dir=cache)


def test_tuning_recovers_k_and_home_field_ignoring_title_game(cache):
    snap = S.build(offline(cache), 2024, "A")
    t = snap["meta"]["tuning"]
    assert t["shrinkage_k"] == pytest.approx(K_TRUE, abs=1e-9)
    assert t["home_field_pts"] == pytest.approx(HFA_TRUE, abs=1e-9)
    assert snap["meta"]["fcs_shared"]["relative_to_average"] == pytest.approx(FCS_REL_TRUE, abs=1e-9)


def test_option_a_ratings_are_shrunk_prior_year(cache):
    teams = {t["name"]: t for t in S.build(offline(cache), 2024, "A")["teams"]}
    o, d, s = PRIOR["A"]
    assert teams["A"]["off"] == pytest.approx(AVG[0] + K_TRUE * (o - AVG[0]))
    assert teams["A"]["def"] == pytest.approx(AVG[1] + K_TRUE * (d - AVG[1]))
    assert teams["A"]["rating"] == pytest.approx(K_TRUE * overall(PRIOR["A"]))
    assert teams["A"]["rating_source"] == "prior_sp"


def test_new_fbs_team_gets_10th_percentile_default(cache):
    snap = S.build(offline(cache), 2024, "A")
    teams = {t["name"]: t for t in snap["teams"]}
    expected = np.percentile([K_TRUE * overall(v) for v in PRIOR.values()], 10)
    assert teams["H"]["rating_source"] == "new_fbs_default"
    assert teams["H"]["rating"] == pytest.approx(expected)
    assert snap["meta"]["new_fbs_default"]["teams"] == ["H"]


def test_option_e_uses_same_year_final_unshrunk(cache):
    snap = S.build(offline(cache), 2024, "E")
    teams = {t["name"]: t for t in snap["teams"]}
    assert teams["A"]["off"] == PRIOR["A"][0] + 1
    assert teams["H"]["rating_source"] == "final_sp"
    assert snap["meta"]["tuning"]["applied_shrinkage"] == 1.0
    assert "HINDSIGHT" in snap["meta"]["label"]


def test_team_ordering_and_fcs(cache):
    teams = S.build(offline(cache), 2024, "A")["teams"]
    assert [t["name"] for t in teams] == ["A", "B", "C", "D", "E", "F", "G", "H", "Fcs U"]
    assert [t["team_id"] for t in teams] == list(range(9))
    fcs = teams[-1]
    assert (fcs["is_fbs"], fcs["conf_id"], fcs["rating_source"]) == (0, -1, "fcs_shared")
    assert fcs["rating"] == pytest.approx(FCS_REL_TRUE)


def test_games_exclude_title_game_and_cancellations(cache):
    snap = S.build(offline(cache), 2024, "A")
    ids = [g["cfbd_id"] for g in snap["games"]]
    assert ids == [101, 102, 103, 104, 106]
    assert snap["meta"]["counts"]["conference_title_games_excluded"] == 1
    assert snap["meta"]["counts"]["cancelled_games_dropped"] == 1


def test_conferences(cache):
    confs = {c["name"]: c for c in S.build(offline(cache), 2024, "A")["conferences"]}
    assert (confs["Alpha"]["has_ccg"], confs["Alpha"]["ccg_week"], confs["Alpha"]["ccg_neutral"]) == (1, 4, 1)
    assert (confs["Beta"]["has_ccg"], confs["Beta"]["ccg_neutral"]) == (0, -1)
    assert confs["FBS Independents"]["is_conference"] == 0
    assert confs["Beta"]["n_teams"] == 3


def test_preseason_has_no_played_games(cache):
    games = S.build(offline(cache), 2024, "A", as_of_week=0)["games"]
    assert all(g["played"] == 0 and g["home_pts"] == -1 for g in games)


def test_as_of_week_fixes_only_earlier_games(cache):
    games = S.build(offline(cache), 2024, "A", as_of_week=2)["games"]
    for g in games:
        assert g["played"] == int(g["week"] <= 2)
        assert (g["home_pts"] >= 0) == bool(g["played"])
    assert games[0]["home_pts"] == 45


def test_actual_outcomes(cache):
    actual = S.build(offline(cache), 2024, "A")["actual"]
    assert actual["conference_champions"] == {"Alpha": "B"}
    assert actual["conference_title_games"] == [
        {"conference": "Alpha", "home": "A", "away": "B", "home_pts": 24, "away_pts": 31,
         "neutral": True}]
    assert actual["cfp_field"] == ["B", "E"]
    assert actual["final_committee_ranking"][0] == {"rank": 1, "team": "B"}


def test_write_then_load_round_trip(cache, tmp_path):
    snap = S.build(offline(cache), 2024, "A", as_of_week=2)
    out = S.write(snap, tmp_path / "out")
    s = load_snapshot(out)
    assert s.n_teams == 9 and s.n_fbs == 8 and s.n_games == 5 and s.n_conf == 3
    assert s.team_name[s.game_home[0]] == "A"
    assert s.team_off[0] == pytest.approx(snap["teams"][0]["off"], abs=1e-6)
    assert s.game_played.tolist() == [True, True, True, True, False]
    assert s.game_home_pts[-1] == -1
    assert s.game_home.dtype == np.int32 and s.team_off.dtype == np.float64
    assert s.conf_has_ccg.tolist() == [True, False, False]
    assert s.conf_ccg_neutral.tolist() == [True, False, False]


# ------------------------------------------------- committed real snapshots

REAL = Path(__file__).resolve().parents[1] / "data" / "snapshots"


@pytest.mark.parametrize("name", ["2025_A_w00", "2025_E_w00"])
def test_committed_2025_snapshot_invariants(name):
    path = REAL / name
    if not path.exists():
        pytest.skip(f"{name} not built")
    s = load_snapshot(path)
    assert s.n_fbs == 136
    assert s.team_is_fbs[: s.n_fbs].all() and not s.team_is_fbs[s.n_fbs:].any()
    # every game involves at least one FBS team; ids in range
    assert ((s.game_home < s.n_fbs) | (s.game_away < s.n_fbs)).all()
    assert s.game_home.max() < s.n_teams and s.game_away.max() < s.n_teams
    # conference games are between two FBS teams of the same conference
    c = s.game_conf
    assert (s.team_conf[s.game_home[c]] == s.team_conf[s.game_away[c]]).all()
    assert (s.team_conf[s.game_home[c]] >= 0).all()
    # preseason: nothing played
    assert not s.game_played.any()
    # each FBS team has a full regular season (title games excluded)
    counts = np.bincount(np.concatenate([s.game_home, s.game_away]), minlength=s.n_teams)
    assert counts[: s.n_fbs].min() >= 11 and counts[: s.n_fbs].max() <= 13
    assert np.allclose(s.team_rating, s.team_off - s.team_def + s.team_st, atol=1e-5)
