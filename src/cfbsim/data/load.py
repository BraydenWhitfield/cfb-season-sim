"""Load a season snapshot into NumPy arrays (struct-of-arrays layout).

Example:
    from cfbsim.data.load import load_snapshot
    snap = load_snapshot("data/snapshots/2025_A_w00")
    snap.game_home[0], snap.team_off[snap.game_home[0]]

Team ids index the team_* arrays; FBS teams are ids 0..n_fbs-1.
Conference ids index the conf_* arrays; non-FBS teams have team_conf == -1.
Unplayed games have played == False and scores of -1.
actual.json is deliberately NOT loaded here (validation data only).
save_snapshot() writes a Snapshot back to a folder (for modified or synthetic
leagues handed to the C++ program).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Snapshot:
    meta: dict
    # teams
    team_name: list[str]
    team_conf: np.ndarray       # int32, -1 for non-FBS
    team_is_fbs: np.ndarray     # bool
    team_off: np.ndarray        # float64, ~points scored per game
    team_def: np.ndarray        # float64, ~points allowed per game (lower is better)
    team_st: np.ndarray         # float64, special teams points
    team_rating: np.ndarray     # float64, off - def + st
    # conferences
    conf_name: list[str]
    conf_is_conference: np.ndarray  # bool (False for FBS Independents)
    conf_has_ccg: np.ndarray        # bool
    conf_ccg_neutral: np.ndarray    # bool (False: higher seed hosts; False if no title game)
    conf_ccg_week: np.ndarray       # int32, -1 if no title game
    conf_n_teams: np.ndarray        # int32, FBS members
    # games
    game_week: np.ndarray       # int32
    game_home: np.ndarray       # int32 team ids
    game_away: np.ndarray       # int32 team ids
    game_neutral: np.ndarray    # bool
    game_conf: np.ndarray       # bool, counts in conference standings
    game_played: np.ndarray     # bool, result fixed to real outcome
    game_home_pts: np.ndarray   # int32, -1 if unplayed
    game_away_pts: np.ndarray   # int32, -1 if unplayed

    @property
    def n_teams(self) -> int:
        return len(self.team_name)

    @property
    def n_fbs(self) -> int:
        return int(self.team_is_fbs.sum())

    @property
    def n_games(self) -> int:
        return len(self.game_home)

    @property
    def n_conf(self) -> int:
        return len(self.conf_name)


def _read(path: Path) -> dict[str, list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: [r[k] for r in rows] for k in rows[0]}


def _i(col):
    return np.array(col, dtype=np.int32)


def _f(col):
    return np.array(col, dtype=np.float64)


def _b(col):
    return np.array([c == "1" for c in col], dtype=bool)


def load_snapshot(path: str | Path) -> Snapshot:
    path = Path(path)
    t = _read(path / "teams.csv")
    c = _read(path / "conferences.csv")
    g = _read(path / "games.csv")
    if _i(t["team_id"]).tolist() != list(range(len(t["team_id"]))):
        raise ValueError("teams.csv team_id must be 0..n-1 in order")
    if _i(c["conf_id"]).tolist() != list(range(len(c["conf_id"]))):
        raise ValueError("conferences.csv conf_id must be 0..n-1 in order")
    return Snapshot(
        meta=json.loads((path / "meta.json").read_text(encoding="utf-8")),
        team_name=t["name"], team_conf=_i(t["conf_id"]), team_is_fbs=_b(t["is_fbs"]),
        team_off=_f(t["off"]), team_def=_f(t["def"]), team_st=_f(t["st"]),
        team_rating=_f(t["rating"]),
        conf_name=c["name"], conf_is_conference=_b(c["is_conference"]),
        conf_has_ccg=_b(c["has_ccg"]), conf_ccg_neutral=_b(c["ccg_neutral"]),
        conf_ccg_week=_i(c["ccg_week"]), conf_n_teams=_i(c["n_teams"]),
        game_week=_i(g["week"]), game_home=_i(g["home_id"]), game_away=_i(g["away_id"]),
        game_neutral=_b(g["neutral"]), game_conf=_b(g["conf_game"]),
        game_played=_b(g["played"]), game_home_pts=_i(g["home_pts"]),
        game_away_pts=_i(g["away_pts"]),
    )


def save_snapshot(snap: Snapshot, path: str | Path) -> Path:
    """Write a Snapshot back to a folder (inverse of load_snapshot).

    Used to hand modified or synthetic leagues to the C++ program, which reads
    snapshot folders. Floats are written with repr() so they read back exactly.
    The `conference` and `rating_source` columns are informational: the name is
    filled in from conf_name and the source is left empty."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    f = lambda x: repr(float(x))
    b = lambda x: "1" if x else "0"

    def write(name, header, rows):
        with open(path / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    write("teams.csv", ["team_id", "name", "conference", "conf_id", "is_fbs", "off", "def", "st", "rating",
                        "rating_source"],
          [[i, snap.team_name[i], snap.conf_name[c] if c >= 0 else "", int(c), b(snap.team_is_fbs[i]),
            f(snap.team_off[i]), f(snap.team_def[i]), f(snap.team_st[i]), f(snap.team_rating[i]), ""]
           for i, c in enumerate(snap.team_conf)])
    write("conferences.csv", ["conf_id", "name", "is_conference", "has_ccg", "ccg_week", "ccg_neutral", "n_teams"],
          [[i, snap.conf_name[i], b(snap.conf_is_conference[i]), b(snap.conf_has_ccg[i]),
            int(snap.conf_ccg_week[i]), (b(snap.conf_ccg_neutral[i]) if snap.conf_has_ccg[i] else "-1"),
            int(snap.conf_n_teams[i])] for i in range(snap.n_conf)])
    write("games.csv", ["game_id", "cfbd_id", "week", "home_id", "away_id", "neutral", "conf_game", "played",
                        "home_pts", "away_pts"],
          [[g, g, int(snap.game_week[g]), int(snap.game_home[g]), int(snap.game_away[g]),
            b(snap.game_neutral[g]), b(snap.game_conf[g]), b(snap.game_played[g]),
            int(snap.game_home_pts[g]), int(snap.game_away_pts[g])] for g in range(snap.n_games)])
    (path / "meta.json").write_text(json.dumps(snap.meta, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8", newline="\n")
    return path
