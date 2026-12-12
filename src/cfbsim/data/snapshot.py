"""Build a season snapshot: the flat team / game files every simulator reads.

Usage:
    python -m cfbsim.data.snapshot --year 2025 --ratings A [--as-of-week 0]

Reads only cached CFBD responses (run cfbsim.data.fetch first for the target
year AND the year before it, which is the tuning season).

Output: data/snapshots/<year>_<ratings>_w<week>/
    teams.csv        one row per team; FBS teams first (ids 0..n_fbs-1)
    games.csv        regular-season games, conference title games excluded
    conferences.csv  conferences and whether they hold a title game
    meta.json        ratings option + label, tuned parameters, counts
    actual.json      real outcomes (champions, CFP field) for VALIDATION ONLY;
                     simulators must never read this file

Rating options (see docs/ratings.md):
    A  prior-year final SP+, regressed toward the mean (preseason backtest)
    E  same-year final SP+ (hindsight; benchmarking only)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cfbsim.data.cfbd import REPO_ROOT, CFBDClient

SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshots"
LABELS = {
    "A": "Preseason backtest: prior-year final SP+, regressed toward the mean",
    "E": "HINDSIGHT RATINGS: benchmarking only, not a forecast",
}
NEW_TEAM_PERCENTILE = 10
INDEPENDENTS = "FBS Independents"


# ---------------------------------------------------------------- raw access

def _teams(client, year):
    return client.get("teams/fbs", year=year)


def _games(client, year, season_type):
    return client.get("games", year=year, seasonType=season_type, classification="fbs")


def _sp(client, year):
    """SP+ as ({team: (off, def, st)}, (avg_off, avg_def, avg_st))."""
    rows = client.get("ratings/sp", year=year)
    table, avg = {}, None
    for d in rows:
        vals = (d["offense"]["rating"], d["defense"]["rating"], d["specialTeams"]["rating"] or 0.0)
        if d["team"] == "nationalAverages":
            avg = vals
        else:
            table[d["team"]] = vals
    if avg is None:
        raise ValueError(f"no nationalAverages row in SP+ {year}")
    return table, avg


def _overall(v):
    off, dfn, st = v
    return off - dfn + st


def is_ccg(game, fbs_conf):
    """Conference title game: regular season, 'Championship' in the notes, both
    teams in the same FBS conference. (CFBD's conferenceGame flag is not
    consistent for these games across seasons, so it is not used.)"""
    conf_h = fbs_conf.get(game["homeTeam"])
    return (
        game["seasonType"] == "regular"
        and "Championship" in (game.get("notes") or "")
        and conf_h is not None
        and conf_h != INDEPENDENTS
        and conf_h == fbs_conf.get(game["awayTeam"])
    )


# ---------------------------------------------------------------- tuning

def tune_regression(prior_sp, games, fbs_conf):
    """Fit margin = k * (R_home - R_away) + hfa * (not neutral) on completed
    FBS-vs-FBS games, where R is the prior-year SP+ overall rating.
    k is the shrinkage factor; hfa is home field in points."""
    x, h, y = [], [], []
    for g in games:
        a, b = g["homeTeam"], g["awayTeam"]
        if not g["completed"] or a not in fbs_conf or b not in fbs_conf or is_ccg(g, fbs_conf):
            continue
        if a not in prior_sp or b not in prior_sp:
            continue
        x.append(_overall(prior_sp[a]) - _overall(prior_sp[b]))
        h.append(0.0 if g["neutralSite"] else 1.0)
        y.append(g["homePoints"] - g["awayPoints"])
    X = np.column_stack([x, h])
    y = np.asarray(y, dtype=float)
    (k, hfa), *_ = np.linalg.lstsq(X, y, rcond=None)
    rmse = float(np.sqrt(np.mean((y - X @ np.array([k, hfa])) ** 2)))
    return float(k), float(hfa), {"n_games": len(y), "rmse": rmse}


def shrink(table, avg, k):
    """Pull every component toward the national average by factor k."""
    return {
        t: tuple(avg[i] + k * (v[i] - avg[i]) for i in range(3)) for t, v in table.items()
    }


def fit_fcs_relative(ratings, avg, games, fbs_conf, hfa):
    """Shared non-FBS rating, relative to the national average, from completed
    FBS-vs-non-FBS games: R_opp = R_fbs + hfa * s - margin_fbs."""
    est = []
    for g in games:
        a, b = g["homeTeam"], g["awayTeam"]
        if not g["completed"] or ((a in fbs_conf) == (b in fbs_conf)):
            continue
        fbs_home = a in fbs_conf
        team = a if fbs_home else b
        if team not in ratings:
            continue
        s = 0 if g["neutralSite"] else (1 if fbs_home else -1)
        margin = (g["homePoints"] - g["awayPoints"]) * (1 if fbs_home else -1)
        est.append(_overall(ratings[team]) + hfa * s - margin)
    return float(np.mean(est)) - _overall(avg), len(est)


def split_relative(avg, rel):
    """(off, def, st) for a team `rel` points from average, split evenly."""
    return (avg[0] + rel / 2, avg[1] - rel / 2, 0.0)


# ---------------------------------------------------------------- build

def build(client, year, ratings="A", as_of_week=0):
    """Return the snapshot as plain Python structures (see write())."""
    if ratings not in LABELS:
        raise ValueError(f"ratings must be one of {sorted(LABELS)}")
    tune_year = year - 1

    # Tuning on (year-2 SP+) -> (year-1 results). Never touches `year`.
    tune_fbs = {t["school"]: t["conference"] for t in _teams(client, tune_year)}
    tune_games = _games(client, tune_year, "regular")
    tune_prior, tune_prior_avg = _sp(client, tune_year - 1)
    k, hfa, fit = tune_regression(tune_prior, tune_games, tune_fbs)

    if ratings == "A":
        tune_ratings = shrink(tune_prior, tune_prior_avg, k)
        fcs_rel, n_fcs = fit_fcs_relative(tune_ratings, tune_prior_avg, tune_games, tune_fbs, hfa)
        src_table, avg = _sp(client, year - 1)
        team_ratings = shrink(src_table, avg, k)
        src_name = "prior_sp"
    else:
        tune_final, tune_final_avg = _sp(client, tune_year)
        fcs_rel, n_fcs = fit_fcs_relative(tune_final, tune_final_avg, tune_games, tune_fbs, hfa)
        src_table, avg = _sp(client, year)
        team_ratings = dict(src_table)
        src_name = "final_sp"

    fbs_conf = {t["school"]: t["conference"] for t in _teams(client, year)}
    reg = _games(client, year, "regular")
    post = _games(client, year, "postseason")

    # New FBS teams: overall rating at the 10th percentile of FBS.
    known = [_overall(team_ratings[t]) for t in fbs_conf if t in team_ratings]
    new_rel = float(np.percentile(known, NEW_TEAM_PERCENTILE)) - _overall(avg)
    new_teams = sorted(t for t in fbs_conf if t not in team_ratings)

    # ---- teams: FBS sorted by name, then non-FBS opponents sorted by name
    fbs_names = sorted(fbs_conf)
    other_names = sorted(
        {g[side] for g in reg for side in ("homeTeam", "awayTeam")} - set(fbs_conf)
    )
    conf_names = sorted(set(fbs_conf.values()))
    conf_id = {c: i for i, c in enumerate(conf_names)}

    teams = []
    for name in fbs_names + other_names:
        if name in fbs_conf:
            if name in team_ratings:
                vals, source = team_ratings[name], src_name
            else:
                vals, source = split_relative(avg, new_rel), "new_fbs_default"
            conf, cid, is_fbs = fbs_conf[name], conf_id[fbs_conf[name]], 1
        else:
            vals, source = split_relative(avg, fcs_rel), "fcs_shared"
            conf, cid, is_fbs = "", -1, 0
        teams.append({
            "team_id": len(teams), "name": name, "conference": conf, "conf_id": cid,
            "is_fbs": is_fbs, "off": vals[0], "def": vals[1], "st": vals[2],
            "rating": _overall(vals), "rating_source": source,
        })
    tid = {t["name"]: t["team_id"] for t in teams}

    # ---- games: regular season minus conference title games and cancellations
    ccgs = [g for g in reg if is_ccg(g, fbs_conf)]
    ccg_by_conf = {}
    for g in ccgs:
        c = fbs_conf[g["homeTeam"]]
        if c in ccg_by_conf:
            raise ValueError(f"two title games found for {c}")
        ccg_by_conf[c] = g
    cancelled = [g for g in reg if not g["completed"]]
    games = []
    for g in sorted(reg, key=lambda g: (g["week"], g["id"])):
        if not g["completed"] or is_ccg(g, fbs_conf):
            continue
        played = g["week"] <= as_of_week
        games.append({
            "game_id": len(games), "cfbd_id": g["id"], "week": g["week"],
            "home_id": tid[g["homeTeam"]], "away_id": tid[g["awayTeam"]],
            "neutral": int(bool(g["neutralSite"])), "conf_game": int(bool(g["conferenceGame"])),
            "played": int(played),
            "home_pts": g["homePoints"] if played else -1,
            "away_pts": g["awayPoints"] if played else -1,
        })

    conferences = []
    for c in conf_names:
        ccg = ccg_by_conf.get(c)
        conferences.append({
            "conf_id": conf_id[c], "name": c, "is_conference": int(c != INDEPENDENTS),
            "has_ccg": int(ccg is not None), "ccg_week": ccg["week"] if ccg else -1,
            "ccg_neutral": int(bool(ccg["neutralSite"])) if ccg else -1,
            "n_teams": sum(1 for t in fbs_conf.values() if t == c),
        })

    meta = {
        "year": year, "ratings": ratings, "label": LABELS[ratings], "as_of_week": as_of_week,
        "rating_scale": "SP+ points: rating = off - def + st; off ~ points scored, def ~ points allowed",
        "national_average": {"off": avg[0], "def": avg[1], "st": avg[2]},
        "tuning": {
            "seasons": f"{tune_year - 1} SP+ -> {tune_year} results",
            "shrinkage_k": k, "home_field_pts": hfa, **fit,
            "applied_shrinkage": k if ratings == "A" else 1.0,
        },
        "fcs_shared": {"relative_to_average": fcs_rel, "n_games_fit": n_fcs},
        "new_fbs_default": {"percentile": NEW_TEAM_PERCENTILE, "relative_to_average": new_rel,
                            "teams": new_teams},
        "counts": {"teams": len(teams), "fbs_teams": len(fbs_names), "games": len(games),
                   "played_games": sum(g["played"] for g in games),
                   "conference_title_games_excluded": len(ccgs),
                   "cancelled_games_dropped": len(cancelled)},
        "last_regular_week": max(g["week"] for g in reg),
    }

    actual = _actual(client, year, ccg_by_conf, post)
    return {"teams": teams, "games": games, "conferences": conferences,
            "meta": meta, "actual": actual}


def _actual(client, year, ccg_by_conf, post):
    champs = {}
    for c, g in sorted(ccg_by_conf.items()):
        champs[c] = g["homeTeam"] if g["homePoints"] > g["awayPoints"] else g["awayTeam"]
    cfp_games = [g for g in post if (g.get("notes") or "").startswith("College Football Playoff")
                 and ("First Round" in g["notes"] or "Quarterfinal" in g["notes"])]
    field = sorted({g[s] for g in cfp_games for s in ("homeTeam", "awayTeam")})
    ranking = []
    weeks = client.get("rankings", year=year, seasonType="regular")
    for w in sorted(weeks, key=lambda w: w["week"], reverse=True):
        polls = [p for p in w["polls"] if p["poll"] == "Playoff Committee Rankings"]
        if polls:
            ranking = [{"rank": r["rank"], "team": r["school"]}
                       for r in sorted(polls[0]["ranks"], key=lambda r: r["rank"])]
            break
    title_games = [{"conference": c, "home": g["homeTeam"], "away": g["awayTeam"],
                    "home_pts": g["homePoints"], "away_pts": g["awayPoints"],
                    "neutral": bool(g["neutralSite"])}
                   for c, g in sorted(ccg_by_conf.items())]
    return {
        "note": "Real outcomes for validation only. Simulators must not read this file.",
        "conference_champions": champs,
        "conference_title_games": title_games,
        "cfp_field": field,
        "final_committee_ranking": ranking,
    }


# ---------------------------------------------------------------- output

def snapshot_dir(year, ratings, as_of_week, root=SNAPSHOT_DIR):
    return Path(root) / f"{year}_{ratings}_w{as_of_week:02d}"


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def write(snap, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "teams.csv", snap["teams"])
    _write_csv(out_dir / "games.csv", snap["games"])
    _write_csv(out_dir / "conferences.csv", snap["conferences"])
    for name in ("meta", "actual"):
        (out_dir / f"{name}.json").write_text(
            json.dumps(snap[name], indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--ratings", choices=sorted(LABELS), default="A")
    ap.add_argument("--as-of-week", type=int, default=0,
                    help="games in weeks <= this are fixed to real results (0 = preseason)")
    args = ap.parse_args()

    client = CFBDClient()
    snap = build(client, args.year, args.ratings, args.as_of_week)
    out = write(snap, snapshot_dir(args.year, args.ratings, args.as_of_week))
    m = snap["meta"]
    print(f"wrote {out}")
    print(f"  {m['label']}")
    print(f"  shrinkage k={m['tuning']['shrinkage_k']:.3f} (applied {m['tuning']['applied_shrinkage']:.3f}), "
          f"home field={m['tuning']['home_field_pts']:.2f} pts, tuning RMSE={m['tuning']['rmse']:.2f}")
    print(f"  FCS shared rating {m['fcs_shared']['relative_to_average']:+.1f} vs avg; "
          f"new FBS default {m['new_fbs_default']['relative_to_average']:+.1f} vs avg "
          f"{m['new_fbs_default']['teams']}")
    print(f"  {m['counts']}")
    if client.calls_made:
        print(f"  network calls: {client.calls_made}")


if __name__ == "__main__":
    main()
