"""Compare the game model against real 2025 FBS-vs-FBS results.

Usage:
    python tools/calibrate_game.py [--reps 30] [--seed 1]

Needs the 2025_E_w00 snapshot and the cached CFBD 2025 games and betting lines
(python -m cfbsim.data.fetch --year 2025, plus lines: 1 call). Uses hindsight
(option E) ratings on purpose: this measures the game model's randomness, not
forecast quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cfbsim.data.cfbd import CFBDClient
from cfbsim.data.load import load_snapshot
from cfbsim.game import GameParams, Team, matchup_expected_points, simulate_game

SNAP = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "2025_E_w00"


def actual_2025():
    c = CFBDClient(api_key="")  # cache only
    fbs = {t["school"] for t in c.get("teams/fbs", year=2025)}
    reg = c.get("games", year=2025, seasonType="regular", classification="fbs")
    games = [g for g in reg if g["completed"] and g["homeTeam"] in fbs and g["awayTeam"] in fbs
             and "Championship" not in (g["notes"] or "")]
    pts = np.array([p for g in games for p in (g["homePoints"], g["awayPoints"])])
    ot = np.mean([len(g["homeLineScores"] or []) > 4 for g in games])
    lines = {d["id"]: d for d in c.get("lines", year=2025, seasonType="regular")}
    resid, tot = [], []
    for g in games:
        ls = lines.get(g["id"], {}).get("lines", [])
        spreads = [l["spread"] for l in ls if l["spread"] is not None]
        totals = [l["overUnder"] for l in ls if l["overUnder"] is not None]
        if spreads:  # spread is home-relative, negative favours home
            resid.append(g["homePoints"] - g["awayPoints"] + float(np.median(spreads)))
        if totals:
            tot.append(g["homePoints"] + g["awayPoints"] - float(np.median(totals)))
    return {"games": len(games), "pts": pts.mean(), "margin_sd": np.std(resid),
            "total_sd": np.std(tot), "ot": ot}


def model(reps, seed):
    s = load_snapshot(SNAP)
    params = GameParams.from_meta(s.meta)
    teams = [Team(s.team_off[i], s.team_def[i], s.team_st[i]) for i in range(s.n_teams)]
    games = np.flatnonzero((s.game_home < s.n_fbs) & (s.game_away < s.n_fbs))
    rng = np.random.default_rng(seed)
    pts, rm, rt, ot, em, m = [], [], [], [], [], []
    for _ in range(reps):
        for g in games:
            h, a, neutral = teams[s.game_home[g]], teams[s.game_away[g]], bool(s.game_neutral[g])
            r = simulate_game(h, a, rng, neutral, params)
            eh, ea = matchup_expected_points(h, a, neutral, params)
            pts += [r.home_pts, r.away_pts]
            rm.append(r.home_pts - r.away_pts - (eh - ea))
            rt.append(r.home_pts + r.away_pts - (eh + ea))
            ot.append(r.ot_rounds > 0)
            em.append(eh - ea)
            m.append(r.home_pts - r.away_pts)
    return {"games": len(games) * reps, "pts": np.mean(pts), "margin_sd": np.std(rm),
            "total_sd": np.std(rt), "ot": np.mean(ot), "slope": np.polyfit(em, m, 1)[0],
            "params": params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    act, mod = actual_2025(), model(args.reps, args.seed)
    print(f"model params: {mod['params']}\n")
    print(f"{'':34s}{'model':>10s}{'2025 actual':>14s}")
    print(f"{'games':34s}{mod['games']:>10d}{act['games']:>14d}")
    print(f"{'points per team':34s}{mod['pts']:>10.2f}{act['pts']:>14.2f}")
    print(f"{'margin noise SD (vs spread)':34s}{mod['margin_sd']:>10.2f}{act['margin_sd']:>14.2f}")
    print(f"{'total noise SD (vs over/under)':34s}{mod['total_sd']:>10.2f}{act['total_sd']:>14.2f}")
    print(f"{'overtime rate':34s}{mod['ot']:>10.2%}{act['ot']:>14.2%}")
    print(f"{'slope: margin on expected margin':34s}{mod['slope']:>10.3f}{'':>14s}")


if __name__ == "__main__":
    main()
