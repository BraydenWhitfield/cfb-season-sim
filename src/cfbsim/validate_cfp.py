"""Validate the committee stand-in rules against real CFP selections.

Replays a real season (all regular-season games played, real conference title
game results) through the selection rules and compares the result with the
real CFP field and final committee ranking (actual.json). No randomness.

Usage:
    python -m cfbsim.validate_cfp data/snapshots/2024_A_w15 [more snapshots...]

The snapshots must be built "as of" the selection week, so every counted game
is played. Rule choice is made on 2024 only; 2025 is reported, never tuned on.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cfbsim.data.load import load_snapshot
from cfbsim.season_ref import (RULES, League, TitleGames, committee_ranking, compute_records,
                               conference_standings, regular_season, select_cfp)


@dataclass
class Replay:
    rule: str
    ranking: list[int]       # FBS team ids, best first
    field: list[int]         # 12 ids, seed order
    field_overlap: int       # real CFP teams in our field
    missing: list[str]       # real CFP teams we left out
    extra: list[str]         # teams we included that weren't in
    top12_overlap: int       # our top 12 vs committee top 12
    top25_mae: float         # mean |our rank - committee rank| over the committee's top 25
    seeds_match: int         # positions equal to straight seeding by the real ranking


def _no_play(*args):
    raise RuntimeError("snapshot must be built as of the selection week (all games played)")


def _real_results(league: League):
    if not league.game_played.all():
        _no_play()
    hp, ap = regular_season(league, None, _no_play)
    return compute_records(league, hp, ap)


def real_title_games(league: League, actual: dict) -> TitleGames:
    ids = {n: i for i, n in enumerate(league.names)}
    conf_ids = {n: i for i, n in enumerate(league.conf_names)}
    c = league.n_conf
    tg = TitleGames(np.full((c, 2), -1), np.full(c, -1), np.full(c, -1), np.full(c, -1),
                    np.zeros(c, bool))
    for g in actual["conference_title_games"]:
        k = conf_ids[g["conference"]]
        h, a = ids[g["home"]], ids[g["away"]]
        w, l = (h, a) if g["home_pts"] > g["away_pts"] else (a, h)
        tg.finalists[k] = (h, a)                 # "seed 1" = listed home team (the host)
        tg.host_is_seed1[k] = not g["neutral"]
        tg.winner[k], tg.loser[k], tg.champions[k] = w, l, w
    return tg


def replay(league: League, actual: dict, rule: str) -> Replay:
    rec = _real_results(league)
    tg = real_title_games(league, actual)
    tiebreak = np.zeros(league.n_teams)
    # conferences that crown a champion without a title game: our standings decide
    for c in range(league.n_conf):
        if league.conf_crowns[c] and tg.champions[c] < 0:
            tg.champions[c] = conference_standings(league, rec, c, tiebreak)[0]
    ranking = committee_ranking(league, rec, tg, tiebreak, rule)
    field = select_cfp(ranking, tg.champions)

    ids = {n: i for i, n in enumerate(league.names)}
    real_field = {ids[n] for n in actual["cfp_field"]}
    real_rank = [ids[r["team"]] for r in actual["final_committee_ranking"]]
    pos = {t: i for i, t in enumerate(ranking)}
    real_seeds = [t for t in real_rank if t in real_field]   # straight seeding by real ranking
    name = lambda ts: sorted(league.names[t] for t in ts)
    return Replay(
        rule=rule, ranking=ranking, field=field,
        field_overlap=len(real_field & set(field)),
        missing=name(real_field - set(field)), extra=name(set(field) - real_field),
        top12_overlap=len(set(ranking[:12]) & set(real_rank[:12])),
        top25_mae=float(np.mean([abs(pos[t] - i) for i, t in enumerate(real_rank[:25])])),
        seeds_match=sum(a == b for a, b in zip(field, real_seeds)),
    )


def tiebreaker_check(league: League, actual: dict) -> tuple[int, int, list[str]]:
    """How many real title-game matchups our standings rules reproduce."""
    rec = _real_results(league)
    conf_ids = {n: i for i, n in enumerate(league.conf_names)}
    hits, misses = 0, []
    for g in actual["conference_title_games"]:
        order = conference_standings(league, rec, conf_ids[g["conference"]], np.zeros(league.n_teams))
        ours = {league.names[t] for t in order[:2]}
        if ours == {g["home"], g["away"]}:
            hits += 1
        else:
            misses.append(f"{g['conference']}: real {g['home']} v {g['away']}, "
                          f"ours {' v '.join(league.names[t] for t in order[:2])}")
    return hits, len(actual["conference_title_games"]), misses


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snapshots", nargs="+")
    args = ap.parse_args()
    for path in args.snapshots:
        snap = load_snapshot(path)
        actual = json.loads((Path(path) / "actual.json").read_text(encoding="utf-8"))
        league = League.from_snapshot(snap)
        print(f"\n=== {snap.meta['year']}  ({snap.meta['label']})")
        hits, n, misses = tiebreaker_check(league, actual)
        print(f"title-game matchups reproduced by our tiebreakers: {hits}/{n}")
        for m in misses:
            print(f"   {m}")
        for rule in RULES:
            r = replay(league, actual, rule)
            print(f"rule={rule:7s} field {r.field_overlap}/12  top-12 overlap {r.top12_overlap}/12  "
                  f"top-25 mean rank error {r.top25_mae:.1f}  seeds matching {r.seeds_match}/12")
            print(f"   left out: {', '.join(r.missing) or '-'}")
            print(f"   added:    {', '.join(r.extra) or '-'}")
            print(f"   our top 12: {', '.join(league.names[t] for t in r.ranking[:12])}")


if __name__ == "__main__":
    main()
