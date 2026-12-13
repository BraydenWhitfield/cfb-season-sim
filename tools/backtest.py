"""2025 backtest: preseason odds vs what actually happened.

Usage:
    python tools/backtest.py [--odds bench/results/odds_numpy_2025_A_w00_1M.csv]
                             [--actual data/snapshots/2025_A_w00/actual.json] [--markdown]

The odds are the 1M-season preseason run (option A ratings: 2024 final SP+,
shrunk; nothing from 2025 is used). actual.json holds the real outcome
(validation only; the simulators never read it). Reports:
  * CFP field: preseason top 12 by CFP odds vs the real field; each real CFP
    team's preseason odds and rank; Brier score vs a no-information baseline
    (every FBS team gets 12 / n_teams);
  * conference champions: each real champion's preseason title odds and rank in
    its conference; Brier score vs a baseline of 1 / conference size.
One season is one draw from the odds: the figures describe 2025, they do not
prove calibration.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(odds_path: Path, actual_path: Path):
    with open(odds_path, newline="", encoding="utf-8") as f:
        odds = {r["team"]: r for r in csv.DictReader(f)}
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    return odds, actual


def brier(pairs) -> float:
    pairs = list(pairs)
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def analyse(odds: dict, actual: dict) -> dict:
    teams = list(odds)
    p_cfp = {t: float(odds[t]["p_cfp"]) for t in teams}
    field = set(actual["cfp_field"])
    missing = field - set(teams)
    if missing:
        raise SystemExit(f"CFP teams missing from the odds file: {sorted(missing)}")
    by_cfp = sorted(teams, key=lambda t: -p_cfp[t])
    rank_cfp = {t: i + 1 for i, t in enumerate(by_cfp)}
    top12 = set(by_cfp[:12])
    base = 12 / len(teams)
    b_model = brier((p_cfp[t], t in field) for t in teams)
    b_base = brier((base, t in field) for t in teams)

    conf_members = defaultdict(list)
    for t in teams:
        conf_members[odds[t]["conference"]].append(t)
    champs = []
    pairs_model, pairs_base = [], []
    for conf, champ in sorted(actual["conference_champions"].items()):
        members = conf_members[conf]
        ranked = sorted(members, key=lambda t: -float(odds[t]["p_conf"]))
        champs.append({"conference": conf, "champion": champ, "p_conf": float(odds[champ]["p_conf"]),
                       "rank": ranked.index(champ) + 1, "members": len(members),
                       "favorite": ranked[0], "p_favorite": float(odds[ranked[0]]["p_conf"])})
        for t in members:
            pairs_model.append((float(odds[t]["p_conf"]), t == champ))
            pairs_base.append((1 / len(members), t == champ))
    bc_model, bc_base = brier(pairs_model), brier(pairs_base)
    return {
        "n_teams": len(teams),
        "top12_overlap": len(top12 & field),
        "top12_missed": sorted(field - top12, key=lambda t: rank_cfp[t]),
        "top12_extra": sorted(top12 - field, key=lambda t: rank_cfp[t]),
        "field": sorted(({"team": t, "p_cfp": p_cfp[t], "rank": rank_cfp[t]} for t in field),
                        key=lambda r: r["rank"]),
        "expected_from_field": sum(p_cfp[t] for t in field),
        "cfp_brier": b_model, "cfp_brier_base": b_base, "cfp_skill": 1 - b_model / b_base,
        "champions": champs,
        "champ_favorites": sum(c["rank"] == 1 for c in champs),
        "conf_brier": bc_model, "conf_brier_base": bc_base, "conf_skill": 1 - bc_model / bc_base,
    }


def report(r: dict, markdown: bool) -> str:
    pct = lambda p: f"{100 * p:.1f}%"
    lines = [f"CFP field: preseason top 12 by CFP odds contains {r['top12_overlap']}/12 of the real field",
             f"  real field missed by the top 12: {', '.join(r['top12_missed'])}",
             f"  in the top 12 but not the field: {', '.join(r['top12_extra'])}",
             f"  sum of preseason CFP odds over the real field: {r['expected_from_field']:.2f} of 12",
             f"  Brier {r['cfp_brier']:.4f} vs {r['cfp_brier_base']:.4f} no-information baseline "
             f"(skill {r['cfp_skill']:+.0%}), {r['n_teams']} FBS teams",
             f"Conference champions: {r['champ_favorites']}/{len(r['champions'])} were the preseason favorite",
             f"  Brier {r['conf_brier']:.4f} vs {r['conf_brier_base']:.4f} baseline 1/size "
             f"(skill {r['conf_skill']:+.0%})"]
    if markdown:
        lines += ["", "| Real CFP team | Preseason CFP odds | Preseason rank |", "|---|---|---|"]
        lines += [f"| {f['team']} | {pct(f['p_cfp'])} | {f['rank']} |" for f in r["field"]]
        lines += ["", "| Conference | Champion | Preseason title odds | Rank in conference | Preseason favorite |",
                  "|---|---|---|---|---|"]
        lines += [f"| {c['conference']} | {c['champion']} | {pct(c['p_conf'])} | {c['rank']} of {c['members']} | "
                  f"{c['favorite']} ({pct(c['p_favorite'])}) |" for c in r["champions"]]
    else:
        lines += ["", "real CFP teams (preseason CFP odds, rank):"]
        lines += [f"  {f['team']:20s} {pct(f['p_cfp']):>6s}  #{f['rank']}" for f in r["field"]]
        lines += ["", "conference champions (preseason title odds, rank in conference; favorite):"]
        lines += [f"  {c['conference']:18s} {c['champion']:18s} {pct(c['p_conf']):>6s}  {c['rank']}/{c['members']}"
                  f"  ({c['favorite']} {pct(c['p_favorite'])})" for c in r["champions"]]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="2025 backtest: preseason odds vs real outcome")
    ap.add_argument("--odds", default=str(ROOT / "bench" / "results" / "odds_numpy_2025_A_w00_1M.csv"))
    ap.add_argument("--actual", default=str(ROOT / "data" / "snapshots" / "2025_A_w00" / "actual.json"))
    ap.add_argument("--markdown", action="store_true", help="tables as Markdown")
    args = ap.parse_args()
    odds, actual = load(Path(args.odds), Path(args.actual))
    print(report(analyse(odds, actual), args.markdown))


if __name__ == "__main__":
    main()
