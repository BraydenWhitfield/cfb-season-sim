"""Regression tests for the committee-rule validation (docs/cfp_validation.md).
If a rule or the snapshot builder changes these numbers, the doc must change too."""

import json
from pathlib import Path

import pytest

from cfbsim.data.load import load_snapshot
from cfbsim.season_ref import League
from cfbsim.validate_cfp import real_title_games, replay, tiebreaker_check

SNAPS = Path(__file__).resolve().parents[1] / "data" / "snapshots"


def load(name):
    path = SNAPS / name
    if not path.exists():
        pytest.skip(f"{name} not built")
    actual = json.loads((path / "actual.json").read_text(encoding="utf-8"))
    return League.from_snapshot(load_snapshot(path)), actual


@pytest.mark.parametrize("name,rule,field,top12,mae", [
    ("2024_A_w15", "sor", 10, 11, 3.4),
    ("2024_A_w15", "losses", 11, 10, 4.6),
    ("2025_A_w15", "sor", 10, 10, 2.9),
    ("2025_A_w15", "losses", 10, 11, 4.5),
])
def test_documented_validation_numbers(name, rule, field, top12, mae):
    lg, actual = load(name)
    r = replay(lg, actual, rule)
    assert (r.field_overlap, r.top12_overlap) == (field, top12)
    assert r.top25_mae == pytest.approx(mae, abs=0.05)
    assert len(r.field) == 12 and len(set(r.field)) == 12


def test_documented_misses_2024_sor():
    lg, actual = load("2024_A_w15")
    r = replay(lg, actual, "sor")
    assert r.missing == ["Clemson", "SMU"] and r.extra == ["Army", "BYU"]


@pytest.mark.parametrize("name,hits", [("2024_A_w15", 9), ("2025_A_w15", 5)])
def test_tiebreaker_reproduces_title_games(name, hits):
    lg, actual = load(name)
    assert tiebreaker_check(lg, actual)[:2] == (hits, 9)


def test_real_title_games_mapping():
    lg, actual = load("2025_A_w15")
    tg = real_title_games(lg, actual)
    sec = lg.conf_names.index("SEC")
    assert lg.names[tg.champions[sec]] == "Georgia"
    assert (tg.champions >= 0).sum() == 9
    sbc = lg.conf_names.index("Sun Belt")
    assert tg.host_is_seed1[sbc] and not tg.host_is_seed1[sec]


def test_replay_requires_all_games_played():
    lg, actual = load("2025_A_w00")
    with pytest.raises(RuntimeError, match="selection week"):
        replay(lg, actual, "sor")
