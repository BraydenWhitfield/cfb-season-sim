"""tools/backtest.py on a tiny hand-made league and on the real 2025 files."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import backtest  # noqa: E402


def _odds(rows):
    return {t: {"team": t, "conference": c, "p_cfp": str(cfp), "p_conf": str(conf)} for t, c, cfp, conf in rows}


def test_perfect_and_baseline_scores():
    # 24 teams in 2 conferences; the field is the first 12, champions A0 and B0.
    rows = [(f"{c}{i}", c, 1.0 if i < 6 else 0.0, 1.0 if i == 0 else 0.0) for c in "AB" for i in range(12)]
    actual = {"cfp_field": [t for t, _, cfp, _ in rows if cfp == 1.0],
              "conference_champions": {"A": "A0", "B": "B0"}}
    r = backtest.analyse(_odds(rows), actual)
    assert r["top12_overlap"] == 12 and r["cfp_brier"] == 0 and r["cfp_skill"] == 1
    assert r["champ_favorites"] == 2 and r["conf_skill"] == 1
    assert r["cfp_brier_base"] == pytest.approx(0.25)          # 12/24 for everyone
    assert r["conf_brier_base"] == pytest.approx((1 / 12) * (11 / 12))


def test_real_2025_backtest_matches_docs():
    odds = ROOT / "bench" / "results" / "odds_numpy_2025_A_w00_1M.csv"
    actual = ROOT / "data" / "snapshots" / "2025_A_w00" / "actual.json"
    if not actual.exists():
        pytest.skip("snapshot not built")
    r = backtest.analyse(*backtest.load(odds, actual))
    assert r["top12_overlap"] == 7 and r["champ_favorites"] == 2
    assert round(r["cfp_skill"], 2) == 0.33 and round(r["conf_skill"], 2) == -0.02
