"""The C++ snapshot loader must read exactly what the Python loader reads.

Builds cpp/ once per test session (skipped if no C++ toolchain is installed),
runs `cfbsim --dump-snapshot`, and compares every array to load_snapshot()
with ==: doubles must be bit-identical, not just close.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cfbsim import cpp
from cfbsim.data.cfbd import REPO_ROOT
from cfbsim.data.load import load_snapshot

SNAPSHOTS = sorted(p for p in (REPO_ROOT / "data" / "snapshots").iterdir() if (p / "meta.json").exists())
FIELDS = [
    "team_name", "team_conf", "team_is_fbs", "team_off", "team_def", "team_st", "team_rating",
    "conf_name", "conf_is_conference", "conf_has_ccg", "conf_ccg_neutral", "conf_ccg_week", "conf_n_teams",
    "game_week", "game_home", "game_away", "game_neutral", "game_conf", "game_played",
    "game_home_pts", "game_away_pts",
]


@pytest.fixture(scope="session")
def cfbsim_exe():
    try:
        return cpp.build()
    except cpp.ToolchainError as e:
        pytest.skip(f"C++ toolchain not available: {e}")


def dump(snapshot: Path, tmp_path: Path) -> dict:
    out = tmp_path / "dump.json"
    r = cpp.run(["--snapshot", str(snapshot), "--dump-snapshot", str(out)])
    assert r.returncode == 0, r.stderr
    return json.loads(out.read_text(encoding="utf-8"))


def copy_snapshot(tmp_path: Path, name: str = "2025_A_w15") -> Path:
    dst = tmp_path / name
    shutil.copytree(REPO_ROOT / "data" / "snapshots" / name, dst)
    return dst


def rewrite_csv(path: Path, edit) -> None:
    """Read a snapshot CSV, let `edit(rows)` change it, write it back the way snapshot.py does."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    edit(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def assert_fails(snapshot: Path, *fragments: str) -> None:
    r = cpp.run(["--snapshot", str(snapshot)])
    assert r.returncode == 1, r.stdout
    for frag in fragments:
        assert frag in r.stderr, r.stderr


@pytest.mark.parametrize("snapshot", SNAPSHOTS, ids=[p.name for p in SNAPSHOTS])
def test_matches_python_loader(cfbsim_exe, snapshot, tmp_path):
    py = load_snapshot(snapshot)
    c = dump(snapshot, tmp_path)

    for f in FIELDS:
        want = getattr(py, f)
        got = c[f]
        if isinstance(want, list):
            assert got == want, f
        else:
            got = np.array(got, dtype=want.dtype)
            assert got.shape == want.shape, f
            assert np.array_equal(got, want), f  # exact, including doubles

    m = py.meta
    assert c["year"] == m["year"]
    assert c["ratings"] == m["ratings"]
    assert c["label"] == m["label"]
    assert c["as_of_week"] == m["as_of_week"]
    assert c["avg_off"] == m["national_average"]["off"]
    assert c["avg_def"] == m["national_average"]["def"]
    assert c["avg_st"] == m["national_average"]["st"]
    assert c["home_field_pts"] == m["tuning"]["home_field_pts"]
    assert c["last_regular_week"] == m["last_regular_week"]
    assert c["n_fbs"] == py.n_fbs


def test_summary_line(cfbsim_exe):
    r = cpp.run(["--snapshot", str(REPO_ROOT / "data" / "snapshots" / "2025_A_w15")])
    assert r.returncode == 0, r.stderr
    assert "Preseason backtest" in r.stdout
    assert "230 teams (136 FBS), 11 conferences, 879 games" in r.stdout


def test_quoted_names_and_utf8(cfbsim_exe, tmp_path):
    snap = copy_snapshot(tmp_path)

    def edit(rows):
        rows[0]["name"] = 'Air Force, "Falcons"'   # csv module quotes this
        rows[1]["name"] = "San José State"          # non-ASCII passes through
    rewrite_csv(snap / "teams.csv", edit)

    c = dump(snap, tmp_path)
    assert c["team_name"][:2] == ['Air Force, "Falcons"', "San José State"]
    assert c["team_name"] == load_snapshot(snap).team_name


def test_crlf_line_endings(cfbsim_exe, tmp_path):
    snap = copy_snapshot(tmp_path)
    for name in ("teams.csv", "conferences.csv", "games.csv"):
        p = snap / name
        p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    c = dump(snap, tmp_path)
    py = load_snapshot(REPO_ROOT / "data" / "snapshots" / "2025_A_w15")
    assert c["team_name"] == py.team_name
    assert c["game_away_pts"] == py.game_away_pts.tolist()


def test_rejects_bad_number(cfbsim_exe, tmp_path):
    snap = copy_snapshot(tmp_path)
    rewrite_csv(snap / "teams.csv", lambda rows: rows[4].update(off="abc"))
    # row 4 is on line 6 (line 1 is the header)
    assert_fails(snap, "teams.csv line 6, column 'off'", "'abc'")


def test_rejects_unknown_team(cfbsim_exe, tmp_path):
    snap = copy_snapshot(tmp_path)
    rewrite_csv(snap / "games.csv", lambda rows: rows[10].update(away_id="999"))
    assert_fails(snap, "games.csv row 10", "away_id = 999")


def test_rejects_ids_out_of_order(cfbsim_exe, tmp_path):
    snap = copy_snapshot(tmp_path)
    rewrite_csv(snap / "conferences.csv", lambda rows: rows[2].update(conf_id="7"))
    assert_fails(snap, "conferences.csv", "conf_id must be 0..n-1")


def test_rejects_wrong_field_count(cfbsim_exe, tmp_path):
    snap = copy_snapshot(tmp_path)
    p = snap / "games.csv"
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[3] = lines[3].rstrip("\n") + ",extra\n"
    p.write_text("".join(lines), encoding="utf-8", newline="")
    assert_fails(snap, "games.csv line 4", "expected 10 fields, found 11")


def test_rejects_missing_meta_key(cfbsim_exe, tmp_path):
    snap = copy_snapshot(tmp_path)
    meta = json.loads((snap / "meta.json").read_text(encoding="utf-8"))
    del meta["tuning"]["home_field_pts"]
    (snap / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert_fails(snap, "no key 'home_field_pts'")


def test_rejects_missing_folder(cfbsim_exe, tmp_path):
    assert_fails(tmp_path / "nope", "not a snapshot folder")


def test_bad_arguments(cfbsim_exe):
    assert cpp.run([]).returncode == 2
    assert cpp.run(["--bogus"]).returncode == 2
    assert cpp.run(["--snapshot"]).returncode == 2


def test_build_info_records_flags(cfbsim_exe):
    info = cpp.build_info()
    assert info["compiler"].startswith("MSVC")
    assert info["build_type"] == "Release"
    assert "/fp:precise" in info["cxx_flags"] and "/O2" in info["cxx_flags"]
