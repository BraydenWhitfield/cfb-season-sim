"""C++ fast mode: Philox draws, integer thresholds, OpenMP threads.

1. Philox4x32-10 matches the published Random123 test vectors, in C++ and in
   the independent NumPy version (cfbsim.philox), and the two produce the same
   streams.
2. Exact: season_ref.simulate_season fed the same Philox numbers as doubles
   u * 2^-32 reproduces every C++ fast-mode season, because integer thresholds
   ceil(p * 2^32) decide exactly as the double comparisons do.
3. Results are identical for any thread count and chunk size.
4. Statistical: C++ fast mode matches the 1M-season NumPy reference odds, and
   a slightly wrong model (home field 3.5 instead of 4.0) is caught.
"""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from cfbsim import compare_odds, cpp, philox
from cfbsim.data.load import load_snapshot, save_snapshot
from cfbsim.game import GameParams
from cfbsim.season import odds_rows, write_csv
from cfbsim.season_ref import Counts, League, simulate_season
from test_cpp_season import FIELDS, synthetic_snapshot

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "snapshots" / "2025_A_w00"
REFERENCE = ROOT / "bench" / "results" / "odds_numpy_2025_A_w00_1M.csv"

# Random123 known-answer tests for philox4x32_10: (counter, key) -> output
KAT = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
     (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
]


# ---------------------------------------------------------------- 1. Philox

@pytest.mark.parametrize("ctr,key,want", KAT)
def test_philox_known_answers(cfbsim_exe, ctr, key, want):
    assert tuple(philox.philox4x32_10(np.array([ctr]), key)[0]) == want
    r = cpp.run(["--philox-block", ",".join(f"{x:x}" for x in ctr + key)], check=True)
    assert r.stdout.split() == [f"{x:08x}" for x in want]


@pytest.mark.parametrize("seed,season", [(1, 0), (7, 123_456), (2**40 + 5, 2**33 + 9)])
def test_streams_match(cfbsim_exe, seed, season):
    r = cpp.run(["--philox-stream", f"{seed},{season},103"], check=True)
    got = np.array([int(x) for x in r.stdout.split()], dtype=np.uint32)
    np.testing.assert_array_equal(got, philox.stream(seed, season, 103))
    # any window of the stream equals the same slice of the whole stream
    np.testing.assert_array_equal(philox.stream(seed, season, 50, first=37), got[37:87])


def test_integer_threshold_is_exact():
    """u < ceil(p * 2^32)  <=>  u * 2^-32 < p, at the boundary, for many p."""
    rng = np.random.default_rng(0)
    for p in list(rng.random(2000)) + [0.0, 0.5, 0.25 + 2**-40, 1 - 2**-53, 1.0]:
        t = math.ceil(p * 2**32)
        assert (t - 1) * 2**-32 < p or t == 0
        assert t * 2**-32 >= p


# ---------------------------------------------------------------- 2. exact vs Python

def assert_fast_matches_reference(snapshot, n, seed, tmp_path, rules=("sor", "losses"), home_field=None,
                                  threads=4, impl="cpp", **kwargs):
    snap = load_snapshot(snapshot)
    params = GameParams.from_meta(snap.meta, **({"home_field": home_field} if home_field is not None else {}))
    lg = League.from_snapshot(snap, params)
    for rule in rules:
        if impl == "cpp":
            kwargs = {"threads": threads, "chunk": 3, **kwargs}
        got = cpp.run_sims(snapshot, n, tmp_path, seed=seed, rule=rule, home_field=home_field, season_out=True,
                           impl=impl, **kwargs)["seasons"]
        counts = Counts.zeros(lg.n_teams)
        for s in range(n):
            want = simulate_season(lg, philox.fast_season_draws(lg, seed, s), rule)
            counts.add(want)
            for f in FIELDS:
                np.testing.assert_array_equal(got[f][s], getattr(want, f), err_msg=f"{rule} season {s} {f}")
            assert got["champion"][s] == want.champion, f"{rule} season {s} champion"
        for f in cpp.COUNT_FIELDS:
            np.testing.assert_array_equal(got[f], getattr(counts, f), err_msg=f"{rule} counts {f}")


def test_fast_mode_exact_2025(cfbsim_exe, tmp_path):
    assert_fast_matches_reference(SNAP, 30, seed=41, tmp_path=tmp_path)


def test_fast_mode_exact_with_home_field_override(cfbsim_exe, tmp_path):
    assert_fast_matches_reference(SNAP, 15, seed=42, tmp_path=tmp_path, rules=("sor",), home_field=2.25)


@pytest.mark.parametrize("seed,played_frac", [(1, 0.5), (2, 0.0)])
def test_fast_mode_exact_synthetic(cfbsim_exe, tmp_path, seed, played_frac):
    snap_dir = save_snapshot(synthetic_snapshot(seed, played_frac), tmp_path / "snap")
    assert_fast_matches_reference(snap_dir, 120, seed=43, tmp_path=tmp_path)


# ---------------------------------------------------------------- 3. threads

def test_identical_for_any_thread_count_and_chunk(cfbsim_exe, tmp_path):
    runs = [cpp.run_sims(SNAP, 3000, tmp_path, seed=44, threads=t, chunk=c, season_out=True)
            for t, c in ((1, 256), (2, 1), (7, 17), (20, 256), (20, 1))]
    assert [r["timing"]["threads"] for r in runs] == [1, 2, 7, 20, 20]
    for r in runs[1:]:
        for f in ("wins_sum", "wins_sq_sum") + cpp.COUNT_FIELDS[1:]:
            np.testing.assert_array_equal(r["counts"][f], runs[0]["counts"][f], err_msg=f)
        for f in FIELDS + ("champion",):
            np.testing.assert_array_equal(r["seasons"][f], runs[0]["seasons"][f], err_msg=f)


def test_schedule_warmup_and_pinning_do_not_change_results(cfbsim_exe, tmp_path):
    base = cpp.run_sims(SNAP, 1000, tmp_path / "a", seed=48, threads=4)["counts"]
    for i, extra in enumerate((["--schedule", "static"], ["--warmup", "300"], ["--pin", "0", "--threads", "1"],
                               ["--schedule", "static", "--chunk", "250"])):
        out = tmp_path / f"counts_{i}.csv"
        args = ["--snapshot", str(SNAP), "--sims", "1000", "--seed", "48", "--threads", "4", *extra,
                "--counts", str(out)]
        r = cpp.run(args)
        assert r.returncode == 0, (extra, r.stderr)
        got = cpp.read_counts_csv(out)
        for f in ("wins_sum", "wins_sq_sum") + cpp.COUNT_FIELDS[1:]:
            np.testing.assert_array_equal(got[f], base[f], err_msg=f"{extra} {f}")


def test_seed_changes_results(cfbsim_exe, tmp_path):
    a = cpp.run_sims(SNAP, 500, tmp_path, seed=1)["counts"]
    b = cpp.run_sims(SNAP, 500, tmp_path, seed=2)["counts"]
    assert not np.array_equal(a["title"], b["title"])
    assert a["n_sims"] == b["n_sims"] == 500


def test_counts_add_up(cfbsim_exe, tmp_path):
    r = cpp.run_sims(SNAP, 2000, tmp_path, seed=45)
    c, n = r["counts"], 2000
    assert c["cfp"].sum() == 12 * n and c["bye"].sum() == 4 * n and c["title"].sum() == n
    assert c["conf_champ"].sum() == 9 * n                   # 9 conferences crown a champion
    assert c["made_ccg"].sum() == 2 * 9 * n                 # all 9 have title games in 2025
    assert (c["wins_sq_sum"] >= c["wins_sum"]).all()
    t = r["timing"]
    assert t["impl"] == "cpp" and t["n_sims"] == n and t["sim_seconds"] > 0 and "openmp" in t["cxx_flags"]


def test_odds_csv_is_byte_identical_to_python_writer(cfbsim_exe, tmp_path):
    r = cpp.run_sims(SNAP, 3000, tmp_path, seed=46)
    lg = League.from_snapshot(load_snapshot(SNAP))
    c = r["counts"]
    counts = Counts(c["n_sims"], c["wins_sum"], c["made_ccg"], c["conf_champ"], c["cfp"], c["bye"], c["title"])
    write_csv(odds_rows(lg, counts), tmp_path / "python_odds.csv")
    assert r["odds"].read_bytes() == (tmp_path / "python_odds.csv").read_bytes()


# ---------------------------------------------------------------- 4. statistics

@pytest.fixture(scope="module")
def reference():
    return compare_odds.load(REFERENCE, 1_000_000)


def test_matches_numpy_reference_statistically(cfbsim_exe, tmp_path, reference):
    r = cpp.run_sims(SNAP, 200_000, tmp_path, seed=47)
    result = compare_odds.compare(reference, compare_odds.load(r["counts_path"]))
    assert result.passed, result.summary()
    assert len(result.tests) > 700
    z = np.array(result.z)
    assert abs(z.mean()) < 0.15 and 0.85 < z.std() < 1.15


def test_power_check_wrong_home_field_fails(cfbsim_exe, tmp_path, reference):
    r = cpp.run_sims(SNAP, 200_000, tmp_path, seed=47, home_field=3.5)
    result = compare_odds.compare(reference, compare_odds.load(r["counts_path"]))
    assert not result.passed
    assert result.max_abs_z > 10


def test_compare_tool_basics(tmp_path):
    assert compare_odds.bonferroni_z(0.05, 1) == pytest.approx(1.959964, abs=1e-5)
    assert compare_odds.bonferroni_z(0.01, 800) == pytest.approx(4.37, abs=0.01)
    ref = compare_odds.load(REFERENCE, 1_000_000)
    same = compare_odds.compare(ref, ref)
    assert same.passed and same.max_abs_z == 0.0
    with pytest.raises(ValueError, match="number of seasons"):
        compare_odds.load(REFERENCE)


def test_bad_fast_mode_arguments(cfbsim_exe):
    for args in (["--sims", "0"], ["--sims", "10", "--threads", "-1"], ["--sims", "10", "--chunk", "0"],
                 ["--sims", "ten"], ["--sims", "10", "--rule", "coinflip"], ["--sims", "10", "--schedule", "guided"],
                 ["--sims", "10", "--warmup", "-1"], ["--sims", "10", "--pin", "99"]):
        r = cpp.run(["--snapshot", str(SNAP), *args])
        assert r.returncode in (1, 2), args
        assert r.returncode == 2 or "rule must be" in r.stderr, (args, r.stderr)
