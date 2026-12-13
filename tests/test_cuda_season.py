"""GPU fast mode (cfbsim_cuda --sims, cpp/cuda/run_gpu.cu) vs the C++ fast mode
and season_ref.

The GPU uses the same Philox streams and integer thresholds as the C++ fast
mode, so it must reproduce it season for season, and its tallies exactly. The
C++ fast mode is itself exact against season_ref (tests/test_cpp_fast.py); one
test here checks the GPU against season_ref directly too.

Skipped without the CUDA Toolkit or a GPU."""

import dataclasses
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cfbsim import compare_odds, cpp
from cfbsim.data.load import load_snapshot, save_snapshot
from cfbsim.season import odds_rows, write_csv
from cfbsim.season_ref import Counts, League
from test_cpp_fast import REFERENCE, SNAP, assert_fast_matches_reference
from test_cpp_season import FIELDS, synthetic_snapshot

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "data" / "snapshots"
ALL_COUNTS = ("wins_sum", "wins_sq_sum") + cpp.COUNT_FIELDS[1:]


def assert_same_as_cpp(snapshot, n, seed, tmp_path, rule="sor", home_field=None, **gpu):
    """Every season and every tally identical to the C++ fast mode."""
    c = cpp.run_sims(snapshot, n, tmp_path / "cpp", seed=seed, rule=rule, home_field=home_field, season_out=True)
    g = cpp.run_sims(snapshot, n, tmp_path / "gpu", seed=seed, rule=rule, home_field=home_field, season_out=True,
                     impl="cuda", **gpu)
    for f in FIELDS + ("champion",):
        np.testing.assert_array_equal(g["seasons"][f], c["seasons"][f], err_msg=f"{rule} {f}")
    for f in ALL_COUNTS:
        np.testing.assert_array_equal(g["counts"][f], c["counts"][f], err_msg=f"{rule} counts {f}")
    assert g["counts"]["n_sims"] == c["counts"]["n_sims"] == n
    assert g["counts_path"].read_bytes() == c["counts_path"].read_bytes()
    assert g["odds"].read_bytes() == c["odds"].read_bytes()
    return g


# ---------------------------------------------------------------- 1. exact vs C++ and season_ref

@pytest.mark.parametrize("rule", ["sor", "losses"])
def test_same_seasons_as_cpp_2025(cfbsim_cuda_exe, tmp_path, rule):
    assert_same_as_cpp(SNAP, 5000, 41, tmp_path, rule=rule)


@pytest.mark.parametrize("name", ["2025_A_w15", "2025_E_w00", "2024_A_w15", "2024_E_w15"])
def test_same_seasons_as_cpp_other_snapshots(cfbsim_cuda_exe, tmp_path, name):
    """Week-15 snapshots have every regular-season game played (fixed results)."""
    assert_same_as_cpp(SNAPSHOTS / name, 2000, 5, tmp_path)


def test_same_seasons_as_cpp_home_field_override(cfbsim_cuda_exe, tmp_path):
    assert_same_as_cpp(SNAP, 2000, 42, tmp_path, home_field=2.25)


@pytest.mark.parametrize("seed,played_frac", [(1, 0.5), (2, 0.0), (3, 1.0)])
@pytest.mark.parametrize("rule", ["sor", "losses"])
def test_same_seasons_as_cpp_synthetic(cfbsim_cuda_exe, tmp_path, seed, played_frac, rule):
    """Tie-heavy leagues (integer ratings): every tiebreak key, conferences with
    and without title games, too small to crown a champion, independents."""
    snap_dir = save_snapshot(synthetic_snapshot(seed, played_frac), tmp_path / "snap")
    assert_same_as_cpp(snap_dir, 3000, 43, tmp_path, rule=rule)


@pytest.mark.parametrize("rule", ["sor", "losses"])
def test_same_seasons_as_cpp_every_rating_tied(cfbsim_cuda_exe, tmp_path, rule):
    """All ratings equal: SOR and rating tie often, so the random tiebreak
    decides standings and rankings (the only test that reaches that key in the
    committee ranking)."""
    snap = load_snapshot(SNAP)
    mod = dataclasses.replace(snap, team_rating=np.zeros(snap.n_teams))
    assert_same_as_cpp(save_snapshot(mod, tmp_path / "snap"), 3000, 35, tmp_path, rule=rule)


def test_exact_vs_season_ref(cfbsim_cuda_exe, tmp_path):
    """Directly against the Python reference, on the same Philox numbers."""
    assert_fast_matches_reference(SNAP, 20, seed=41, tmp_path=tmp_path, impl="cuda")
    snap_dir = save_snapshot(synthetic_snapshot(1, 0.5), tmp_path / "snap")
    assert_fast_matches_reference(snap_dir, 60, seed=43, tmp_path=tmp_path, impl="cuda")


# ---------------------------------------------------------------- 2. launch configuration

def test_identical_for_any_block_and_batch(cfbsim_cuda_exe, tmp_path):
    """Block size and batch size decide only which thread runs which season and
    in which launch; results must not change. Includes one-season batches, a
    batch smaller than a block, partial last blocks and batches."""
    runs = [cpp.run_sims(SNAP, 3001, tmp_path / f"{b}_{k}", seed=44, impl="cuda", block=b, batch=k,
                         season_out=True)
            for b, k in ((128, 65536), (32, 1), (64, 777), (256, 100), (512, 3001), (32, 31))]
    assert [r["timing"]["launches"] for r in runs] == [1, 3001, 4, 31, 1, 97]
    for r in runs[1:]:
        for f in ALL_COUNTS:
            np.testing.assert_array_equal(r["counts"][f], runs[0]["counts"][f], err_msg=f)
        for f in FIELDS + ("champion",):
            np.testing.assert_array_equal(r["seasons"][f], runs[0]["seasons"][f], err_msg=f)


def test_warmup_does_not_change_results(cfbsim_cuda_exe, tmp_path):
    a = cpp.run_sims(SNAP, 1000, tmp_path / "a", seed=48, impl="cuda")["counts"]
    b = cpp.run_sims(SNAP, 1000, tmp_path / "b", seed=48, impl="cuda", extra_args=("--warmup", "500"))["counts"]
    for f in ALL_COUNTS:
        np.testing.assert_array_equal(a[f], b[f], err_msg=f)


def test_seed_changes_results(cfbsim_cuda_exe, tmp_path):
    a = cpp.run_sims(SNAP, 500, tmp_path, seed=1, impl="cuda")["counts"]
    b = cpp.run_sims(SNAP, 500, tmp_path, seed=2, impl="cuda")["counts"]
    assert not np.array_equal(a["title"], b["title"])


def test_counts_add_up_and_timing(cfbsim_cuda_exe, tmp_path):
    r = cpp.run_sims(SNAP, 2000, tmp_path, seed=45, impl="cuda", batch=700)
    c, n = r["counts"], 2000
    assert c["cfp"].sum() == 12 * n and c["bye"].sum() == 4 * n and c["title"].sum() == n
    assert c["conf_champ"].sum() == 9 * n and c["made_ccg"].sum() == 2 * 9 * n
    assert (c["wins_sq_sum"] >= c["wins_sum"]).all()
    t = r["timing"]
    assert t["impl"] == "cuda" and t["n_sims"] == n and t["launches"] == 3 and t["block"] == 128
    assert 0 < t["kernel_seconds"] <= t["sim_seconds"]
    assert t["registers_per_thread"] > 0 and t["local_bytes_per_thread"] > 0 and 0 < t["theoretical_occupancy"] <= 1
    assert t["device"]["warp_size"] == 32 and "--fmad=false" in t["cuda_flags"]
    # Round 3: the kernel is capped at 64 registers, so 8 blocks of 128 fit on an SM.
    assert t["registers_per_thread"] <= 64 and t["theoretical_occupancy"] >= 0.66


def test_odds_csv_is_byte_identical_to_python_writer(cfbsim_cuda_exe, tmp_path):
    r = cpp.run_sims(SNAP, 3000, tmp_path, seed=46, impl="cuda")
    lg = League.from_snapshot(load_snapshot(SNAP))
    c = r["counts"]
    counts = Counts(c["n_sims"], c["wins_sum"], c["made_ccg"], c["conf_champ"], c["cfp"], c["bye"], c["title"])
    write_csv(odds_rows(lg, counts), tmp_path / "python_odds.csv")
    assert r["odds"].read_bytes() == (tmp_path / "python_odds.csv").read_bytes()


# ---------------------------------------------------------------- 3. statistics

@pytest.fixture(scope="module")
def reference():
    return compare_odds.load(REFERENCE, 1_000_000)


def test_matches_numpy_reference_statistically(cfbsim_cuda_exe, tmp_path, reference):
    r = cpp.run_sims(SNAP, 200_000, tmp_path, seed=47, impl="cuda")
    result = compare_odds.compare(reference, compare_odds.load(r["counts_path"]))
    assert result.passed, result.summary()
    assert len(result.tests) > 700
    z = np.array(result.z)
    assert abs(z.mean()) < 0.15 and 0.85 < z.std() < 1.15


def test_power_check_wrong_home_field_fails(cfbsim_cuda_exe, tmp_path, reference):
    r = cpp.run_sims(SNAP, 200_000, tmp_path, seed=47, impl="cuda", home_field=3.5)
    result = compare_odds.compare(reference, compare_odds.load(r["counts_path"]))
    assert not result.passed
    assert result.max_abs_z > 10


def test_1m_counts_identical_to_committed_cpp_run(cfbsim_cuda_exe, tmp_path):
    """The committed C++ 1M run (seed 1, bench/results) reproduced byte for byte."""
    r = cpp.run_sims(SNAP, 1_000_000, tmp_path, seed=1, impl="cuda")
    assert r["counts_path"].read_bytes() == (ROOT / "bench/results/counts_cpp_2025_A_w00_1M.csv").read_bytes()
    assert r["odds"].read_bytes() == (ROOT / "bench/results/odds_cpp_2025_A_w00_1M.csv").read_bytes()


# ---------------------------------------------------------------- 4. compute-sanitizer

def sanitizer():
    root = os.environ.get("CUDA_PATH")
    path = Path(root) / "compute-sanitizer" / "compute-sanitizer.exe" if root else None
    return str(path) if path and path.exists() else shutil.which("compute-sanitizer")


@pytest.mark.parametrize("tool,sims,batch", [("racecheck", 256, 256), ("memcheck", 1000, 300),
                                             ("synccheck", 256, 256), ("initcheck", 256, 256)])
def test_compute_sanitizer(cfbsim_cuda_exe, tool, sims, batch):
    """racecheck: no shared-memory data races; memcheck: no out-of-bounds or
    misaligned accesses; synccheck: barriers used correctly; initcheck: no reads
    of uninitialized GPU memory."""
    exe = sanitizer()
    if exe is None:
        pytest.skip("compute-sanitizer not found")
    r = subprocess.run([exe, "--tool", tool, "--error-exitcode", "9", str(cfbsim_cuda_exe),
                        "--snapshot", str(SNAP), "--sims", str(sims), "--batch", str(batch)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]


# ---------------------------------------------------------------- 5. bad input

@pytest.mark.parametrize("extra", [["--block", "100"], ["--block", "0"], ["--block", "2048"], ["--batch", "0"],
                                   ["--rule", "coin"], ["--sims", "0"], ["--home-field", "x"], ["--seed", "-1"]])
def test_bad_arguments(cfbsim_cuda_exe, extra):
    args = ["--snapshot", str(SNAP), "--sims", "10", *extra]
    assert cpp.run_cuda(args).returncode == 2, extra


def test_sims_needs_snapshot(cfbsim_cuda_exe):
    assert cpp.run_cuda(["--sims", "10"]).returncode == 2


def test_league_too_large_is_rejected(cfbsim_cuda_exe, tmp_path):
    """The per-thread scratch has fixed sizes (league_gpu.cuh, 256 teams); a
    bigger league gets a clear error instead of a memory fault."""
    big = tmp_path / "big"
    shutil.copytree(SNAP, big)
    teams = big / "teams.csv"
    n = len(teams.read_text(encoding="utf-8").splitlines()) - 1
    with teams.open("a", encoding="utf-8", newline="\n") as f:
        for i in range(n, 300):  # extra non-FBS teams
            f.write(f"{i},Extra {i},,-1,0,13.0,40.0,0.0,-27.0,fcs_shared\n")
    r = cpp.run_cuda(["--snapshot", str(big), "--sims", "10"])
    assert r.returncode == 1 and "league too large for the GPU build: teams = 300 > 256" in r.stderr, r.stderr
