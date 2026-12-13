"""Benchmark harness smoke test (quick suite into a temporary folder)."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("psutil")


def test_quick_suite_writes_csv_and_run_record(tmp_path):
    if not (ROOT / "data" / "snapshots" / "2025_A_w00").exists():
        pytest.skip("snapshot not built")
    subprocess.run([sys.executable, str(ROOT / "bench" / "run_bench.py"), "--suite", "quick",
                    "--results", str(tmp_path)], check=True, capture_output=True, cwd=ROOT)
    rows = list(csv.DictReader(open(tmp_path / "benchmarks.csv", encoding="utf-8")))
    assert [r["suite"] for r in rows] == ["quick", "stages"]
    assert float(rows[0]["seasons_per_s"]) > 0 and rows[0]["implementation"] == "numpy"
    assert rows[0]["repeats"] == "2" and rows[0]["pinned_cpu"] == "0"
    record = json.loads(next((tmp_path / "runs").glob("*.json")).read_text(encoding="utf-8"))
    for key in ("cpu", "ram_gib", "python", "numpy", "plugged_in", "commit", "dirty"):
        assert key in record["machine"]
    stages = record["measurements"][-1]["stages"]
    assert set(stages) == {"regular season", "records", "standings", "title games",
                           "committee ranking", "cfp field", "playoff"}


def test_quick_cpp_suite(tmp_path, cfbsim_exe):
    if not (ROOT / "data" / "snapshots" / "2025_A_w00").exists():
        pytest.skip("snapshot not built")
    subprocess.run([sys.executable, str(ROOT / "bench" / "run_bench.py"), "--suite", "quick", "--impl", "cpp",
                    "--cooldown", "0", "--results", str(tmp_path)], check=True, capture_output=True, cwd=ROOT)
    rows = list(csv.DictReader(open(tmp_path / "benchmarks.csv", encoding="utf-8")))
    assert [r["suite"] for r in rows] == ["quick-1t", "quick-all"]
    one, many = rows
    assert one["implementation"] == "cpp" and one["threads"] == "1" and one["pinned_cpu"] == "0"
    assert int(many["threads"]) > 1 and many["pinned_cpu"] == ""   # multi-threaded runs are not pinned
    assert one["compiler"].startswith("MSVC") and float(one["wall_s"]) > float(one["median_s"])
    assert float(many["seasons_per_s"]) > float(one["seasons_per_s"])
    record = json.loads(next((tmp_path / "runs").glob("*_cpp.json")).read_text(encoding="utf-8"))
    assert "openmp" in record["machine"]["cpp_build"]["cxx_flags"]


def test_quick_cuda_suite(tmp_path, cfbsim_cuda_exe):
    if not (ROOT / "data" / "snapshots" / "2025_A_w00").exists():
        pytest.skip("snapshot not built")
    subprocess.run([sys.executable, str(ROOT / "bench" / "run_bench.py"), "--suite", "quick", "--impl", "cuda",
                    "--gpu-cooldown", "0", "--results", str(tmp_path)], check=True, capture_output=True, cwd=ROOT)
    rows = list(csv.DictReader(open(tmp_path / "benchmarks.csv", encoding="utf-8")))
    assert [r["suite"] for r in rows] == ["quick", "quick-cold"]
    warm, cold = rows
    assert warm["implementation"] == "cuda" and warm["pinned_cpu"] == "" and warm["threads"] == ""
    assert warm["compiler"].startswith("nvcc") and warm["gpu"]
    # end-to-end (median_s) includes the kernels; the whole process (wall_s) includes everything
    assert 0 < float(warm["kernel_s"]) <= float(warm["median_s"]) < float(warm["wall_s"])
    assert float(cold["kernel_s"]) <= float(cold["median_s"]) < float(cold["wall_s"])
    record = json.loads(next((tmp_path / "runs").glob("*_cuda.json")).read_text(encoding="utf-8"))
    m = record["measurements"][0]
    assert m["block"] > 0 and m["launches"] == 1 and len(m["kernel_s"]) == 2
    assert "--fmad=false" in record["machine"]["cuda"]["build"]["cuda_flags"]


def test_old_results_file_is_migrated(tmp_path):
    """A benchmarks.csv with the original columns gains the new ones; NumPy rows get threads = 1."""
    sys.path.insert(0, str(ROOT / "bench"))
    import run_bench

    old = run_bench.CSV_FIELDS[: run_bench.CSV_FIELDS.index("numpy") + 1]
    path = tmp_path / "benchmarks.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=old, lineterminator="\n")
        w.writeheader()
        w.writerow({k: ("numpy" if k == "implementation" else "x") for k in old})
    run_bench.append_rows(path, [{"implementation": "cpp", "threads": 20, "compiler": "MSVC"}])
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert list(rows[0]) == run_bench.CSV_FIELDS
    assert rows[0]["threads"] == "1" and rows[0]["timestamp"] == "x"
    assert rows[1]["implementation"] == "cpp" and rows[1]["threads"] == "20"
