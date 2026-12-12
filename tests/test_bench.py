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
