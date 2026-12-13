# CFB Season Simulator

A Monte Carlo college football season simulator that estimates conference title
and College Football Playoff odds, built three times to measure speedups:

1. **Python / NumPy**: vectorized baseline (Phase 1)
2. **C++ / OpenMP**: multithreaded CPU (Phase 2)
3. **CUDA**: GPU, RTX 4050 Laptop (Phase 3)

All versions must produce statistically matching results. See
[docs/design.md](docs/design.md) for the Phase 1 design.

## Setup (Windows, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env   # then add your CFBD API key
pytest
python -m cfbsim.data.fetch --year 2024 --year 2025   # API calls only the first time (cached)
python -m cfbsim.data.snapshot --year 2025 --ratings A # season files -> data/snapshots/
python -m cfbsim.season --snapshot data/snapshots/2025_A_w00 --sims 100000  # odds table
python bench/run_bench.py [--impl cpp]                                     # benchmarks (~30-45 min, plugged in)
python -m cfbsim.cpp build                                                 # C++ version -> build/cpp/cfbsim.exe
build\cpp\cfbsim.exe --snapshot data\snapshots\2025_A_w00 --sims 1000000 --odds odds.csv --counts counts.csv  # all cores
python -m cfbsim.compare_odds --ref bench\results\odds_numpy_2025_A_w00_1M.csv --ref-sims 1000000 --cand counts.csv
python -m cfbsim.cpp cuda-info                                             # CUDA program (built if nvcc is found): flags + GPU
```

The C++ version needs Visual Studio 2022 Build Tools, CMake and Ninja; see
[docs/cpp.md](docs/cpp.md). The CUDA version also needs the CUDA Toolkit 13.1; see
[docs/cuda.md](docs/cuda.md).

Snapshot file format: [docs/snapshot_format.md](docs/snapshot_format.md).
Ratings and hindsight-leakage notes: [docs/ratings.md](docs/ratings.md).
Game model: [docs/game_model.md](docs/game_model.md). Season rules (tiebreakers, CFP): [docs/season_rules.md](docs/season_rules.md).
NumPy baseline design and verification: [docs/numpy_baseline.md](docs/numpy_baseline.md).
C++ simulator (toolchain, verification, Philox fast mode, OpenMP): [docs/cpp.md](docs/cpp.md).
Benchmark results: [docs/benchmarks.md](docs/benchmarks.md) (NumPy baseline 2,066 seasons/s; C++ 3,716 single thread, 38,581 on 20 threads = 18.7x).

## Layout

```
src/cfbsim/        simulator package
  data/            CFBD client (cached) and snapshot builder
cpp/               C++ simulator (CMake project); cpp/cuda/ is the CUDA simulator
tests/             pytest suite
bench/             benchmark harness; results/ holds recorded numbers
data/raw/          cached API responses (git-ignored)
data/snapshots/    season files shared by the Python, C++ and CUDA versions
docs/              design notes, CFP rule, benchmark write-ups
```
