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
python -m cfbsim.data.fetch --year 2025   # ~7 API calls first time, 0 after (cached)
```

## Layout

```
src/cfbsim/        simulator package
  data/            CFBD client (cached) and snapshot builder
tests/             pytest suite
bench/             benchmark harness; results/ holds recorded numbers
data/raw/          cached API responses (git-ignored)
data/snapshots/    season files shared by the Python, C++ and CUDA versions
docs/              design notes, CFP rule, benchmark write-ups
```
