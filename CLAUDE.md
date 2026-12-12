# CFB Season Simulator (Python -> C++ -> CUDA)

Goal: A Monte Carlo college football season simulator that estimates conference
title and College Football Playoff odds by simulating the season millions of times,
then speeds it up in stages: Python/NumPy baseline -> C++ with OpenMP -> CUDA on GPU.
The main deliverable is a fair benchmark: speedups vs a vectorized NumPy baseline,
the effect of each optimization, and proof that all versions give statistically
matching results.

Data: CollegeFootballData.com API (key in .env as CFBD_API_KEY, never committed),
for schedules, results, and team ratings.

Hardware: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Windows. CUDA toolkit not
installed yet; we'll set it up at the CUDA phase. Benchmarks should run plugged in,
repeated several times, reporting the median.

Repo: https://github.com/BraydenWhitfield/cfb-season-sim.git

Working style:
- I'm a student building this to learn GPU programming for systems/hardware roles.
- Explain concepts and your plan before writing code. Keep steps small.
- I write the core simulation logic and the CUDA kernels myself. You set up
  tooling, tests, benchmarks, and data loading, review my code, and give hints
  when I ask. Don't write those core pieces unless I explicitly ask.
- Record benchmark numbers (time, simulations/sec, hardware) for every version.

Git:
- Always work on a feature branch and open a pull request into main; never commit
  directly to main. I review and merge PRs myself.
- Commit messages describe the change only.
