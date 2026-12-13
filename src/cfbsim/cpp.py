"""Build and run the C++ simulator (cpp/) from Python.

    python -m cfbsim.cpp build          # configure + compile into build/cpp/
    python -m cfbsim.cpp info           # toolchain and build flags as JSON
    python -m cfbsim.cpp cuda-info      # CUDA program: nvcc flags and the GPU, as JSON

The CUDA program (cfbsim_cuda, Phase 3) is built by the same build() when
CMake finds nvcc; cuda_exe() returns None otherwise.

On Windows the MSVC compiler only works inside a "Developer" environment
(vcvars64.bat sets PATH, INCLUDE and LIB). build() finds Visual Studio with
vswhere, captures that environment once, and runs CMake + Ninja inside it, so
builds work from any terminal. Tests and the benchmark harness call build()
and exe() instead of hard-coding paths.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from cfbsim.data.cfbd import REPO_ROOT

SOURCE_DIR = REPO_ROOT / "cpp"
BUILD_DIR = REPO_ROOT / "build" / "cpp"
EXE_NAME = "cfbsim.exe" if os.name == "nt" else "cfbsim"
CUDA_EXE_NAME = "cfbsim_cuda.exe" if os.name == "nt" else "cfbsim_cuda"
NO_CUDA_DEVICE = 3  # cfbsim_cuda's exit code when there is no GPU or driver


class ToolchainError(RuntimeError):
    """MSVC, CMake or Ninja could not be found."""


def _registry_path() -> str:
    """PATH as stored in the registry (machine + user).

    A terminal opened before CMake/Ninja were installed has a stale PATH; the
    registry has the current one.
    """
    if os.name != "nt":
        return ""
    import winreg

    parts = []
    for root, key in ((winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                      (winreg.HKEY_CURRENT_USER, r"Environment")):
        try:
            with winreg.OpenKey(root, key) as k:
                parts.append(os.path.expandvars(winreg.QueryValueEx(k, "Path")[0]))
        except OSError:
            pass
    return os.pathsep.join(parts)


def _vcvars() -> Path | None:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return None
    out = subprocess.run(
        [str(vswhere), "-latest", "-products", "*",
         "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath"],
        capture_output=True, text=True, check=False).stdout.strip()
    if not out:
        return None
    bat = Path(out.splitlines()[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    return bat if bat.exists() else None


@functools.cache
def build_env() -> dict[str, str]:
    """Environment with the C++ compiler, CMake and Ninja on PATH."""
    env = dict(os.environ)
    if os.name == "nt":
        env["PATH"] = env.get("PATH", "") + os.pathsep + _registry_path()
        if not shutil.which("cl", path=env["PATH"]):
            bat = _vcvars()
            if bat is None:
                raise ToolchainError("MSVC not found: install Visual Studio 2022 Build Tools "
                                     "with the 'Desktop development with C++' workload")
            # Run vcvars64.bat, then print the resulting environment.
            out = subprocess.run(f'cmd /d /c ""{bat}" >nul && set"', env=env,
                                 capture_output=True, text=True, check=True).stdout
            env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    for tool in ("cmake", "ninja"):
        if not shutil.which(tool, path=env.get("PATH") or env.get("Path")):
            raise ToolchainError(f"{tool} not found on PATH")
    return env


def build_dir(build_type: str = "Release") -> Path:
    return BUILD_DIR if build_type == "Release" else BUILD_DIR.with_name(f"cpp-{build_type.lower()}")


def exe(build_type: str = "Release") -> Path:
    return build_dir(build_type) / EXE_NAME


def build(build_type: str = "Release", quiet: bool = True) -> Path:
    """Configure (first time) and compile. Ninja rebuilds only what changed."""
    env = build_env()
    bdir = build_dir(build_type)

    def step(cmd):
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE if quiet else None,
                           stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout or ''}")

    step(["cmake", "-S", str(SOURCE_DIR), "-B", str(bdir), "-G", "Ninja",
          f"-DCMAKE_BUILD_TYPE={build_type}"])
    step(["cmake", "--build", str(bdir)])
    return exe(build_type)


def run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run the built program. Extra kwargs go to subprocess.run."""
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    kwargs.setdefault("encoding", "utf-8")
    return subprocess.run([str(exe()), *args], **kwargs)


def cuda_exe(build_type: str = "Release") -> Path | None:
    """The built CUDA program, or None if it was not built (no CUDA Toolkit)."""
    path = build_dir(build_type) / CUDA_EXE_NAME
    return path if path.exists() else None


def run_cuda(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run the built CUDA program. Extra kwargs go to subprocess.run."""
    path = cuda_exe()
    if path is None:
        raise ToolchainError("cfbsim_cuda was not built: install the CUDA Toolkit, then build again")
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    kwargs.setdefault("encoding", "utf-8")
    return subprocess.run([str(path), *args], **kwargs)


def cuda_info() -> dict:
    """nvcc version and flags, and the GPU's properties (benchmarks record both)."""
    return {"build": json.loads(run_cuda(["--build-info"], check=True).stdout),
            "device": json.loads(run_cuda(["--device-info"], check=True).stdout)}


def build_info() -> dict:
    """Compiler, build type and flags, as recorded by CMake in the program."""
    r = run(["--build-info"], check=True)
    return json.loads(r.stdout)


def game_params(snapshot: str | Path | None = None) -> dict:
    """The C++ GameParams (defaults, or from a snapshot's meta) as a dict."""
    args = ["--game-params"] + (["--snapshot", str(snapshot)] if snapshot else [])
    return json.loads(run(args, check=True).stdout)


# ---------------------------------------------------------------- verification files
# Binary formats shared with cpp/src/verify.hpp (little-endian).

GAME_CASES_MAGIC = b"CFBGAME1"
GAME_RESULTS_MAGIC = b"CFBGRES1"
_PARAM_INTS = ("poss_min", "poss_max", "max_ot_rounds")
_PARAM_FLOATS = ("avg_off", "avg_def", "home_field", "fg_per_td", "min_expected",
                 "max_score_prob", "late_fg_prob", "ot_td_avg", "ot_fg_share", "two_pt_avg")


def write_game_cases(path: Path, params, home, away, neutral, draws) -> None:
    """Write games for `cfbsim --verify-games`.

    home, away: (n, 3) arrays of (off, def, st) ratings; neutral: (n,) bools;
    draws: (n, DrawLayout.size) uniforms in [0, 1)."""
    import struct

    import numpy as np

    home = np.asarray(home, dtype="<f8").reshape(-1, 3)
    away = np.asarray(away, dtype="<f8").reshape(-1, 3)
    n = len(home)
    draws = np.asarray(draws, dtype="<f8")
    draws = draws.reshape(n, -1) if n else draws.reshape(0, 0)  # -1 is ambiguous with no games
    neutral = np.asarray(neutral, dtype=bool).reshape(n)
    header = struct.pack("<8s4i10d", GAME_CASES_MAGIC, n,
                         *(getattr(params, k) for k in _PARAM_INTS),
                         *(getattr(params, k) for k in _PARAM_FLOATS))
    with open(path, "wb") as f:
        f.write(header)
        for col in (home[:, 0], home[:, 1], home[:, 2], away[:, 0], away[:, 1], away[:, 2]):
            f.write(np.ascontiguousarray(col).tobytes())
        f.write(np.ascontiguousarray(draws).tobytes())
        f.write(neutral.astype(np.uint8).tobytes())


def read_game_results(path: Path):
    """(n, 3) int array of (home_pts, away_pts, ot_rounds) from `cfbsim --verify-games`."""
    import numpy as np

    data = Path(path).read_bytes()
    if data[:8] != GAME_RESULTS_MAGIC:
        raise ValueError(f"{path}: not a game results file")
    n = int(np.frombuffer(data, "<i4", 1, 8)[0])
    cols = np.frombuffer(data, "<i4", 3 * n, 12).reshape(3, n)
    return cols.T.astype(np.int64)


def verify_games(params, home, away, neutral, draws, workdir: Path, impl: str = "cpp",
                 extra_args: tuple[str, ...] = ()):
    """Run the game model on exact draw lists; returns (n, 3) results.

    impl "cpp" runs cfbsim (CPU), "cuda" runs cfbsim_cuda (one GPU thread per game)."""
    workdir = Path(workdir)
    cases, results = workdir / "game_cases.bin", workdir / "game_results.bin"
    write_game_cases(cases, params, home, away, neutral, draws)
    runner = {"cpp": run, "cuda": run_cuda}[impl]
    r = runner(["--verify-games", str(cases), "--out", str(results), *extra_args])
    if r.returncode != 0:
        raise RuntimeError(f"{impl} --verify-games failed: {r.stderr.strip()}")
    return read_game_results(results)


SEASON_DRAWS_MAGIC = b"CFBSDRW1"
SEASON_RESULTS_MAGIC = b"CFBSRES1"
COUNT_FIELDS = ("wins_sum", "made_ccg", "conf_champ", "cfp", "bye", "title")


def write_season_draws(path: Path, league, season_draws) -> None:
    """Write a list of season_ref.SeasonDraws for `cfbsim --verify-seasons`."""
    import struct

    import numpy as np

    first = season_draws[0]
    k = first.games.shape[1]
    with open(path, "wb") as f:
        f.write(struct.pack("<8s6i", SEASON_DRAWS_MAGIC, len(season_draws), league.n_games,
                            league.n_conf, len(first.playoff), league.n_teams, k))
        for d in season_draws:
            for block in (d.games, d.ccg, d.playoff, d.tiebreak):
                f.write(np.ascontiguousarray(block, dtype="<f8").tobytes())


def read_season_results(path: Path) -> dict:
    """Per-season outcomes and Counts tallies from `cfbsim --verify-seasons`.

    Returns arrays reg_wins (S, n_teams), finalists (S, n_conf, 2), champions
    (S, n_conf), cfp_seeds (S, 12), champion (S,), plus n_sims and the
    COUNT_FIELDS tallies (n_teams,)."""
    import numpy as np

    data = Path(path).read_bytes()
    if data[:8] != SEASON_RESULTS_MAGIC:
        raise ValueError(f"{path}: not a season results file")
    s, n_teams, n_conf, field = (int(x) for x in np.frombuffer(data, "<i4", 4, 8))
    per = n_teams + 3 * n_conf + field + 1
    seasons = np.frombuffer(data, "<i4", s * per, 24).reshape(s, per).astype(np.int64)
    out, col = {}, 0
    for name, width, shape in (("reg_wins", n_teams, (n_teams,)), ("finalists", 2 * n_conf, (n_conf, 2)),
                               ("champions", n_conf, (n_conf,)), ("cfp_seeds", field, (field,)),
                               ("champion", 1, ())):
        out[name] = seasons[:, col:col + width].reshape((s, *shape))
        col += width
    tail = np.frombuffer(data, "<i8", 1 + 6 * n_teams, 24 + 4 * s * per)
    out["n_sims"] = int(tail[0])
    for i, name in enumerate(COUNT_FIELDS):
        out[name] = tail[1 + i * n_teams:1 + (i + 1) * n_teams].copy()
    return out


def verify_seasons(snapshot: str | Path, league, season_draws, rule: str, workdir: Path) -> dict:
    """Run the C++ season pipeline on exact SeasonDraws; returns read_season_results()."""
    workdir = Path(workdir)
    draws, results = workdir / "season_draws.bin", workdir / f"season_results_{rule}.bin"
    write_season_draws(draws, league, season_draws)
    r = run(["--snapshot", str(snapshot), "--verify-seasons", str(draws), "--rule", rule, "--out", str(results)])
    if r.returncode != 0:
        raise RuntimeError(f"cfbsim --verify-seasons failed: {r.stderr.strip()}")
    return read_season_results(results)


def dump_league(snapshot: str | Path, workdir: Path) -> dict:
    """The C++ League's derived tables (selection week, SOR benchmark, members)."""
    out = Path(workdir) / "league.json"
    r = run(["--snapshot", str(snapshot), "--dump-league", str(out)])
    if r.returncode != 0:
        raise RuntimeError(f"cfbsim --dump-league failed: {r.stderr.strip()}")
    return json.loads(out.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- fast mode

def read_counts_csv(path: Path) -> dict:
    """Raw tallies from `cfbsim --counts`: team names, n_sims, and one int64 array per column."""
    import csv

    import numpy as np

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {"team": [r["team"] for r in rows], "n_sims": int(rows[0]["n_sims"])}
    for col in ("wins_sum", "wins_sq_sum") + COUNT_FIELDS[1:]:
        out[col] = np.array([int(r[col]) for r in rows], dtype=np.int64)
    return out


def run_sims(snapshot: str | Path, n_sims: int, workdir: Path, seed: int = 1, rule: str = "sor",
             threads: int = 0, chunk: int = 256, home_field: float | None = None,
             season_out: bool = False, impl: str = "cpp", block: int | None = None,
             batch: int | None = None, extra_args: tuple[str, ...] = ()) -> dict:
    """Fast mode: run `cfbsim --sims` (impl "cpp") or `cfbsim_cuda --sims`
    (impl "cuda") and read back its outputs. threads/chunk apply to the CPU,
    block/batch to the GPU; both give the same seasons for the same seed.

    Returns {"counts": read_counts_csv(...), "counts_path": Path, "timing": dict,
    "odds": Path, "seasons": read_season_results(...) if season_out}."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    tag = f"{impl}_{n_sims}_{seed}_{rule}_{threads}_{chunk}_{block}_{batch}_{home_field}"
    paths = {k: workdir / f"{k}_{tag}.{ext}" for k, ext in
             (("counts", "csv"), ("odds", "csv"), ("timing", "json"), ("seasons", "bin"))}
    args = ["--snapshot", str(snapshot), "--sims", str(n_sims), "--seed", str(seed), "--rule", rule,
            "--counts", str(paths["counts"]), "--odds", str(paths["odds"]), "--timing", str(paths["timing"])]
    if impl == "cpp":
        args += ["--threads", str(threads), "--chunk", str(chunk)]
    elif impl == "cuda":
        args += ["--block", str(block)] if block is not None else []
        args += ["--batch", str(batch)] if batch is not None else []
    else:
        raise ValueError(f"unknown impl {impl!r}")
    if home_field is not None:
        args += ["--home-field", repr(float(home_field))]
    if season_out:
        args += ["--season-out", str(paths["seasons"])]
    args += list(extra_args)
    r = (run if impl == "cpp" else run_cuda)(args)
    if r.returncode != 0:
        name = "cfbsim" if impl == "cpp" else "cfbsim_cuda"
        raise RuntimeError(f"{name} --sims failed: {r.stderr.strip()}")
    out = {"counts": read_counts_csv(paths["counts"]), "counts_path": paths["counts"],
           "timing": json.loads(paths["timing"].read_text(encoding="utf-8")),
           "odds": paths["odds"]}
    if season_out:
        out["seasons"] = read_season_results(paths["seasons"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "info", "cuda-info"])
    ap.add_argument("--debug", action="store_true", help="Debug build instead of Release")
    args = ap.parse_args(argv)
    try:
        if args.command == "build":
            path = build("Debug" if args.debug else "Release", quiet=False)
            print(f"built {path}")
            cuda = cuda_exe("Debug" if args.debug else "Release")
            print(f"built {cuda}" if cuda else "CUDA program not built (nvcc not found)")
        elif args.command == "cuda-info":
            print(json.dumps(cuda_info(), indent=2))
        else:
            print(json.dumps(build_info(), indent=2))
    except ToolchainError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
