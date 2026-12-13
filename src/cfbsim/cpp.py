"""Build and run the C++ simulator (cpp/) from Python.

    python -m cfbsim.cpp build          # configure + compile into build/cpp/
    python -m cfbsim.cpp info           # toolchain and build flags as JSON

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
    draws = np.asarray(draws, dtype="<f8").reshape(n, -1)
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


def verify_games(params, home, away, neutral, draws, workdir: Path):
    """Run the C++ game model on exact draw lists; returns (n, 3) results."""
    workdir = Path(workdir)
    cases, results = workdir / "game_cases.bin", workdir / "game_results.bin"
    write_game_cases(cases, params, home, away, neutral, draws)
    r = run(["--verify-games", str(cases), "--out", str(results)])
    if r.returncode != 0:
        raise RuntimeError(f"cfbsim --verify-games failed: {r.stderr.strip()}")
    return read_game_results(results)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "info"])
    ap.add_argument("--debug", action="store_true", help="Debug build instead of Release")
    args = ap.parse_args(argv)
    try:
        if args.command == "build":
            path = build("Debug" if args.debug else "Release", quiet=False)
            print(f"built {path}")
        else:
            print(json.dumps(build_info(), indent=2))
    except ToolchainError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
