"""Benchmark harness for the season simulator.

Usage (run plugged in, from the repo root):
    python bench/run_bench.py                    # full NumPy suite (~30 min)
    python bench/run_bench.py --suite quick      # smoke test (seconds)

Each measurement runs in a fresh worker process:
    * load the snapshot (timed separately);
    * one untimed warm-up batch;
    * the timed run (fast mode, `cfbsim.season.run`);
    * peak memory = the process's peak working set.

Results:
    bench/results/benchmarks.csv       one row per measurement (appended)
    bench/results/runs/<stamp>.json    everything: all timings, stages, machine info
    bench/results/odds_numpy_<snapshot>_<sims>.csv   odds from the largest run, the
                                       reference later versions must match statistically

Full suite, in order:
    1. batch sweep    250..4000 seasons per batch, 50k seasons, 3 repeats; the fastest is used below
    2. repeats        200k seasons x 5 (median, min, max)
    3. single 1M      1,000,000 seasons once (also the 1M point of the size sweep); saves odds
    4. size sweep     1k, 10k (5 repeats), 100k (3 repeats) seasons
    5. stages         one instrumented 50k run: time per pipeline stage
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
DEFAULT_SNAPSHOT = ROOT / "data" / "snapshots" / "2025_A_w00"
IMPLEMENTATION = "numpy"
CSV_FIELDS = ["timestamp", "implementation", "suite", "snapshot", "rule", "sims", "batch",
              "repeats", "median_s", "min_s", "max_s", "seasons_per_s", "peak_mem_mib",
              "pinned_cpu", "plugged_in", "power_plan", "cpu", "commit", "dirty",
              "python", "numpy"]


# ---------------------------------------------------------------- worker (one measurement)

def worker(args) -> None:
    import numpy as np
    import psutil

    if args.pin is not None:
        psutil.Process().cpu_affinity([args.pin])
    sys.path.insert(0, str(ROOT / "src"))
    from cfbsim.data.load import load_snapshot
    from cfbsim.season import odds_rows, run, write_csv
    from cfbsim.season_ref import League

    t0 = time.perf_counter()
    league = League.from_snapshot(load_snapshot(args.snapshot))
    load_s = time.perf_counter() - t0

    run(league, min(args.batch, 1000), seed=args.seed + 1, rule=args.rule, batch=args.batch)  # warm-up

    stages = {} if args.stages else None
    t0 = time.perf_counter()
    counts = run(league, args.sims, seed=args.seed, rule=args.rule, batch=args.batch, stages=stages)
    seconds = time.perf_counter() - t0

    if args.odds_out:
        write_csv(odds_rows(league, counts), args.odds_out)
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", None) or mem.rss
    print(json.dumps({"seconds": seconds, "load_seconds": load_s, "peak_mem_mib": peak / 2**20,
                      "stages": stages, "numpy": np.__version__}))


def measure(snapshot, sims, batch, seed, rule, pin, stages=False, odds_out=None) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--snapshot", str(snapshot),
           "--sims", str(sims), "--batch", str(batch), "--seed", str(seed), "--rule", rule]
    if pin is not None:
        cmd += ["--pin", str(pin)]
    if stages:
        cmd.append("--stages")
    if odds_out:
        cmd += ["--odds-out", str(odds_out)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- machine info

def _cmd(args) -> str | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20,
                              cwd=ROOT).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def machine_info() -> dict:
    import numpy as np
    import psutil

    battery = psutil.sensors_battery()
    plan = _cmd(["powercfg", "/getactivescheme"]) if sys.platform == "win32" else None
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        blas = f"{blas.get('name')} {blas.get('version', '')}".strip()
    except Exception:  # noqa: BLE001 - older NumPy: not essential
        blas = None
    freq = psutil.cpu_freq()
    return {
        "cpu": _cpu_name(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(),
        "cpu_max_mhz": round(freq.max) if freq else None,
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": _cmd(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": blas,
        "plugged_in": None if battery is None else bool(battery.power_plugged),
        "power_plan": plan.split("(")[-1].rstrip(")") if plan and "(" in plan else plan,
        "commit": _cmd(["git", "rev-parse", "--short", "HEAD"]),
        "dirty": bool(_cmd(["git", "status", "--porcelain", "--untracked-files=no"])),
    }


# ---------------------------------------------------------------- keep awake

def keep_awake(on: bool) -> None:
    """Stop Windows from idling into sleep / Modern Standby during a run.
    (A first run lost a measurement to Modern Standby; closing the lid still sleeps.)"""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x1, 0x2
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


# ---------------------------------------------------------------- driver

def summarize(times) -> dict:
    return {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times),
            "repeats": len(times)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark the NumPy season simulator.")
    sub = ap.add_subparsers(dest="cmd")
    w = sub.add_parser("worker")
    w.add_argument("--snapshot", required=True)
    w.add_argument("--sims", type=int, required=True)
    w.add_argument("--batch", type=int, required=True)
    w.add_argument("--seed", type=int, default=1)
    w.add_argument("--rule", default="sor")
    w.add_argument("--pin", type=int)
    w.add_argument("--stages", action="store_true")
    w.add_argument("--odds-out")
    ap.add_argument("--suite", choices=["full", "quick"], default="full")
    ap.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rule", default="sor")
    ap.add_argument("--pin", type=int, default=0,
                    help="logical CPU to pin to (-1: no pinning). CPU 0 is a performance core "
                         "on Intel hybrid CPUs")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--steps", default="1,2,3,4,5",
                    help="full-suite steps to run, e.g. 2 (repeats only)")
    ap.add_argument("--batch", type=int, help="batch size when step 1 is skipped")
    args = ap.parse_args()
    if args.cmd == "worker":
        return worker(args)

    pin = None if args.pin < 0 else args.pin
    info = machine_info()
    if info["plugged_in"] is False:
        print("WARNING: running on battery; benchmarks should run plugged in.", file=sys.stderr)
    if info["dirty"]:
        print("WARNING: uncommitted changes; results are tied to a modified tree.", file=sys.stderr)
    results = Path(args.results)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    snap_name = Path(args.snapshot).name
    rows, record = [], {"timestamp": stamp, "implementation": IMPLEMENTATION, "machine": info,
                        "snapshot": snap_name, "rule": args.rule, "seed": args.seed,
                        "pinned_cpu": pin, "measurements": []}

    def go(suite, sims, batch, repeats, stages=False, odds_out=None):
        times, last = [], None
        for i in range(repeats):
            last = measure(args.snapshot, sims, batch, args.seed + 1000 * i, args.rule, pin,
                           stages, odds_out if i == 0 else None)
            times.append(last["seconds"])
            print(f"  {suite:12s} sims={sims:>9,} batch={batch:>5} run {i + 1}/{repeats}: "
                  f"{last['seconds']:8.2f} s  ({sims / last['seconds']:,.0f} seasons/s, "
                  f"peak {last['peak_mem_mib']:.0f} MiB)", flush=True)
        s = summarize(times)
        m = {"suite": suite, "sims": sims, "batch": batch, "times_s": times, **s,
             "seasons_per_s": sims / s["median_s"], "peak_mem_mib": last["peak_mem_mib"],
             "load_seconds": last["load_seconds"], "stages": last["stages"]}
        record["measurements"].append(m)
        rows.append({"timestamp": stamp, "implementation": IMPLEMENTATION, "suite": suite,
                     "snapshot": snap_name, "rule": args.rule, "sims": sims, "batch": batch,
                     "repeats": s["repeats"], "median_s": round(s["median_s"], 4),
                     "min_s": round(s["min_s"], 4), "max_s": round(s["max_s"], 4),
                     "seasons_per_s": round(sims / s["median_s"], 1),
                     "peak_mem_mib": round(last["peak_mem_mib"], 1), "pinned_cpu": pin,
                     "plugged_in": info["plugged_in"], "power_plan": info["power_plan"],
                     "cpu": info["cpu"], "commit": info["commit"], "dirty": info["dirty"],
                     "python": info["python"], "numpy": info["numpy"]})
        return m

    keep_awake(True)
    print(f"{info['cpu']} | plugged in: {info['plugged_in']} | power plan: {info['power_plan']} "
          f"| pinned CPU: {pin} | commit {info['commit']}{' (dirty)' if info['dirty'] else ''}")
    if args.suite == "quick":
        go("quick", 2000, 500, 2)
        go("stages", 2000, 500, 1, stages=True)
    else:
        steps = {int(x) for x in args.steps.split(",")}
        batch = args.batch or 1000
        if 1 in steps:
            print("1. batch sweep")
            best = min((go("batch-sweep", 50_000, b, 3) for b in (250, 500, 1000, 2000, 4000)),
                       key=lambda m: m["median_s"])
            batch = best["batch"]
            print(f"   fastest batch: {batch}")
        record["batch"] = batch
        if 2 in steps:
            print("2. repeats")
            go("repeats", 200_000, batch, 5)
        if 3 in steps:
            print("3. single 1M (also the 1M size-sweep point)")
            go("single", 1_000_000, batch, 1,
               odds_out=results / f"odds_{IMPLEMENTATION}_{snap_name}_1M.csv")
        if 4 in steps:
            print("4. size sweep")
            for sims, reps in ((1_000, 5), (10_000, 5), (100_000, 3)):
                go("size-sweep", sims, min(batch, sims), reps)
        if 5 in steps:
            print("5. stages")
            go("stages", 50_000, batch, 1, stages=True)
    keep_awake(False)

    (results / "runs").mkdir(parents=True, exist_ok=True)
    (results / "runs" / f"{stamp}_{IMPLEMENTATION}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = results / "benchmarks.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        if new:
            wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {path} and runs/{stamp}_{IMPLEMENTATION}.json")


if __name__ == "__main__":
    main()
