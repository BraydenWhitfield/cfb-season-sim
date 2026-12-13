"""Benchmark harness for the season simulator (NumPy, C++ and CUDA versions).

Usage (run plugged in, from the repo root):
    python bench/run_bench.py                         # full NumPy suite (~30 min)
    python bench/run_bench.py --impl cpp              # full C++ suite (~45 min)
    python bench/run_bench.py --impl cuda             # full CUDA suite (~10 min)
    python bench/run_bench.py --suite quick [--impl cpp|cuda]   # smoke test (seconds)
    python bench/run_bench.py --suite sweep --impl numpy|cpp|cuda   # size sweep only

Each measurement runs in a fresh process:
    * load the snapshot (timed separately);
    * an untimed warm-up (NumPy: one batch; C++: 1,000 seasons, which also
      starts the OpenMP threads);
    * the timed run (fast mode). NumPy: `cfbsim.season.run`. C++: `cfbsim.exe
      --sims`, timed inside the program around the season loop; the whole
      process's wall time (start-up and load included) is recorded too.
      CUDA: `cfbsim_cuda.exe --sims` after a 20,000-season warm-up (one full
      wave of resident threads: creates the CUDA context and wakes the GPU
      from idle clocks). Two times per run:
        end-to-end  = setup (GPU allocations, league upload) + every kernel
                      launch and its sync + the tally download; this is the
                      CUDA number compared with NumPy and C++ (median_s);
        kernel-only = the sum of CUDA event times around each launch (kernel_s);
    * peak memory = the process's peak working set.
Single-threaded runs are pinned to one performance core (--pin, default CPU 0).
Multi-threaded C++ runs are not pinned, and wait --cooldown seconds first, so
each starts from a similar temperature (a laptop's clocks drop as it heats up);
CUDA runs wait --gpu-cooldown seconds.

Results:
    bench/results/benchmarks.csv       one row per measurement (appended)
    bench/results/runs/<stamp>_<impl>.json   everything: all timings, machine info
    bench/results/odds_<impl>_<snapshot>_1M.csv   odds from the 1M run (NumPy's is the
                                       reference later versions must match statistically)
    bench/results/counts_<cpp|cuda>_<snapshot>_1M.csv    raw tallies of that run

NumPy full suite, in order:
    1. batch sweep    250..4000 seasons per batch, 50k seasons, 3 repeats; the fastest is used below
    2. repeats        200k seasons x 5 (median, min, max)
    3. single 1M      1,000,000 seasons once (also the 1M point of the size sweep); saves odds
    4. size sweep     1k, 10k (5 repeats), 100k (3 repeats) seasons
    5. stages         one instrumented 50k run: time per pipeline stage

C++ full suite, in order:
    1. single thread  200k seasons x 5, pinned to a performance core
    2. all cores      1M seasons x 5, 20 threads
    3. single 1M      all cores, saves odds + counts, statistical check vs the NumPy reference
    4. thread scaling 1, 2, 4, 6, 8, 12, 16, 20 threads, 100k seasons x 3
    5. size sweep     all cores: 1k, 10k (5 repeats), 100k (3 repeats) seasons; then the same
                      without warm-up ("cold-start"): whole-process time = start-up + load + run
    6. scheduling     all cores, 200k x 3: dynamic with chunks 16..4096 seasons, static
                      round-robin (chunk 256), static one block per thread

CUDA full suite, in order:
    1. size sweep     the sweep below
    2. single 1M      saves odds + counts; the counts must be byte-identical to the C++
                      1M counts (same seed, same seasons); statistical check vs NumPy
    3. cold-start     1k, 10k (5 repeats), 100k (3 repeats) without warm-up: whole-process
                      time = start-up + CUDA context + load + run

Size sweep (--suite sweep; also CUDA step 1), one session for all three versions so the
throughput plot (bench/plot_throughput.py) compares like with like:
    1k, 10k (5 repeats), 100k, 1M (3 repeats); plus 10M (3 repeats) for C++ and CUDA.
    NumPy: one thread, pinned. C++: all cores. CUDA: default launch configuration.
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
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
DEFAULT_SNAPSHOT = ROOT / "data" / "snapshots" / "2025_A_w00"
NUMPY_REFERENCE = RESULTS / "odds_numpy_2025_A_w00_1M.csv"
CSV_FIELDS = ["timestamp", "implementation", "suite", "snapshot", "rule", "sims", "batch",
              "repeats", "median_s", "min_s", "max_s", "seasons_per_s", "peak_mem_mib",
              "pinned_cpu", "plugged_in", "power_plan", "cpu", "commit", "dirty",
              "python", "numpy", "threads", "chunk", "schedule", "wall_s", "compiler",
              "kernel_s", "gpu"]
CPP_THREAD_COUNTS = (1, 2, 4, 6, 8, 12, 16, 20)
CPP_WARMUP = 1000
CUDA_WARMUP = 20_000
SWEEP = ((1_000, 5), (10_000, 5), (100_000, 3), (1_000_000, 3))  # (seasons, repeats)
SWEEP_10M = (10_000_000, 3)                                    # C++ and CUDA only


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


def measure_numpy(snapshot, sims, batch, seed, rule, pin, stages=False, odds_out=None) -> dict:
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


def measure_cpp(exe, snapshot, sims, threads, seed, rule, pin, chunk=256, schedule="dynamic",
                odds_out=None, counts_out=None, warmup=True) -> dict:
    """One C++ run. `seconds` is the program's own timer around the season loop
    (after load and warm-up), like the NumPy worker; `wall_seconds` is the
    whole process: start-up, load, warm-up (if any) and run."""
    with tempfile.TemporaryDirectory() as td:
        timing = Path(td) / "timing.json"
        cmd = [str(exe), "--snapshot", str(snapshot), "--sims", str(sims), "--seed", str(seed),
               "--rule", rule, "--threads", str(threads), "--chunk", str(chunk), "--schedule", schedule,
               "--warmup", str(min(CPP_WARMUP, sims) if warmup else 0), "--timing", str(timing)]
        if pin is not None:
            cmd += ["--pin", str(pin)]
        if odds_out:
            cmd += ["--odds", str(odds_out)]
        if counts_out:
            cmd += ["--counts", str(counts_out)]
        t0 = time.perf_counter()
        subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT)
        wall = time.perf_counter() - t0
        t = json.loads(timing.read_text(encoding="utf-8"))
    return {"seconds": t["sim_seconds"], "load_seconds": t["load_seconds"], "wall_seconds": wall,
            "peak_mem_mib": t["peak_mem_mib"], "threads": t["threads"], "chunk": t["chunk"],
            "schedule": t["schedule"], "stages": None}


def measure_cuda(exe, snapshot, sims, seed, rule, odds_out=None, counts_out=None, warmup=True) -> dict:
    """One CUDA run. `seconds` is end-to-end (setup + launches + tally download, after load
    and warm-up), `kernel_seconds` the CUDA event time of the launches alone."""
    with tempfile.TemporaryDirectory() as td:
        timing = Path(td) / "timing.json"
        cmd = [str(exe), "--snapshot", str(snapshot), "--sims", str(sims), "--seed", str(seed),
               "--rule", rule, "--warmup", str(CUDA_WARMUP if warmup else 0), "--timing", str(timing)]
        if odds_out:
            cmd += ["--odds", str(odds_out)]
        if counts_out:
            cmd += ["--counts", str(counts_out)]
        t0 = time.perf_counter()
        subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT)
        wall = time.perf_counter() - t0
        t = json.loads(timing.read_text(encoding="utf-8"))
    return {"seconds": t["setup_seconds"] + t["sim_seconds"], "kernel_seconds": t["kernel_seconds"],
            "setup_seconds": t["setup_seconds"], "sim_seconds": t["sim_seconds"],
            "load_seconds": t["load_seconds"], "wall_seconds": wall, "peak_mem_mib": t["peak_mem_mib"],
            "block": int(t["block"]), "batch": int(t["batch"]), "launches": int(t["launches"]),
            "gpu": t["device"]["name"], "occupancy": t["theoretical_occupancy"],
            "registers": int(t["registers_per_thread"]), "stages": None}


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
        # bench/results is excluded: an earlier run in the same session appends to benchmarks.csv
        "dirty": bool(_cmd(["git", "status", "--porcelain", "--untracked-files=no", "--", ".",
                            ":(exclude)bench/results"])),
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


# ---------------------------------------------------------------- results file

def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to benchmarks.csv. A file written with an older column list
    is rewritten with the current one first (old NumPy rows get threads = 1)."""
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_fields, old_rows = reader.fieldnames, list(reader)
        if old_fields != CSV_FIELDS:
            for r in old_rows:
                if r.get("implementation") == "numpy" and not r.get("threads"):
                    r["threads"] = "1"
            with open(path, "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n", restval="")
                wr.writeheader()
                wr.writerows(old_rows)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n", restval="")
        if new:
            wr.writeheader()
        wr.writerows(rows)


# ---------------------------------------------------------------- driver

def summarize(times) -> dict:
    return {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times),
            "repeats": len(times)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark the season simulator.")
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
    ap.add_argument("--impl", choices=["numpy", "cpp", "cuda"], default="numpy")
    ap.add_argument("--suite", choices=["full", "quick", "sweep"], default="full")
    ap.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rule", default="sor")
    ap.add_argument("--pin", type=int, default=0,
                    help="logical CPU to pin to (-1: no pinning). CPU 0 is a performance core "
                         "on Intel hybrid CPUs")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--steps", help="full-suite steps to run, e.g. 2 (default: all)")
    ap.add_argument("--batch", type=int, help="NumPy: batch size when step 1 is skipped (sweep: 500)")
    ap.add_argument("--cooldown", type=float, default=30.0,
                    help="C++: seconds to rest before each multi-threaded run (default 30)")
    ap.add_argument("--gpu-cooldown", type=float, default=10.0,
                    help="CUDA: seconds to rest before each run (default 10)")
    args = ap.parse_args()
    if args.cmd == "worker":
        return worker(args)

    pin = None if args.pin < 0 else args.pin
    impl = args.impl
    info = machine_info()
    exe, compiler = None, ""
    if impl in ("cpp", "cuda"):
        sys.path.insert(0, str(ROOT / "src"))
        from cfbsim import cpp
        exe = cpp.build()
        info["cpp_build"] = cpp.build_info()
        compiler = info["cpp_build"]["compiler"]
    if impl == "cuda":
        exe = cpp.cuda_exe()
        if exe is None:
            sys.exit("cfbsim_cuda was not built: install the CUDA Toolkit, then build again")
        info["cuda"] = cpp.cuda_info()
        compiler = f"nvcc {info['cuda']['build']['nvcc_version']}"
    if info["plugged_in"] is False:
        print("WARNING: running on battery; benchmarks should run plugged in.", file=sys.stderr)
    if info["dirty"]:
        print("WARNING: uncommitted changes; results are tied to a modified tree.", file=sys.stderr)
    results = Path(args.results)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    snap_name = Path(args.snapshot).name
    rows, record = [], {"timestamp": stamp, "implementation": impl, "machine": info,
                        "snapshot": snap_name, "rule": args.rule, "seed": args.seed,
                        "pinned_cpu": pin, "measurements": []}

    def go(suite, sims, repeats, batch=None, threads=1, chunk=256, schedule="dynamic",
           stages=False, odds_out=None, counts_out=None, warmup=True):
        times, walls, kernels, last = [], [], [], None
        run_pin = pin if threads == 1 and impl != "cuda" else None
        for i in range(repeats):
            seed = args.seed + 1000 * i
            first = i == 0
            if impl == "numpy":
                last = measure_numpy(args.snapshot, sims, batch, seed, args.rule, run_pin, stages,
                                     odds_out if first else None)
            elif impl == "cpp":
                if threads != 1 and args.cooldown > 0:
                    time.sleep(args.cooldown)
                last = measure_cpp(exe, args.snapshot, sims, threads, seed, args.rule, run_pin, chunk,
                                   schedule, odds_out if first else None, counts_out if first else None,
                                   warmup)
                walls.append(last["wall_seconds"])
            else:
                if args.gpu_cooldown > 0:
                    time.sleep(args.gpu_cooldown)
                last = measure_cuda(exe, args.snapshot, sims, seed, args.rule, odds_out if first else None,
                                    counts_out if first else None, warmup)
                walls.append(last["wall_seconds"])
                kernels.append(last["kernel_seconds"])
            times.append(last["seconds"])
            if impl == "numpy":
                what = f"batch={batch:>5}"
            elif impl == "cpp":
                what = f"threads={last['threads']:>2} {schedule[:3]} chunk={chunk:>5}"
            else:
                what = f"kernels {last['kernel_seconds']:8.3f} s ({sims / last['kernel_seconds']:>9,.0f}/s)"
            print(f"  {suite:14s} sims={sims:>10,} {what} run {i + 1}/{repeats}: "
                  f"{last['seconds']:8.3f} s  ({sims / last['seconds']:,.0f} seasons/s, "
                  f"peak {last['peak_mem_mib']:.0f} MiB)", flush=True)
        s = summarize(times)
        threads_used = {"numpy": threads, "cpp": last.get("threads"), "cuda": None}[impl]
        m = {"suite": suite, "sims": sims, "batch": batch if impl == "numpy" else last.get("batch"),
             "threads": threads_used,
             "chunk": chunk if impl == "cpp" else None, "schedule": schedule if impl == "cpp" else None,
             "times_s": times, "wall_s": walls or None, **s,
             "seasons_per_s": sims / s["median_s"], "peak_mem_mib": last["peak_mem_mib"],
             "load_seconds": last["load_seconds"], "stages": last["stages"]}
        if impl == "cuda":
            m.update({"kernel_s": kernels, "kernel_median_s": statistics.median(kernels),
                      "kernel_seasons_per_s": sims / statistics.median(kernels),
                      "setup_s": last["setup_seconds"], "block": last["block"], "launches": last["launches"],
                      "registers": last["registers"], "occupancy": last["occupancy"], "gpu": last["gpu"]})
        record["measurements"].append(m)
        rows.append({"timestamp": stamp, "implementation": impl, "suite": suite,
                     "snapshot": snap_name, "rule": args.rule, "sims": sims,
                     "batch": m["batch"] if impl != "cpp" else "",
                     "repeats": s["repeats"], "median_s": round(s["median_s"], 4),
                     "min_s": round(s["min_s"], 4), "max_s": round(s["max_s"], 4),
                     "seasons_per_s": round(sims / s["median_s"], 1),
                     "peak_mem_mib": round(last["peak_mem_mib"], 1), "pinned_cpu": run_pin,
                     "plugged_in": info["plugged_in"], "power_plan": info["power_plan"],
                     "cpu": info["cpu"], "commit": info["commit"], "dirty": info["dirty"],
                     "python": info["python"], "numpy": info["numpy"] if impl == "numpy" else "",
                     "threads": m["threads"] or "", "chunk": m["chunk"] or "", "schedule": m["schedule"] or "",
                     "wall_s": round(statistics.median(walls), 4) if walls else "", "compiler": compiler,
                     "kernel_s": round(m["kernel_median_s"], 4) if impl == "cuda" else "",
                     "gpu": m.get("gpu", "")})
        return m

    keep_awake(True)
    print(f"{impl} | {info['cpu']} | plugged in: {info['plugged_in']} | power plan: {info['power_plan']} "
          f"| pinned CPU (1 thread): {pin} | commit {info['commit']}{' (dirty)' if info['dirty'] else ''}")
    if args.suite == "sweep":
        run_sweep(args, go, impl, info)
    elif impl == "numpy":
        run_numpy_suite(args, go, record, results, snap_name)
    elif impl == "cpp":
        run_cpp_suite(args, go, record, results, snap_name, info)
    else:
        run_cuda_suite(args, go, record, results, snap_name)
    keep_awake(False)

    (results / "runs").mkdir(parents=True, exist_ok=True)
    (results / "runs" / f"{stamp}_{impl}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    append_rows(results / "benchmarks.csv", rows)
    print(f"\nwrote {results / 'benchmarks.csv'} and runs/{stamp}_{impl}.json")


def run_numpy_suite(args, go, record, results, snap_name) -> None:
    if args.suite == "quick":
        go("quick", 2000, 2, batch=500)
        go("stages", 2000, 1, batch=500, stages=True)
        return
    steps = {int(x) for x in (args.steps or "1,2,3,4,5").split(",")}
    batch = args.batch or 1000
    if 1 in steps:
        print("1. batch sweep")
        best = min((go("batch-sweep", 50_000, 3, batch=b) for b in (250, 500, 1000, 2000, 4000)),
                   key=lambda m: m["median_s"])
        batch = best["batch"]
        print(f"   fastest batch: {batch}")
    record["batch"] = batch
    if 2 in steps:
        print("2. repeats")
        go("repeats", 200_000, 5, batch=batch)
    if 3 in steps:
        print("3. single 1M (also the 1M size-sweep point)")
        go("single", 1_000_000, 1, batch=batch, odds_out=results / f"odds_numpy_{snap_name}_1M.csv")
    if 4 in steps:
        print("4. size sweep")
        for sims, reps in ((1_000, 5), (10_000, 5), (100_000, 3)):
            go("size-sweep", sims, reps, batch=min(batch, sims))
    if 5 in steps:
        print("5. stages")
        go("stages", 50_000, 1, batch=batch, stages=True)


def statistical_check(counts_path: Path) -> dict:
    """C++ or CUDA 1M tallies vs the NumPy 1M reference odds (cfbsim.compare_odds)."""
    from cfbsim import compare_odds
    result = compare_odds.compare(compare_odds.load(NUMPY_REFERENCE, 1_000_000), compare_odds.load(counts_path))
    print("\n".join("   " + line for line in result.summary().splitlines()))
    return {"passed": result.passed, "max_abs_z": result.max_abs_z, "z_crit": result.z_crit,
            "n_tests": len(result.tests), "summary": result.summary()}


def run_cpp_suite(args, go, record, results, snap_name, info) -> None:
    all_cores = info["cores_logical"]
    if args.suite == "quick":
        go("quick-1t", 2000, 2, threads=1)
        go("quick-all", 20_000, 2, threads=all_cores)
        return
    steps = {int(x) for x in (args.steps or "1,2,3,4,5,6").split(",")}
    if 1 in steps:
        print("1. single thread (pinned)")
        go("single-thread", 200_000, 5, threads=1)
    if 2 in steps:
        print(f"2. all cores ({all_cores} threads)")
        go("all-cores", 1_000_000, 5, threads=all_cores)
    if 3 in steps:
        print("3. single 1M, all cores (odds + counts, statistical check)")
        counts = results / f"counts_cpp_{snap_name}_1M.csv"
        go("single", 1_000_000, 1, threads=all_cores,
           odds_out=results / f"odds_cpp_{snap_name}_1M.csv", counts_out=counts)
        if snap_name == NUMPY_REFERENCE.stem.split("_", 2)[2].rsplit("_", 1)[0] and NUMPY_REFERENCE.exists():
            record["statistical_check"] = statistical_check(counts)
    if 4 in steps:
        print("4. thread scaling")
        for t in CPP_THREAD_COUNTS:
            go("thread-scaling", 100_000, 3, threads=t)
    if 5 in steps:
        print("5. size sweep (all cores)")
        for sims, reps in ((1_000, 5), (10_000, 5), (100_000, 3)):
            go("size-sweep", sims, reps, threads=all_cores)
        for sims, reps in ((1_000, 5), (10_000, 5), (100_000, 3)):
            go("cold-start", sims, reps, threads=all_cores, warmup=False)
    if 6 in steps:
        print("6. scheduling (all cores)")
        for chunk in (16, 64, 256, 1024, 4096):
            go("schedule", 200_000, 3, threads=all_cores, chunk=chunk)
        go("schedule", 200_000, 3, threads=all_cores, chunk=256, schedule="static")
        block = -(-200_000 // all_cores)  # one contiguous block per thread: the naive split
        go("schedule", 200_000, 3, threads=all_cores, chunk=block, schedule="static")


def run_sweep(args, go, impl, info) -> None:
    """The size sweep for one version (see the module docstring)."""
    sizes = SWEEP + ((SWEEP_10M,) if impl != "numpy" else ())
    print(f"size sweep ({impl})")
    for sims, reps in sizes:
        if impl == "numpy":
            batch = args.batch or 500
            go("sweep", sims, reps, batch=min(batch, sims))
        elif impl == "cpp":
            go("sweep", sims, reps, threads=info["cores_logical"])
        else:
            go("sweep", sims, reps)


def run_cuda_suite(args, go, record, results, snap_name) -> None:
    if args.suite == "quick":
        go("quick", 20_000, 2)
        go("quick-cold", 2_000, 1, warmup=False)
        return
    steps = {int(x) for x in (args.steps or "1,2,3").split(",")}
    if 1 in steps:
        print("1. ", end="")
        run_sweep(args, go, "cuda", None)
    if 2 in steps:
        print("2. single 1M (odds + counts; identical to C++? statistical check)")
        counts = results / f"counts_cuda_{snap_name}_1M.csv"
        go("single", 1_000_000, 1, odds_out=results / f"odds_cuda_{snap_name}_1M.csv", counts_out=counts)
        cpp_counts = results / f"counts_cpp_{snap_name}_1M.csv"
        if cpp_counts.exists() and args.seed == 1:
            same = counts.read_bytes() == cpp_counts.read_bytes()
            record["identical_to_cpp_counts"] = same
            print(f"   counts byte-identical to {cpp_counts.name}: {same}")
        if snap_name == NUMPY_REFERENCE.stem.split("_", 2)[2].rsplit("_", 1)[0] and NUMPY_REFERENCE.exists():
            record["statistical_check"] = statistical_check(counts)
    if 3 in steps:
        print("3. cold start (no warm-up: whole process incl. CUDA context creation)")
        for sims, reps in ((1_000, 5), (10_000, 5), (100_000, 3)):
            go("cold-start", sims, reps, warmup=False)


if __name__ == "__main__":
    main()
