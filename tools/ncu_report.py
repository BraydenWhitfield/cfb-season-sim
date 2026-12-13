"""Profile the season kernel with Nsight Compute and summarize the report.

    python tools/ncu_report.py profile NAME [--sims 65536] [--block 128] [-- extra cfbsim_cuda args]
    python tools/ncu_report.py summary NAME [--top 25]
    python tools/ncu_report.py bench NAME [--sims 1000000] [--repeats 5] [--block 128]
    python tools/ncu_report.py ab NAME --a A.exe --b B.exe [--repeats 6]
    python tools/ncu_report.py sweep NAME --exe E.exe --blocks 64,128 [--batches 65536] [--repeats 3]

`profile` runs `ncu --set full` on one launch of the season kernel (snapshot
2025_A_w00, seed 1) and saves build/ncu/NAME.ncu-rep. `--clocks none` profiles at
real (boost) clocks instead. `summary` prints the key
metrics and the source lines with the most warp-stall samples, and writes
bench/results/ncu/NAME.json (committed: the numbers each optimization round
is judged by). `bench` measures real-clock throughput (no profiler: boost
clocks), median of repeats with a warm-up, and adds it to the same JSON.
`ab` alternates two builds (A, B, A, B, ...) so both see the same GPU
temperature and clocks, and records both medians: the fair way to judge a
change worth a few percent.

Nsight Compute locks the GPU clocks to base clock while profiling (default
--clock-control base), so durations here are slower than real runs but
comparable between profiles.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NCU = Path(r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.4.1\ncu.bat")
REPORTS = ROOT / "build" / "ncu"
RESULTS = ROOT / "bench" / "results" / "ncu"
SNAP = ROOT / "data" / "snapshots" / "2025_A_w00"

# Metric name in the raw page -> (key in our JSON, description)
METRICS = {
    "gpu__time_duration.sum": ("duration_ns", "kernel duration (base clocks)"),
    "sm__cycles_elapsed.max": ("cycles", "elapsed SM cycles"),
    "smsp__inst_executed.sum": ("warp_instructions", "warp-level instructions executed"),
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": ("sm_throughput_pct", "compute (SM) throughput, % of peak"),
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": ("memory_throughput_pct",
                                                                         "memory throughput, % of peak"),
    "dram__bytes.sum": ("dram_bytes", "DRAM bytes read + written"),
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": ("dram_throughput_pct", "DRAM throughput, % of peak"),
    "l1tex__t_sector_hit_rate.pct": ("l1_hit_pct", "L1 hit rate"),
    "lts__t_sector_hit_rate.pct": ("l2_hit_pct", "L2 hit rate"),
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum": ("local_load_sectors", "local-memory load sectors (32 B)"),
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum": ("local_store_sectors", "local-memory store sectors (32 B)"),
    "l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum": ("local_load_requests", "local-memory load requests"),
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": ("global_load_sectors", "global-memory load sectors"),
    "lts__t_sectors_srcunit_tex.sum": ("l2_sectors_from_l1", "L2 sectors requested by L1"),
    "smsp__thread_inst_executed_per_inst_executed.ratio": ("active_threads_per_warp",
                                                           "average active threads per executed instruction"),
    "smsp__average_warp_latency_per_inst_issued.ratio": ("warp_cycles_per_issue", "warp cycles per issued instruction"),
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio": (
        "stall_long_scoreboard", "cycles stalled on L1TEX (local/global memory) per issue"),
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio": (
        "stall_lg_throttle", "cycles stalled on the local/global memory queue per issue"),
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio": (
        "stall_short_scoreboard", "cycles stalled on shared memory / special math per issue"),
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio": ("stall_wait", "fixed-latency waits per issue"),
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio": ("stall_barrier", "__syncthreads waits"),
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio": (
        "stall_math_pipe", "math pipe busy per issue"),
    "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio": (
        "stall_no_instruction", "instruction cache misses per issue"),
    "smsp__issue_active.avg.pct_of_peak_sustained_active": ("issue_active_pct", "cycles with an instruction issued"),
    "sm__warps_active.avg.pct_of_peak_sustained_active": ("achieved_occupancy_pct", "achieved occupancy"),
    "sm__maximum_warps_per_active_cycle_pct": ("theoretical_occupancy_pct", "theoretical occupancy"),
    "launch__registers_per_thread": ("registers_per_thread", "registers per thread"),
    "launch__stack_size": ("local_bytes_per_thread", "stack / local bytes per thread"),
    "launch__block_size": ("block_size", "threads per block"),
    "launch__grid_size": ("grid_size", "blocks"),
}


def ncu(*args: str) -> str:
    r = subprocess.run([str(NCU), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"ncu failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def profile(name: str, sims: int, block: int, extra: list[str], clocks: str = "base",
            exe: Path | None = None) -> Path:
    exe = exe or ROOT / "build" / "cpp" / "cfbsim_cuda.exe"
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / name
    ncu("--set", "full", "--import-source", "yes", "--clock-control", clocks,
        "-k", "season_kernel", "-c", "1", "-f", "-o", str(out),
        str(exe), "--snapshot", str(SNAP), "--sims", str(sims), "--batch", str(sims), "--seed", "1",
        "--block", str(block), *extra)
    return out.with_suffix(".ncu-rep")


def raw_metrics(rep: Path) -> dict[str, float]:
    rows = list(csv.reader(io.StringIO(ncu("--import", str(rep), "--page", "raw", "--csv"))))
    header, values = rows[0], rows[2]  # row 1 holds the units
    out = {}
    for metric, (key, _) in METRICS.items():
        if metric in header:
            v = values[header.index(metric)].replace(",", "")
            try:
                out[key] = float(v)
            except ValueError:
                pass
    return out


def hot_lines(rep: Path, top: int) -> list[dict]:
    """Source lines with the most warp-stall samples (all files)."""
    text = ncu("--import", str(rep), "--page", "source", "--csv", "--print-source", "cuda,sass")
    samples: dict[tuple[str, int], list] = defaultdict(lambda: [0, ""])
    path = ""
    total = 0
    for row in csv.reader(io.StringIO(text)):
        if len(row) >= 2 and row[0] == "File Path":
            path = row[1]
        elif len(row) > 4 and row[0].isdigit() and row[4].isdigit():  # a source line row with metrics
            n = int(row[4])
            key = (Path(path).name, int(row[0]))
            samples[key][0] += n
            samples[key][1] = row[1].strip()
            total += n
    ranked = sorted(samples.items(), key=lambda kv: -kv[1][0])[:top]
    return [{"file": f, "line": ln, "stall_samples": n, "share_pct": round(100 * n / max(total, 1), 1),
             "source": src[:110]} for (f, ln), (n, src) in ranked]


def summary(name: str, top: int) -> dict:
    rep = REPORTS / f"{name}.ncu-rep"
    data = {"report": name, "metrics": raw_metrics(rep), "hot_lines": hot_lines(rep, top)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    desc = {key: d for key, d in METRICS.values()}
    for k, v in data["metrics"].items():
        print(f"  {k:28s} {v:>16,.2f}   {desc[k]}")
    print("\n  hottest source lines (share of warp-stall samples):")
    for h in data["hot_lines"]:
        print(f"  {h['share_pct']:5.1f}%  {h['file']}:{h['line']:<4d} {h['source']}")
    return data


def run_once(exe: Path, sims: int, seed: int, block: int, extra: list[str], tmp: str, tag: str) -> dict:
    timing = Path(tmp) / f"{tag}.json"
    r = subprocess.run([str(exe), "--snapshot", str(SNAP), "--sims", str(sims), "--seed", str(seed),
                        "--block", str(block), "--warmup", "20000", "--timing", str(timing), *extra],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    return json.loads(timing.read_text(encoding="utf-8"))


def ab(name: str, exe_a: Path, exe_b: Path, sims: int, repeats: int, block: int, extra: list[str]) -> dict:
    import statistics
    import tempfile

    sps: dict[str, list[float]] = {"a": [], "b": []}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(repeats):
            for key, exe in (("a", exe_a), ("b", exe_b)):
                t = run_once(exe, sims, 1 + 1000 * i, block, extra, tmp, f"{key}{i}")
                sps[key].append(t["seasons_per_second"])
            print(f"  pair {i + 1}: A {sps['a'][-1]:,.0f}   B {sps['b'][-1]:,.0f} seasons/s")
    out = {"sims": sims, "repeats": repeats, "block": block, "a": str(exe_a.name), "b": str(exe_b.name),
           "a_median": statistics.median(sps["a"]), "b_median": statistics.median(sps["b"]),
           "a_runs": sps["a"], "b_runs": sps["b"]}
    out["b_vs_a_pct"] = 100 * (out["b_median"] / out["a_median"] - 1)
    path = RESULTS / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"report": name}
    data["ab"] = out
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"  median A {out['a_median']:,.0f}   B {out['b_median']:,.0f}   B vs A {out['b_vs_a_pct']:+.1f}%")
    return out


def sweep(name: str, exe: Path, blocks: list[int], batches: list[int], sims: int, repeats: int,
          extra: list[str]) -> list[dict]:
    """Every (block, batch) combination, `repeats` runs each, median; appended to NAME.json."""
    import statistics
    import tempfile

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for block in blocks:
            for batch in batches:
                runs = [run_once(exe, sims, 1 + 1000 * i, block, ["--batch", str(batch), *extra], tmp,
                                 f"{block}_{batch}_{i}") for i in range(repeats)]
                t = runs[0]
                row = {"exe": exe.name, "block": block, "batch": batch,
                       "seasons_per_second_median": statistics.median(r["seasons_per_second"] for r in runs),
                       "registers_per_thread": t["registers_per_thread"],
                       "local_bytes_per_thread": t["local_bytes_per_thread"],
                       "blocks_per_sm": t["blocks_per_sm"], "theoretical_occupancy": t["theoretical_occupancy"],
                       "launches": t["launches"], "seconds_per_launch": t["kernel_seconds"] / t["launches"]}
                rows.append(row)
                print(f"  {exe.name:18s} block {block:4d} batch {batch:8d}: {row['seasons_per_second_median']:>10,.0f}"
                      f" seasons/s  regs {row['registers_per_thread']:3d}  occupancy "
                      f"{100 * row['theoretical_occupancy']:4.0f}%  {1000 * row['seconds_per_launch']:6.0f} ms/launch")
    path = RESULTS / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"report": name}
    data.setdefault("sweep", []).extend(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return rows


def bench(name: str, sims: int, repeats: int, block: int, extra: list[str]) -> dict:
    import statistics
    import tempfile

    exe = ROOT / "build" / "cpp" / "cfbsim_cuda.exe"
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(repeats):
            timing = Path(tmp) / f"t{i}.json"
            r = subprocess.run([str(exe), "--snapshot", str(SNAP), "--sims", str(sims), "--seed", str(1 + 1000 * i),
                                "--block", str(block), "--warmup", "20000", "--timing", str(timing), *extra],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(r.stderr)
            t = json.loads(timing.read_text(encoding="utf-8"))
            runs.append(t)
            print(f"  run {i + 1}: {t['seasons_per_second']:,.0f} seasons/s "
                  f"(kernels {t['kernel_seasons_per_second']:,.0f})")
    sps = [t["seasons_per_second"] for t in runs]
    out = {"sims": sims, "repeats": repeats, "block": block,
           "seasons_per_second_median": statistics.median(sps), "seasons_per_second_min": min(sps),
           "seasons_per_second_max": max(sps),
           "kernel_seasons_per_second_median": statistics.median(t["kernel_seasons_per_second"] for t in runs),
           "sim_seconds_median": statistics.median(t["sim_seconds"] for t in runs),
           "registers_per_thread": runs[0]["registers_per_thread"],
           "local_bytes_per_thread": runs[0]["local_bytes_per_thread"],
           "theoretical_occupancy": runs[0]["theoretical_occupancy"]}
    path = RESULTS / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"report": name}
    data["bench"] = out
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"  median {out['seasons_per_second_median']:,.0f} seasons/s "
          f"(min {out['seasons_per_second_min']:,.0f}, max {out['seasons_per_second_max']:,.0f})")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["profile", "summary", "bench", "ab", "sweep"])
    ap.add_argument("name")
    ap.add_argument("--sims", type=int, default=65536)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--clocks", default="base", choices=["base", "none"],
                    help="profile: lock clocks to base (default, repeatable) or leave them free (real speed)")
    ap.add_argument("--exe", type=Path, help="profile/sweep: build to use (default build/cpp/cfbsim_cuda.exe)")
    ap.add_argument("--blocks", default="128", help="sweep: comma-separated block sizes")
    ap.add_argument("--batches", default="65536", help="sweep: comma-separated batch sizes")
    ap.add_argument("--a", type=Path, help="ab: build A (the baseline)")
    ap.add_argument("--b", type=Path, help="ab: build B (the change)")
    ap.add_argument("extra", nargs="*", help="extra cfbsim_cuda arguments (after --)")
    args = ap.parse_args(argv)
    if args.command == "sweep":
        sweep(args.name, args.exe or ROOT / "build" / "cpp" / "cfbsim_cuda.exe",
              [int(x) for x in args.blocks.split(",")], [int(x) for x in args.batches.split(",")],
              args.sims if args.sims != 65536 else 1_000_000, args.repeats if args.repeats != 5 else 3, args.extra)
        return 0
    if args.command == "ab":
        ab(args.name, args.a, args.b, args.sims if args.sims != 65536 else 1_000_000, args.repeats, args.block,
           args.extra)
        return 0
    if args.command == "bench":
        bench(args.name, args.sims if args.sims != 65536 else 1_000_000, args.repeats, args.block, args.extra)
        return 0
    if args.command == "profile":
        profile(args.name, args.sims, args.block, args.extra, args.clocks, args.exe)
    summary(args.name, args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
