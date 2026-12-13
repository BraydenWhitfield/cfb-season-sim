"""Throughput vs number of seasons, log-log, from the size sweep in benchmarks.csv.

Usage (after `run_bench.py --suite sweep` for each version, or the CUDA full suite):
    python bench/plot_throughput.py [--csv bench/results/benchmarks.csv] [--out docs/img/throughput.png]

For each version it uses the most recent run that has "sweep" rows. CUDA is
drawn twice: end-to-end (solid, the number compared with the CPU versions) and
kernel-only (dashed, same color: same version, different clock).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Reference data-viz palette: categorical slots 1-3 (pass the all-pairs
# color-vision checks), text inks and a recessive grid, light surface.
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
# The same definition as the README (keep the two in step).
END_TO_END = ("CUDA end-to-end includes GPU memory allocation and league upload, every kernel launch "
              "and the result download;\nit excludes the snapshot load and CUDA context creation "
              "(cold start, reported separately).")
SERIES = {"numpy": ("NumPy (1 thread)", "#257de0"),
          "cpp": ("C++ + OpenMP (20 threads)", "#f47230"),
          "cuda": ("CUDA end-to-end", "#00b894")}


def sweep_rows(path: Path) -> dict[str, list[dict]]:
    """{impl: rows of its latest sweep run, sorted by number of seasons}."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["suite"] == "sweep"]
    out = {}
    for impl in SERIES:
        mine = [r for r in rows if r["implementation"] == impl]
        if mine:
            last = max(r["timestamp"] for r in mine)
            out[impl] = sorted((r for r in mine if r["timestamp"] == last), key=lambda r: int(r["sims"]))
    return out


def fmt_count(x: float) -> str:
    for div, suffix in ((1e6, "M"), (1e3, "k")):
        if x >= div:
            return f"{x / div:g}{suffix}"
    return f"{x:g}"


def plot(data: dict[str, list[dict]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ends = []  # (y at the last point, label, color) for the direct labels
    lines = []
    for impl, rows in data.items():
        name, color = SERIES[impl]
        x = [int(r["sims"]) for r in rows]
        y = [float(r["seasons_per_s"]) for r in rows]
        lines.append((x, y, name, color, "-"))
        if impl == "cuda" and all(r.get("kernel_s") for r in rows):
            yk = [int(r["sims"]) / float(r["kernel_s"]) for r in rows]
            lines.append((x, yk, "CUDA kernel-only (dashed)", color, "--"))
    for x, y, name, color, style in lines:
        ax.plot(x, y, style, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=3)
        ends.append((x[-1], y[-1], name, color))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_count(v)))
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_count(v)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, which="both")
    ax.set_xlabel("Seasons simulated per run", color=TEXT_2, fontsize=10)
    ax.set_ylabel("Seasons per second", color=TEXT_2, fontsize=10)
    ax.set_title("Throughput vs run size (2025 preseason snapshot, rule sor)",
                 color=TEXT, fontsize=12, loc="left", pad=12)

    # Direct labels at the line ends. Labels closer than a factor GAP (log space) are
    # spread symmetrically around their mean so they never overlap; no leader lines.
    GAP = 1.45
    xmax = max(e[0] for e in ends)
    ax.set_xlim(right=xmax * 7)
    ax.set_ylim(1e3, 2.5e6)
    groups: list[list] = []
    for e in sorted(ends, key=lambda e: e[1]):
        if groups and e[1] / groups[-1][-1][1] < GAP:
            groups[-1].append(e)
        else:
            groups.append([e])
    for g in groups:
        mid = (g[0][1] * g[-1][1]) ** 0.5
        for i, (x, y, name, color) in enumerate(g):
            ly = mid * GAP ** (i - (len(g) - 1) / 2)
            ax.annotate(name, xy=(x, y), xytext=(x * 1.3, ly), color=TEXT, fontsize=9, va="center")
    # No legend: every line is named at its end (CUDA kernel-only is the dashed one).
    fig.text(0.01, 0.01, "i7-13800H + RTX 4050 Laptop GPU, plugged in; median of repeats.\n" + END_TO_END,
             color=TEXT_2, fontsize=7.5, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default=str(ROOT / "bench" / "results" / "benchmarks.csv"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "img" / "throughput.png"))
    args = ap.parse_args()
    data = sweep_rows(Path(args.csv))
    if not data:
        raise SystemExit("no sweep rows in " + args.csv)
    plot(data, Path(args.out))


if __name__ == "__main__":
    main()
