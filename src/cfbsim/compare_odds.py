"""Do two simulators give statistically the same odds?

    python -m cfbsim.compare_odds --ref bench/results/odds_numpy_2025_A_w00_1M.csv \\
        --ref-sims 1000000 --cand counts.csv

Different random number generators (NumPy vs Philox) can't give identical
results, so the C++ fast mode is compared with the 1M-season NumPy reference
statistically. For every FBS team and every quantity, a z-score measures how
far apart the two estimates are in units of their combined standard error:

    proportions (P(title game), P(conference), P(CFP), P(bye), P(title)):
        two-proportion z-test with the pooled proportion p:
        z = (p1 - p2) / sqrt(p (1 - p) (1/n1 + 1/n2))
    mean regular-season wins:
        z = (m1 - m2) / sqrt(s^2 (1/n1 + 1/n2)), with the variance s^2 of a
        team's wins taken from the candidate's raw counts (wins_sq_sum).
        The reference file has no variance; under the null hypothesis both
        simulators have the same variance.

If the simulators agree, each z is approximately standard normal. With ~800
tests, some |z| near 3 are expected by chance, so the pass/fail cutoff is
Bonferroni-corrected: fail if any |z| > z_crit, where P(|Z| > z_crit) =
alpha / n_tests (alpha = 0.01: a correct simulator fails 1% of the time).
The z-scores' mean (~0), SD (~1) and share beyond 1.96 (~5%) are reported as
diagnostics. Tests where neither file ever saw the event (p = 0) are skipped.

Inputs: an odds CSV (season.py / cfbsim --odds; give its number of seasons,
since counts are recovered as round(p * n)) or a raw counts CSV (cfbsim
--counts). Teams are matched by name.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

QUANTITIES = [("p_ccg", "made_ccg"), ("p_conf", "conf_champ"), ("p_cfp", "cfp"),
              ("p_bye", "bye"), ("p_title", "title")]


@dataclass
class Tallies:
    """Per-team counts from one simulator. var_wins is None if unknown."""
    n_sims: int
    counts: dict[str, dict[str, int]]          # team -> quantity -> count
    mean_wins: dict[str, float]
    var_wins: dict[str, float] | None = None


def load(path: str | Path, n_sims: int | None = None) -> Tallies:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    header = set(rows[0])
    if "wins_sq_sum" in header:                     # raw counts CSV (cfbsim --counts)
        n = int(rows[0]["n_sims"])
        counts = {r["team"]: {q: int(r[c]) for q, c in QUANTITIES} for r in rows}
        mean = {r["team"]: int(r["wins_sum"]) / n for r in rows}
        var = {r["team"]: int(r["wins_sq_sum"]) / n - (int(r["wins_sum"]) / n) ** 2 for r in rows}
        return Tallies(n, counts, mean, var)
    if "p_cfp" in header:                           # odds CSV
        if not n_sims:
            raise ValueError(f"{path} is an odds table: give its number of seasons")
        counts = {r["team"]: {q: round(float(r[q]) * n_sims) for q, _ in QUANTITIES} for r in rows}
        return Tallies(n_sims, counts, {r["team"]: float(r["mean_wins"]) for r in rows})
    raise ValueError(f"{path}: not an odds or counts CSV")


def phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bonferroni_z(alpha: float, n_tests: int) -> float:
    """z with P(|Z| > z) = alpha / n_tests (bisection on the normal CDF)."""
    target = alpha / n_tests / 2
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - phi(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class Comparison:
    tests: list[tuple[str, str, float, float, float]]  # team, quantity, ref value, cand value, z
    skipped: int
    z_crit: float
    alpha: float
    teams_only_in_ref: list[str] = field(default_factory=list)

    @property
    def z(self) -> list[float]:
        return [t[4] for t in self.tests]

    @property
    def max_abs_z(self) -> float:
        return max(abs(z) for z in self.z)

    @property
    def passed(self) -> bool:
        return self.max_abs_z < self.z_crit and not self.teams_only_in_ref

    def summary(self) -> str:
        z = self.z
        n = len(z)
        mean = sum(z) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in z) / (n - 1))
        beyond = sum(abs(x) > 1.96 for x in z) / n
        worst = sorted(self.tests, key=lambda t: -abs(t[4]))[:5]
        lines = [f"{n} tests ({self.skipped} skipped: event never seen), Bonferroni cutoff |z| < {self.z_crit:.2f} "
                 f"(family-wise alpha {self.alpha})",
                 f"z mean {mean:+.3f} (expect ~0), SD {sd:.3f} (expect ~1), |z| > 1.96: {beyond:.1%} (expect ~5%)",
                 f"max |z| = {self.max_abs_z:.2f}",
                 "largest differences:"]
        lines += [f"  {t:22s} {q:9s} ref {a:.6f}  cand {b:.6f}  z {zz:+.2f}" for t, q, a, b, zz in worst]
        if self.teams_only_in_ref:
            lines.append(f"teams missing from the candidate: {self.teams_only_in_ref}")
        lines.append("PASS: statistically the same" if self.passed else "FAIL: statistically different")
        return "\n".join(lines)


def compare(ref: Tallies, cand: Tallies, alpha: float = 0.01) -> Comparison:
    tests, skipped = [], 0
    n1, n2 = ref.n_sims, cand.n_sims
    missing = [t for t in ref.counts if t not in cand.counts]
    for team in ref.counts:
        if team in missing:
            continue
        for q, _ in QUANTITIES:
            x1, x2 = ref.counts[team][q], cand.counts[team][q]
            p = (x1 + x2) / (n1 + n2)
            if p in (0.0, 1.0):
                skipped += 1
                continue
            z = (x1 / n1 - x2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
            tests.append((team, q, x1 / n1, x2 / n2, z))
        var = (cand.var_wins or {}).get(team) or (ref.var_wins or {}).get(team)
        if var:
            m1, m2 = ref.mean_wins[team], cand.mean_wins[team]
            tests.append((team, "mean_wins", m1, m2, (m1 - m2) / math.sqrt(var * (1 / n1 + 1 / n2))))
        else:
            skipped += 1
    return Comparison(tests, skipped, bonferroni_z(alpha, max(len(tests), 1)), alpha, missing)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference odds or counts CSV")
    ap.add_argument("--ref-sims", type=int, help="seasons behind --ref, if it is an odds table")
    ap.add_argument("--cand", required=True, help="candidate odds or counts CSV")
    ap.add_argument("--cand-sims", type=int, help="seasons behind --cand, if it is an odds table")
    ap.add_argument("--alpha", type=float, default=0.01, help="family-wise false-alarm rate (default 0.01)")
    args = ap.parse_args(argv)
    result = compare(load(args.ref, args.ref_sims), load(args.cand, args.cand_sims), args.alpha)
    print(result.summary())
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
