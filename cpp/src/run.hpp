// Fast mode: simulate many seasons on all cores and tally the results.
//
// Parallel design (docs/cpp.md, "OpenMP"):
//   - Seasons are independent. Season s always uses Philox stream (seed, s),
//     so its result does not depend on which thread runs it.
//   - Seasons are handed out in chunks with schedule(dynamic): a thread that
//     finishes a chunk takes the next one. The i7-13800H mixes fast P-cores
//     and slower E-cores, so a fixed equal split would leave the P-cores idle
//     while the E-cores finish.
//   - The League is shared read-only. Each thread owns its scratch buffers
//     (SeasonWork), its SeasonOutcome and its own Counts, so no two threads
//     ever write the same memory: no locks, no races in the season loop.
//   - At the end each thread adds its Counts into the total, one at a time
//     (omp critical). The tallies are integers, so the total is identical for
//     any thread count, chunk size or finishing order.
#pragma once

#include <cstdint>
#include <vector>

#include "league.hpp"
#include "season.hpp"

namespace cfb {

struct RunOptions {
    std::int64_t n_sims = 0;
    std::uint64_t seed = 0;
    Rule rule = Rule::Sor;
    int threads = 0;            // 0: OpenMP's default (all logical processors)
    std::int32_t chunk = 256;   // seasons per work item
    bool keep_outcomes = false; // also return every season's outcome (small runs, for tests)
    bool static_schedule = false;  // schedule(static) instead of dynamic: for the benchmark
                                   // comparison only (results are identical either way)
};

struct RunResult {
    Counts counts;
    int threads_used = 0;
    double sim_seconds = 0.0;  // the parallel season loop only
    // If keep_outcomes: per season, reg_wins[n_teams], finalists[2 n_conf],
    // champions[n_conf], seeds[12], champion (the verify_seasons layout).
    std::vector<std::int32_t> outcomes;

    explicit RunResult(std::int32_t n_teams) : counts(n_teams) {}
};

RunResult run_fast(const League& lg, const RunOptions& opt);

// Number of int32 values per season in RunResult::outcomes.
inline std::int64_t outcome_size(const League& lg) { return lg.n_teams + 3 * lg.n_conf + kFieldSize + 1; }

}  // namespace cfb
