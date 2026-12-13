#include "run.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace cfb {

RunResult run_fast(const League& lg, const RunOptions& opt) {
    if (opt.n_sims < 0 || opt.chunk < 1) throw std::runtime_error("invalid simulation count or chunk size");
    RunResult result(lg.n_teams);
    const std::int64_t per = outcome_size(lg);
    if (opt.keep_outcomes) result.outcomes.resize(static_cast<std::size_t>(opt.n_sims * per));

    const int threads = opt.threads > 0 ? opt.threads : omp_get_max_threads();
    // OpenMP 2.0 (MSVC's /openmp) needs a signed int loop counter: loop over chunks.
    const std::int64_t n_chunks64 = (opt.n_sims + opt.chunk - 1) / opt.chunk;
    if (n_chunks64 > 0x7fffffff) throw std::runtime_error("too many seasons for one run");
    const int n_chunks = static_cast<int>(n_chunks64);

    const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(threads)
    {
        // Private to this thread.
        SeasonWork work(lg);
        SeasonOutcome out(lg);
        Counts mine(lg.n_teams);

#pragma omp single
        result.threads_used = omp_get_num_threads();

        auto do_chunk = [&](int c) {
            const std::int64_t first = std::int64_t{c} * opt.chunk;
            const std::int64_t last = std::min(first + opt.chunk, opt.n_sims);
            for (std::int64_t s = first; s < last; ++s) {
                FastSeasonDraws draws(lg, opt.seed, static_cast<std::uint64_t>(s));
                simulate_season(lg, draws, opt.rule, work, out);
                mine.add(out);
                if (opt.keep_outcomes) {  // each season writes only its own slice
                    std::int32_t* dst = result.outcomes.data() + s * per;
                    dst = std::copy(out.reg_wins.begin(), out.reg_wins.end(), dst);
                    dst = std::copy(out.finalists.begin(), out.finalists.end(), dst);
                    dst = std::copy(out.champions.begin(), out.champions.end(), dst);
                    dst = std::copy(out.seeds.begin(), out.seeds.end(), dst);
                    *dst = out.champion;
                }
            }
        };
        if (opt.static_schedule) {
            // static: chunk c goes to thread c % threads, decided up front.
#pragma omp for schedule(static, 1)
            for (int c = 0; c < n_chunks; ++c) do_chunk(c);
        } else {
            // dynamic: the next free thread takes the next chunk.
#pragma omp for schedule(dynamic, 1)
            for (int c = 0; c < n_chunks; ++c) do_chunk(c);
        }

#pragma omp critical
        result.counts.merge(mine);
    }
    result.sim_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return result;
}

}  // namespace cfb
