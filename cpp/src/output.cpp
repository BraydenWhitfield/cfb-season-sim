#include "output.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace cfb {

namespace {

std::ofstream open_out(const std::filesystem::path& path, std::ios::openmode mode = std::ios::out) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream f(path, mode | std::ios::binary);  // binary: "\n" line ends, like Python's writer
    if (!f) throw std::runtime_error("cannot write " + path.string());
    return f;
}

std::string fmt6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

// A CSV field, quoted only if needed (like Python's csv module).
std::string csv_field(const std::string& s) {
    if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
    std::string out = "\"";
    for (char ch : s) {
        if (ch == '"') out += '"';
        out += ch;
    }
    return out + "\"";
}

}  // namespace

void write_odds_csv(const std::filesystem::path& path, const Snapshot& snap, const League& lg, const Counts& c) {
    const double n = static_cast<double>(c.n_sims);
    const std::vector<std::int64_t>* cols[] = {&c.made_ccg, &c.conf_champ, &c.cfp, &c.bye, &c.title};
    const char* names[] = {"p_ccg", "p_conf", "p_cfp", "p_bye", "p_title"};

    // Sorted like season.odds_rows: CFP odds, then title odds (both descending), then name.
    std::vector<std::int32_t> order(lg.n_fbs);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
        const double ca = c.cfp[a] / n, cb = c.cfp[b] / n, ta = c.title[a] / n, tb = c.title[b] / n;
        if (ca != cb) return ca > cb;
        if (ta != tb) return ta > tb;
        return snap.team_name[a] < snap.team_name[b];
    });

    std::ofstream f = open_out(path);
    f << "team,conference,rating,mean_wins";
    for (const char* name : names) f << ',' << name << ',' << name << "_se";
    f << '\n';
    for (std::int32_t t : order) {
        char rating[64];
        std::snprintf(rating, sizeof rating, "%.2f0000", snap.team_rating[t]);  // Python: round(r, 2), then %.6f
        f << csv_field(snap.team_name[t]) << ',' << csv_field(snap.conf_name[snap.team_conf[t]]) << ',' << rating
          << ',' << fmt6(c.wins_sum[t] / n);
        for (const auto* col : cols) {
            const double v = (*col)[t] / n;
            f << ',' << fmt6(v) << ',' << fmt6(std::sqrt(v * (1 - v) / n));
        }
        f << '\n';
    }
    if (!f) throw std::runtime_error("error writing " + path.string());
}

void write_counts_csv(const std::filesystem::path& path, const Snapshot& snap, const Counts& c) {
    std::ofstream f = open_out(path);
    f << "team_id,team,n_sims,wins_sum,wins_sq_sum,made_ccg,conf_champ,cfp,bye,title\n";
    for (std::size_t t = 0; t < snap.n_teams(); ++t) {
        f << t << ',' << csv_field(snap.team_name[t]) << ',' << c.n_sims << ',' << c.wins_sum[t] << ','
          << c.wins_sq_sum[t] << ',' << c.made_ccg[t] << ',' << c.conf_champ[t] << ',' << c.cfp[t] << ','
          << c.bye[t] << ',' << c.title[t] << '\n';
    }
    if (!f) throw std::runtime_error("error writing " + path.string());
}

void write_season_results(const std::filesystem::path& path, const League& lg, const RunResult& r) {
    const std::int64_t per = outcome_size(lg);
    const std::int64_t n_seasons = static_cast<std::int64_t>(r.outcomes.size()) / per;
    if (n_seasons != r.counts.n_sims) throw std::runtime_error("season outcomes were not kept for this run");
    std::ofstream f = open_out(path);
    f.write("CFBSRES1", 8);
    const std::int32_t header[4] = {static_cast<std::int32_t>(n_seasons), lg.n_teams, lg.n_conf, kFieldSize};
    f.write(reinterpret_cast<const char*>(header), sizeof header);
    f.write(reinterpret_cast<const char*>(r.outcomes.data()),
            static_cast<std::streamsize>(r.outcomes.size() * sizeof(std::int32_t)));
    f.write(reinterpret_cast<const char*>(&r.counts.n_sims), sizeof r.counts.n_sims);
    for (const auto* v : {&r.counts.wins_sum, &r.counts.made_ccg, &r.counts.conf_champ, &r.counts.cfp,
                          &r.counts.bye, &r.counts.title}) {
        f.write(reinterpret_cast<const char*>(v->data()), static_cast<std::streamsize>(v->size() * sizeof(std::int64_t)));
    }
    if (!f) throw std::runtime_error("error writing " + path.string());
}

}  // namespace cfb
