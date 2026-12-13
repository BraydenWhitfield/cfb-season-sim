// cfbsim: the C++ season simulator's command-line program.
//
//   cfbsim --build-info                       print compiler and flags as JSON
//   cfbsim --snapshot DIR                     load a snapshot and print a summary
//   cfbsim --snapshot DIR --dump-snapshot F   also write every loaded array to F
//                                             as JSON (tests compare it to Python)
//   cfbsim --game-params [--snapshot DIR]     game model parameters as JSON
//                                             (defaults, or from the snapshot's meta)
//   cfbsim --verify-games IN --out OUT        verification mode: simulate games from
//                                             draw lists exported by Python (verify.hpp)
//   cfbsim --snapshot DIR --dump-league F     write the League's derived tables
//                                             (selection week, SOR benchmark) as JSON
//   cfbsim --snapshot DIR --verify-seasons IN [--rule sor|losses] --out OUT
//                                             verification mode: simulate whole seasons
//                                             from Python's SeasonDraws
//   cfbsim --snapshot DIR --sims N [options]  fast mode: Philox draws, OpenMP threads
//       --seed S          random seed (default 1); season s uses Philox stream (S, s)
//       --rule R          committee rule: sor (default) or losses
//       --threads T       OpenMP threads (default: all logical processors)
//       --chunk C         seasons per work item (default 256)
//       --home-field X    override the snapshot's home-field points (power checks)
//       --warmup W        first run W untimed seasons (seed + 1), like the NumPy
//                         benchmark's warm-up batch; also starts the threads
//       --schedule S      dynamic (default) or static: OpenMP loop schedule
//       --pin CPU         restrict the process to one logical CPU (benchmarks)
//       --odds F          odds table CSV (same format as Python's season.py)
//       --counts F        raw per-team tallies CSV (for statistical comparison)
//       --season-out F    every season's outcome (verify.hpp format; small runs)
//       --timing F        timing and build information as JSON
//   cfbsim --philox-block C0,C1,C2,C3,K0,K1   one raw Philox4x32-10 block (hex words)
//   cfbsim --philox-stream SEED,SEASON,N      first N numbers of a season's stream
//
// Exit code 0 on success, 1 on bad input files, 2 on bad arguments.
#include <omp.h>

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "build_info.hpp"
#include "game.hpp"
#include "league.hpp"
#include "output.hpp"
#include "philox.hpp"
#include "platform.hpp"
#include "run.hpp"
#include "snapshot.hpp"
#include "verify.hpp"

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: cfbsim --build-info\n"
                 "       cfbsim --snapshot DIR [--dump-snapshot FILE]\n"
                 "       cfbsim --game-params [--snapshot DIR]\n"
                 "       cfbsim --verify-games IN --out OUT\n"
                 "       cfbsim --snapshot DIR --dump-league FILE\n"
                 "       cfbsim --snapshot DIR --verify-seasons IN [--rule sor|losses] --out OUT\n"
                 "       cfbsim --snapshot DIR --sims N [--seed S] [--rule sor|losses] [--threads T]\n"
                 "              [--chunk C] [--home-field X] [--odds F] [--counts F] [--season-out F]\n"
                 "              [--timing F] [--warmup W] [--schedule dynamic|static] [--pin CPU]\n"
                 "       cfbsim --philox-block C0,C1,C2,C3,K0,K1\n"
                 "       cfbsim --philox-stream SEED,SEASON,N\n");
}

// --- tiny JSON writer for --dump-snapshot and --build-info ---------------

void write_string(std::string& out, std::string_view s) {
    out += '"';
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            out += buf;
        } else out += static_cast<char>(c);  // UTF-8 bytes pass through
    }
    out += '"';
}

void write_number(std::string& out, double v) {
    // Shortest text that reads back as exactly the same double (like Python's
    // repr), so the test can compare values with ==, not a tolerance.
    char buf[32];
    auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
    out.append(buf, end);
}

void write_number(std::string& out, std::int32_t v) { out += std::to_string(v); }
void write_number(std::string& out, std::uint8_t v) { out += std::to_string(v); }

void write_value(std::string& out, const std::string& v) { write_string(out, v); }
template <class T>
void write_value(std::string& out, T v) { write_number(out, v); }

class ObjectWriter {
public:
    explicit ObjectWriter(std::string& out) : out_(out) { out_ += '{'; }
    ~ObjectWriter() { out_ += "}"; }

    template <class T>
    void field(std::string_view key, const T& v) {
        key_(key);
        write_value(out_, v);
    }

    template <class T>
    void array(std::string_view key, const std::vector<T>& v) {
        key_(key);
        out_ += '[';
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i) out_ += ',';
            write_value(out_, v[i]);
        }
        out_ += ']';
    }

private:
    void key_(std::string_view key) {
        if (!first_) out_ += ",\n";
        first_ = false;
        write_string(out_, key);
        out_ += ": ";
    }
    std::string& out_;
    bool first_ = true;
};

std::string dump_snapshot(const cfb::Snapshot& s) {
    std::string out;
    {
        ObjectWriter w(out);
        const auto& m = s.meta;
        w.field("year", m.year);
        w.field("ratings", m.ratings);
        w.field("label", m.label);
        w.field("as_of_week", m.as_of_week);
        w.field("avg_off", m.avg_off);
        w.field("avg_def", m.avg_def);
        w.field("avg_st", m.avg_st);
        w.field("home_field_pts", m.home_field_pts);
        w.field("last_regular_week", m.last_regular_week);
        w.field("n_fbs", static_cast<std::int32_t>(s.n_fbs()));
        w.array("team_name", s.team_name);
        w.array("team_conf", s.team_conf);
        w.array("team_is_fbs", s.team_is_fbs);
        w.array("team_off", s.team_off);
        w.array("team_def", s.team_def);
        w.array("team_st", s.team_st);
        w.array("team_rating", s.team_rating);
        w.array("conf_name", s.conf_name);
        w.array("conf_is_conference", s.conf_is_conference);
        w.array("conf_has_ccg", s.conf_has_ccg);
        w.array("conf_ccg_neutral", s.conf_ccg_neutral);
        w.array("conf_ccg_week", s.conf_ccg_week);
        w.array("conf_n_teams", s.conf_n_teams);
        w.array("game_week", s.game_week);
        w.array("game_home", s.game_home);
        w.array("game_away", s.game_away);
        w.array("game_neutral", s.game_neutral);
        w.array("game_conf", s.game_conf);
        w.array("game_played", s.game_played);
        w.array("game_home_pts", s.game_home_pts);
        w.array("game_away_pts", s.game_away_pts);
    }
    out += '\n';
    return out;
}

std::string build_info_json() {
    std::string out;
    {
        ObjectWriter w(out);
        w.field("compiler", std::string(cfb::build_info::compiler_id) + " " + cfb::build_info::compiler_version);
        w.field("build_type", std::string(cfb::build_info::build_type));
        w.field("cxx_flags", std::string(cfb::build_info::cxx_flags));
    }
    out += '\n';
    return out;
}

std::string game_params_json(const cfb::GameParams& p) {
    std::string out;
    {
        ObjectWriter w(out);
        w.field("avg_off", p.avg_off);
        w.field("avg_def", p.avg_def);
        w.field("home_field", p.home_field);
        w.field("poss_min", p.poss_min);
        w.field("poss_max", p.poss_max);
        w.field("fg_per_td", p.fg_per_td);
        w.field("min_expected", p.min_expected);
        w.field("max_score_prob", p.max_score_prob);
        w.field("late_fg_prob", p.late_fg_prob);
        w.field("ot_td_avg", p.ot_td_avg);
        w.field("ot_fg_share", p.ot_fg_share);
        w.field("two_pt_avg", p.two_pt_avg);
        w.field("max_ot_rounds", p.max_ot_rounds);
        w.field("draw_layout_size", cfb::DrawLayout(p).size());
    }
    out += '\n';
    return out;
}

std::string dump_league(const cfb::League& lg) {
    std::string out;
    {
        ObjectWriter w(out);
        w.field("selection_week", lg.selection_week);
        w.field("n_games", lg.n_games);
        w.field("n_fbs", lg.n_fbs);
        w.field("bench_rating", lg.bench_rating);
        w.array("bench_p", lg.bench_p);  // flattened (n_teams x 3)
        w.array("bench_exp_reg", lg.bench_exp_reg);
        w.array("conf_crowns", lg.conf_crowns);
        w.array("member_start", lg.member_start);
        w.array("members", lg.members);
    }
    out += '\n';
    return out;
}

// Comma-separated unsigned integers (base 10, or 16 with base = 16).
std::vector<std::uint64_t> parse_list(std::string_view text, int base) {
    std::vector<std::uint64_t> out;
    while (true) {
        const std::size_t comma = text.find(',');
        const std::string_view item = text.substr(0, comma);
        std::uint64_t v = 0;
        auto [end, ec] = std::from_chars(item.data(), item.data() + item.size(), v, base);
        if (ec != std::errc() || end != item.data() + item.size() || item.empty()) {
            throw std::invalid_argument("bad number '" + std::string(item) + "'");
        }
        out.push_back(v);
        if (comma == std::string_view::npos) return out;
        text.remove_prefix(comma + 1);
    }
}

std::int64_t parse_int(const std::string& text, const char* what) {
    std::int64_t v = 0;
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
    if (ec != std::errc() || end != text.data() + text.size() || text.empty()) {
        throw std::invalid_argument(std::string("bad ") + what + " '" + text + "'");
    }
    return v;
}

std::string timing_json(const std::string& snapshot, const cfb::RunOptions& opt, const cfb::RunResult& r,
                        double load_seconds, const cfb::League& lg, std::int64_t warmup, int pinned_cpu) {
    std::string out;
    {
        ObjectWriter w(out);
        w.field("impl", std::string("cpp"));
        w.field("snapshot", snapshot);
        w.field("n_sims", static_cast<double>(opt.n_sims));
        w.field("seed", static_cast<double>(opt.seed));
        w.field("rule", std::string(opt.rule == cfb::Rule::Sor ? "sor" : "losses"));
        w.field("threads", static_cast<std::int32_t>(r.threads_used));
        w.field("chunk", opt.chunk);
        w.field("schedule", std::string(opt.static_schedule ? "static" : "dynamic"));
        w.field("warmup_seasons", static_cast<double>(warmup));
        w.field("pinned_cpu", static_cast<std::int32_t>(pinned_cpu));
        w.field("peak_mem_mib", cfb::peak_memory_mib());
        w.field("home_field", lg.params.home_field);
        w.field("load_seconds", load_seconds);
        w.field("sim_seconds", r.sim_seconds);
        w.field("seasons_per_second", r.sim_seconds > 0 ? opt.n_sims / r.sim_seconds : 0.0);
        w.field("omp_max_threads", static_cast<std::int32_t>(omp_get_max_threads()));
        w.field("compiler", std::string(cfb::build_info::compiler_id) + " " + cfb::build_info::compiler_version);
        w.field("build_type", std::string(cfb::build_info::build_type));
        w.field("cxx_flags", std::string(cfb::build_info::cxx_flags));
    }
    out += '\n';
    return out;
}

bool write_file(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
    return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
    std::string snapshot_dir, dump_path, verify_in, out_path, league_path, seasons_in, rule_name = "sor";
    std::string sims, seed = "1", threads = "0", chunk = "256", home_field, odds_path, counts_path, season_out,
        timing_path, philox_block, philox_stream, warmup = "0", schedule = "dynamic", pin;
    bool build_info = false, game_params = false;
    const std::pair<const char*, std::string*> valued[] = {
        {"--snapshot", &snapshot_dir}, {"--dump-snapshot", &dump_path}, {"--verify-games", &verify_in},
        {"--out", &out_path},          {"--dump-league", &league_path}, {"--verify-seasons", &seasons_in},
        {"--rule", &rule_name},        {"--sims", &sims},               {"--seed", &seed},
        {"--threads", &threads},       {"--chunk", &chunk},             {"--home-field", &home_field},
        {"--odds", &odds_path},        {"--counts", &counts_path},      {"--season-out", &season_out},
        {"--timing", &timing_path},    {"--philox-block", &philox_block}, {"--philox-stream", &philox_stream},
        {"--warmup", &warmup},         {"--schedule", &schedule},       {"--pin", &pin},
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--build-info") { build_info = true; continue; }
        if (a == "--game-params") { game_params = true; continue; }
        std::string* value = nullptr;
        for (const auto& [name, target] : valued) {
            if (a == name) value = target;
        }
        if (!value || i + 1 >= argc) {
            std::fprintf(stderr, value ? "missing value for %s\n" : "unknown argument: %s\n", argv[i]);
            usage();
            return 2;
        }
        *value = argv[++i];
    }

    try {
        if (build_info) {
            std::fputs(build_info_json().c_str(), stdout);
            return 0;
        }
        if (!philox_block.empty()) {
            const auto v = parse_list(philox_block, 16);
            if (v.size() != 6) throw std::invalid_argument("--philox-block needs 6 words");
            const cfb::PhiloxBlock out = cfb::philox4x32_10(
                cfb::PhiloxBlock{{static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
                                  static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3])}},
                static_cast<std::uint32_t>(v[4]), static_cast<std::uint32_t>(v[5]));
            std::printf("%08x %08x %08x %08x\n", out[0], out[1], out[2], out[3]);
            return 0;
        }
        if (!philox_stream.empty()) {
            const auto v = parse_list(philox_stream, 10);
            if (v.size() != 3) throw std::invalid_argument("--philox-stream needs SEED,SEASON,N");
            cfb::PhiloxStream stream(v[0], v[1]);
            for (std::uint64_t n = 0; n < v[2]; ++n) std::printf("%u\n", stream(n));
            return 0;
        }
        if (!verify_in.empty()) {
            if (out_path.empty()) { usage(); return 2; }
            cfb::verify_games(verify_in, out_path);
            return 0;
        }
        if (game_params) {
            cfb::GameParams p;
            if (!snapshot_dir.empty()) p = cfb::GameParams::from_meta(cfb::load_snapshot(snapshot_dir).meta);
            std::fputs(game_params_json(p).c_str(), stdout);
            return 0;
        }
        if (snapshot_dir.empty()) { usage(); return 2; }
        if (!seasons_in.empty()) {
            if (out_path.empty()) { usage(); return 2; }
            cfb::verify_seasons(snapshot_dir, seasons_in, rule_name, out_path);
            return 0;
        }

        if (!sims.empty()) {  // fast mode
            cfb::RunOptions opt;
            opt.n_sims = parse_int(sims, "--sims");
            opt.seed = static_cast<std::uint64_t>(parse_int(seed, "--seed"));
            opt.rule = cfb::parse_rule(rule_name);
            opt.threads = static_cast<int>(parse_int(threads, "--threads"));
            opt.chunk = static_cast<std::int32_t>(parse_int(chunk, "--chunk"));
            opt.keep_outcomes = !season_out.empty();
            if (opt.n_sims < 1 || opt.threads < 0 || opt.chunk < 1) throw std::invalid_argument("--sims, --threads or --chunk out of range");
            if (schedule != "dynamic" && schedule != "static") throw std::invalid_argument("--schedule must be dynamic or static");
            opt.static_schedule = schedule == "static";
            const std::int64_t n_warmup = parse_int(warmup, "--warmup");
            if (n_warmup < 0) throw std::invalid_argument("--warmup must be >= 0");
            int pinned_cpu = -1;
            if (!pin.empty()) {
                pinned_cpu = static_cast<int>(parse_int(pin, "--pin"));
                if (!cfb::pin_to_cpu(pinned_cpu)) throw std::invalid_argument("cannot pin to CPU " + pin);
            }

            const auto t0 = std::chrono::steady_clock::now();
            const cfb::Snapshot snap = cfb::load_snapshot(snapshot_dir);
            cfb::GameParams params = cfb::GameParams::from_meta(snap.meta);
            if (!home_field.empty()) {
                double hf = 0.0;
                auto [end, ec] = std::from_chars(home_field.data(), home_field.data() + home_field.size(), hf);
                if (ec != std::errc() || end != home_field.data() + home_field.size()) {
                    throw std::invalid_argument("bad --home-field '" + home_field + "'");
                }
                params.home_field = hf;
            }
            const cfb::League lg = cfb::League::from_snapshot(snap, params);
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            if (n_warmup > 0) {  // untimed: page faults, thread start-up, clock ramp-up
                cfb::RunOptions w = opt;
                w.n_sims = n_warmup;
                w.seed = opt.seed + 1;
                w.keep_outcomes = false;
                (void)cfb::run_fast(lg, w);
            }
            const cfb::RunResult r = cfb::run_fast(lg, opt);
            std::printf("%s\n", snap.meta.label.c_str());
            std::printf("%lld seasons, %d threads: %.3f s (%.0f seasons/s)\n", static_cast<long long>(opt.n_sims),
                        r.threads_used, r.sim_seconds, opt.n_sims / r.sim_seconds);
            if (!odds_path.empty()) cfb::write_odds_csv(odds_path, snap, lg, r.counts);
            if (!counts_path.empty()) cfb::write_counts_csv(counts_path, snap, r.counts);
            if (!season_out.empty()) cfb::write_season_results(season_out, lg, r);
            if (!timing_path.empty() && !write_file(timing_path, timing_json(snapshot_dir, opt, r, load_s, lg, n_warmup, pinned_cpu))) {
                throw std::runtime_error("cannot write " + timing_path);
            }
            return 0;
        }

        const cfb::Snapshot snap = cfb::load_snapshot(snapshot_dir);
        std::printf("%s\n", snap.meta.label.c_str());
        std::printf("%d season, as of week %d: %zu teams (%zu FBS), %zu conferences, %zu games\n", snap.meta.year,
                    snap.meta.as_of_week, snap.n_teams(), snap.n_fbs(), snap.n_conf(), snap.n_games());
        if (!dump_path.empty() && !write_file(dump_path, dump_snapshot(snap))) {
            throw std::runtime_error("cannot write " + dump_path);
        }
        if (!league_path.empty() && !write_file(league_path, dump_league(cfb::League::from_snapshot(snap)))) {
            throw std::runtime_error("cannot write " + league_path);
        }
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
