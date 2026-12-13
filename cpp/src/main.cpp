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
//
// Fast simulation (Philox, OpenMP) is added in the next PR. Exit code 0 on success, 1 on bad
// input files, 2 on bad arguments.
#include <charconv>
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
                 "       cfbsim --snapshot DIR --verify-seasons IN [--rule sor|losses] --out OUT\n");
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

bool write_file(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
    return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
    std::string snapshot_dir, dump_path, verify_in, out_path, league_path, seasons_in, rule = "sor";
    bool build_info = false, game_params = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        std::string* value = nullptr;
        if (a == "--build-info") build_info = true;
        else if (a == "--game-params") game_params = true;
        else if (a == "--snapshot") value = &snapshot_dir;
        else if (a == "--dump-snapshot") value = &dump_path;
        else if (a == "--verify-games") value = &verify_in;
        else if (a == "--out") value = &out_path;
        else if (a == "--dump-league") value = &league_path;
        else if (a == "--verify-seasons") value = &seasons_in;
        else if (a == "--rule") value = &rule;
        else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            usage();
            return 2;
        }
        if (value) {
            if (i + 1 >= argc) { usage(); return 2; }
            *value = argv[++i];
        }
    }

    try {
        if (build_info) {
            std::fputs(build_info_json().c_str(), stdout);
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
            cfb::verify_seasons(snapshot_dir, seasons_in, rule, out_path);
            return 0;
        }

        const cfb::Snapshot snap = cfb::load_snapshot(snapshot_dir);
        std::printf("%s\n", snap.meta.label.c_str());
        std::printf("%d season, as of week %d: %zu teams (%zu FBS), %zu conferences, %zu games\n", snap.meta.year,
                    snap.meta.as_of_week, snap.n_teams(), snap.n_fbs(), snap.n_conf(), snap.n_games());
        if (!dump_path.empty() && !write_file(dump_path, dump_snapshot(snap))) {
            std::fprintf(stderr, "error: cannot write %s\n", dump_path.c_str());
            return 1;
        }
        if (!league_path.empty() && !write_file(league_path, dump_league(cfb::League::from_snapshot(snap)))) {
            std::fprintf(stderr, "error: cannot write %s\n", league_path.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
