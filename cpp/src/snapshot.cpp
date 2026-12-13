#include "snapshot.hpp"

#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "csv.hpp"
#include "json.hpp"

namespace cfb {

namespace {

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void check_ids(const std::vector<std::int32_t>& ids, const char* file, const char* col) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != static_cast<std::int32_t>(i)) {
            throw std::runtime_error(std::string(file) + ": " + col + " must be 0..n-1 in order (row " +
                                     std::to_string(i) + " has " + std::to_string(ids[i]) + ")");
        }
    }
}

void check_range(const std::vector<std::int32_t>& v, std::int32_t lo, std::size_t n, const char* file,
                 const char* col) {
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i] < lo || v[i] >= static_cast<std::int32_t>(n)) {
            throw std::runtime_error(std::string(file) + " row " + std::to_string(i) + ": " + col + " = " +
                                     std::to_string(v[i]) + " is out of range");
        }
    }
}

SnapshotMeta read_meta(const std::filesystem::path& path) {
    json::Value j = json::parse(read_text(path));
    SnapshotMeta m;
    m.year = j["year"].integer();
    m.ratings = j["ratings"].string();
    m.label = j["label"].string();
    m.as_of_week = j["as_of_week"].integer();
    m.avg_off = j["national_average"]["off"].number();
    m.avg_def = j["national_average"]["def"].number();
    m.avg_st = j["national_average"]["st"].number();
    m.home_field_pts = j["tuning"]["home_field_pts"].number();
    m.last_regular_week = j["last_regular_week"].integer();
    return m;
}

}  // namespace

std::size_t Snapshot::n_fbs() const {
    return static_cast<std::size_t>(std::accumulate(team_is_fbs.begin(), team_is_fbs.end(), 0));
}

Snapshot load_snapshot(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) throw std::runtime_error("not a snapshot folder: " + dir.string());

    Snapshot s;
    s.meta = read_meta(dir / "meta.json");

    CsvTable t = CsvTable::read(dir / "teams.csv");
    check_ids(t.i32_col("team_id"), "teams.csv", "team_id");
    s.team_name = t.str_col("name");
    s.team_conf = t.i32_col("conf_id");
    s.team_is_fbs = t.flag_col("is_fbs");
    s.team_off = t.f64_col("off");
    s.team_def = t.f64_col("def");
    s.team_st = t.f64_col("st");
    s.team_rating = t.f64_col("rating");

    CsvTable c = CsvTable::read(dir / "conferences.csv");
    check_ids(c.i32_col("conf_id"), "conferences.csv", "conf_id");
    s.conf_name = c.str_col("name");
    s.conf_is_conference = c.flag_col("is_conference");
    s.conf_has_ccg = c.flag_col("has_ccg");
    s.conf_ccg_neutral = c.flag_col("ccg_neutral");
    s.conf_ccg_week = c.i32_col("ccg_week");
    s.conf_n_teams = c.i32_col("n_teams");

    CsvTable g = CsvTable::read(dir / "games.csv");
    check_ids(g.i32_col("game_id"), "games.csv", "game_id");
    s.game_week = g.i32_col("week");
    s.game_home = g.i32_col("home_id");
    s.game_away = g.i32_col("away_id");
    s.game_neutral = g.flag_col("neutral");
    s.game_conf = g.flag_col("conf_game");
    s.game_played = g.flag_col("played");
    s.game_home_pts = g.i32_col("home_pts");
    s.game_away_pts = g.i32_col("away_pts");

    // Cross-file checks: every id used as an array index must be in range,
    // because the simulator indexes arrays with them without further checks.
    check_range(s.team_conf, -1, s.n_conf(), "teams.csv", "conf_id");
    check_range(s.game_home, 0, s.n_teams(), "games.csv", "home_id");
    check_range(s.game_away, 0, s.n_teams(), "games.csv", "away_id");
    return s;
}

}  // namespace cfb
