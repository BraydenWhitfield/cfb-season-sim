#include "season.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace cfb {

namespace {

constexpr std::array<std::array<int, 2>, 4> kFirstRound{{{5, 12}, {6, 11}, {7, 10}, {8, 9}}};
constexpr std::array<int, 4> kQfVsFirstRound{3, 2, 1, 0};  // seed 1 meets the winner of 8v9 (game 3), ...
constexpr std::array<std::array<int, 2>, 2> kSemifinals{{{0, 3}, {1, 2}}};  // quarterfinal indices

// Win percentages are compared as exact fractions (season_ref uses Fraction):
// a/b > c/d  <=>  a*d > c*b, for positive denominators. 0 games counts as 1/2.
void pct(std::int64_t w, std::int64_t g, std::int64_t& num, std::int64_t& den) {
    if (g) { num = w; den = g; } else { num = 1; den = 2; }
}

// ---- 1-2. regular season and records (season_ref.regular_season, compute_records)
template <class Draws>
void regular_season(const League& lg, Draws& draws, SeasonWork& w) {
    std::fill(w.wins.begin(), w.wins.end(), 0);
    std::fill(w.losses.begin(), w.losses.end(), 0);
    std::fill(w.conf_wins.begin(), w.conf_wins.end(), 0);
    std::fill(w.conf_games.begin(), w.conf_games.end(), 0);
    std::fill(w.h2h.begin(), w.h2h.end(), 0);

    for (std::int32_t g = 0; g < lg.n_games; ++g) {
        std::int32_t hp, ap;
        if (lg.game_played[g]) {  // real result, fixed
            hp = lg.game_home_pts[g];
            ap = lg.game_away_pts[g];
        } else {
            const GameResult r = draws.regular(g);
            hp = r.home_pts;
            ap = r.away_pts;
        }
        const std::int32_t h = lg.game_home[g], a = lg.game_away[g];
        const std::int32_t win = hp > ap ? h : a, loss = hp > ap ? a : h;
        ++w.wins[win];
        ++w.losses[loss];
        if (lg.game_conf[g]) {
            ++w.conf_wins[win];
            ++w.conf_games[h];
            ++w.conf_games[a];
            // Head-to-head is only ever looked up between members of the same
            // conference, so only those pairs are stored.
            const std::int32_t c = lg.team_conf[win];
            if (c >= 0 && c == lg.team_conf[loss]) {
                const std::int32_t m = lg.conf_size(c);
                ++w.h2h[lg.h2h_offset[c] + lg.member_pos[win] * m + lg.member_pos[loss]];
            }
        }
    }
}

// ---- 3. conference standings (season_ref.conference_standings)
// Writes conference c's members, best first, to w.standings[member_start[c] ...].
void conference_standings(const League& lg, SeasonWork& w, std::int32_t c) {
    const std::int32_t m = lg.conf_size(c), base = lg.member_start[c];
    const std::int32_t* mem = lg.conf_members(c);
    const std::int32_t* h2h = w.h2h.data() + lg.h2h_offset[c];
    std::int64_t* cp_n = w.cp_num.data() + base;
    std::int64_t* cp_d = w.cp_den.data() + base;
    std::int64_t* hh_n = w.h2h_num.data() + base;
    std::int64_t* hh_d = w.h2h_den.data() + base;
    std::int64_t* op_n = w.op_num.data() + base;
    std::int64_t* op_d = w.op_den.data() + base;

    // Key 1: conference win %.
    for (std::int32_t i = 0; i < m; ++i) pct(w.conf_wins[mem[i]], w.conf_games[mem[i]], cp_n[i], cp_d[i]);
    // Key 2: win % in games among the teams tied with i on key 1.
    for (std::int32_t i = 0; i < m; ++i) {
        std::int64_t won = 0, lost = 0;
        for (std::int32_t j = 0; j < m; ++j) {
            if (j != i && cp_n[j] * cp_d[i] == cp_n[i] * cp_d[j]) {
                won += h2h[i * m + j];
                lost += h2h[j * m + i];
            }
        }
        pct(won, won + lost, hh_n[i], hh_d[i]);
    }
    // Key 3: overall win %.
    for (std::int32_t i = 0; i < m; ++i) {
        pct(w.wins[mem[i]], w.wins[mem[i]] + w.losses[mem[i]], op_n[i], op_d[i]);
    }

    // Sort member positions. stable_sort from ascending team id, like Python's
    // sorted(), so the order is the same even if every key ties.
    std::int32_t* order = w.standings.data() + base;
    std::iota(order, order + m, 0);
    std::stable_sort(order, order + m, [&](std::int32_t a, std::int32_t b) {
        std::int64_t x = cp_n[a] * cp_d[b], y = cp_n[b] * cp_d[a];
        if (x != y) return x > y;
        x = hh_n[a] * hh_d[b];
        y = hh_n[b] * hh_d[a];
        if (x != y) return x > y;
        x = op_n[a] * op_d[b];
        y = op_n[b] * op_d[a];
        if (x != y) return x > y;
        const double ra = lg.team_rating[mem[a]], rb = lg.team_rating[mem[b]];  // key 4: rating
        if (ra != rb) return ra > rb;
        return w.tiebreak[mem[a]] < w.tiebreak[mem[b]];                         // key 5: random
    });
    for (std::int32_t i = 0; i < m; ++i) order[i] = mem[order[i]];  // positions -> team ids
}

// ---- 5. committee ranking (season_ref.committee_ranking)
void committee_ranking(const League& lg, SeasonWork& w, const SeasonOutcome& out, Rule rule) {
    std::copy(w.wins.begin(), w.wins.end(), w.c_wins.begin());
    std::copy(w.losses.begin(), w.losses.end(), w.c_losses.begin());
    std::fill(w.ccg_p.begin(), w.ccg_p.end(), 0.0);  // benchmark's win probability in the title game
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        const std::int32_t s1 = out.finalists[2 * c], s2 = out.finalists[2 * c + 1];
        if (s1 < 0) continue;
        const bool host_is_seed1 = !lg.conf_ccg_neutral[c];
        const int site1 = host_is_seed1 ? 2 : 1;  // bench_p column for seed 1's site
        const int site2 = host_is_seed1 ? 0 : 1;
        w.ccg_p[s1] = lg.bench_p[s2 * 3 + site1];
        w.ccg_p[s2] = lg.bench_p[s1 * 3 + site2];
        const std::int32_t champ = out.champions[c];
        ++w.c_wins[champ];
        ++w.c_losses[champ == s1 ? s2 : s1];
    }

    std::iota(w.ranking.begin(), w.ranking.end(), 0);
    if (rule == Rule::Sor) {
        for (std::int32_t t = 0; t < lg.n_fbs; ++t) {
            w.sor[t] = static_cast<double>(w.c_wins[t]) - lg.bench_exp_reg[t] - w.ccg_p[t];
        }
        std::stable_sort(w.ranking.begin(), w.ranking.end(), [&](std::int32_t a, std::int32_t b) {
            if (w.sor[a] != w.sor[b]) return w.sor[a] > w.sor[b];
            if (lg.team_rating[a] != lg.team_rating[b]) return lg.team_rating[a] > lg.team_rating[b];
            return w.tiebreak[a] < w.tiebreak[b];
        });
    } else {
        std::stable_sort(w.ranking.begin(), w.ranking.end(), [&](std::int32_t a, std::int32_t b) {
            if (w.c_losses[a] != w.c_losses[b]) return w.c_losses[a] < w.c_losses[b];
            if (lg.team_rating[a] != lg.team_rating[b]) return lg.team_rating[a] > lg.team_rating[b];
            return w.tiebreak[a] < w.tiebreak[b];
        });
    }
}

// ---- 6. CFP field (season_ref.select_cfp): 5 best-ranked champions + 7 best others,
// seeded straight by ranking.
void select_cfp(const League& lg, SeasonWork& w, SeasonOutcome& out) {
    std::fill(w.is_champion.begin(), w.is_champion.end(), std::uint8_t{0});
    std::fill(w.in_field.begin(), w.in_field.end(), std::uint8_t{0});
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        if (out.champions[c] >= 0) w.is_champion[out.champions[c]] = 1;
    }
    int n_auto = 0;
    for (std::int32_t t : w.ranking) {
        if (n_auto == kAutoBids) break;
        if (w.is_champion[t]) { w.in_field[t] = 1; ++n_auto; }
    }
    int n_large = 0;
    for (std::int32_t t : w.ranking) {
        if (n_large == kFieldSize - n_auto) break;
        if (!w.in_field[t]) { w.in_field[t] = 2; ++n_large; }  // 2: at-large (not an auto bid)
    }
    int s = 0;
    for (std::int32_t t : w.ranking) {
        if (w.in_field[t]) out.seeds[s++] = t;
        if (s == kFieldSize) break;
    }
}

}  // namespace

Rule parse_rule(std::string_view name) {
    if (name == "sor") return Rule::Sor;
    if (name == "losses") return Rule::Losses;
    throw std::runtime_error("rule must be 'sor' or 'losses', not '" + std::string(name) + "'");
}

SeasonWork::SeasonWork(const League& lg)
    : wins(lg.n_teams), losses(lg.n_teams), conf_wins(lg.n_teams), conf_games(lg.n_teams), h2h(lg.h2h_size),
      tiebreak(lg.n_teams), standings(lg.members.size()), cp_num(lg.members.size()), cp_den(lg.members.size()),
      h2h_num(lg.members.size()), h2h_den(lg.members.size()), op_num(lg.members.size()),
      op_den(lg.members.size()), c_wins(lg.n_teams), c_losses(lg.n_teams), ccg_p(lg.n_teams), sor(lg.n_teams),
      ranking(lg.n_fbs), is_champion(lg.n_teams), in_field(lg.n_teams) {}

template <class Draws>
void simulate_season(const League& lg, Draws& draws, Rule rule, SeasonWork& w, SeasonOutcome& out) {
    for (std::int32_t t = 0; t < lg.n_teams; ++t) w.tiebreak[t] = draws.tiebreak(t);

    // 1-2. Regular season and records.
    regular_season(lg, draws, w);
    std::copy(w.wins.begin(), w.wins.end(), out.reg_wins.begin());

    // 3-4. Standings, title games, champions.
    std::fill(out.finalists.begin(), out.finalists.end(), -1);
    std::fill(out.champions.begin(), out.champions.end(), -1);
    for (std::int32_t c = 0; c < lg.n_conf; ++c) {
        if (!lg.conf_crowns[c]) continue;
        conference_standings(lg, w, c);
        const std::int32_t* order = w.standings.data() + lg.member_start[c];
        if (lg.conf_has_ccg[c]) {
            const std::int32_t s1 = order[0], s2 = order[1];
            const bool neutral = lg.conf_ccg_neutral[c] != 0;  // otherwise at #1's stadium
            const GameResult r = draws.title(c, prepare_matchup(lg.teams[s1], lg.teams[s2], neutral, lg.params));
            out.finalists[2 * c] = s1;
            out.finalists[2 * c + 1] = s2;
            out.champions[c] = r.home_pts > r.away_pts ? s1 : s2;
        } else {
            out.champions[c] = order[0];
        }
    }

    // 5-6. Committee ranking and CFP field.
    committee_ranking(lg, w, out, rule);
    select_cfp(lg, w, out);

    // 7. Playoff. The better seed is "home"; first-round games are at its stadium.
    auto game = [&](std::int32_t slot, int seed_a, int seed_b, bool neutral) {
        const int hi = std::min(seed_a, seed_b), lo = std::max(seed_a, seed_b);
        const std::int32_t h = out.seeds[hi - 1], a = out.seeds[lo - 1];
        const GameResult r = draws.playoff(slot, prepare_matchup(lg.teams[h], lg.teams[a], neutral, lg.params));
        return r.home_pts > r.away_pts ? hi : lo;
    };
    std::array<int, 4> fr{}, qf{};
    std::array<int, 2> sf{};
    for (int i = 0; i < 4; ++i) fr[i] = game(i, kFirstRound[i][0], kFirstRound[i][1], false);
    for (int i = 0; i < 4; ++i) qf[i] = game(4 + i, i + 1, fr[kQfVsFirstRound[i]], true);
    for (int k = 0; k < 2; ++k) sf[k] = game(8 + k, qf[kSemifinals[k][0]], qf[kSemifinals[k][1]], true);
    out.champion = out.seeds[game(10, sf[0], sf[1], true) - 1];
}

template void simulate_season<ExactSeasonDraws>(const League&, ExactSeasonDraws&, Rule, SeasonWork&, SeasonOutcome&);
template void simulate_season<FastSeasonDraws>(const League&, FastSeasonDraws&, Rule, SeasonWork&, SeasonOutcome&);

void Counts::add(const SeasonOutcome& o) {
    ++n_sims;
    for (std::size_t t = 0; t < o.reg_wins.size(); ++t) {
        wins_sum[t] += o.reg_wins[t];
        wins_sq_sum[t] += std::int64_t{o.reg_wins[t]} * o.reg_wins[t];
    }
    for (std::int32_t t : o.finalists) {
        if (t >= 0) ++made_ccg[t];
    }
    for (std::int32_t t : o.champions) {
        if (t >= 0) ++conf_champ[t];
    }
    for (int s = 0; s < kFieldSize; ++s) {
        ++cfp[o.seeds[s]];
        if (s < kByes) ++bye[o.seeds[s]];
    }
    ++title[o.champion];
}

void Counts::merge(const Counts& o) {
    n_sims += o.n_sims;
    for (auto [mine, theirs] : {std::pair{&wins_sum, &o.wins_sum}, std::pair{&made_ccg, &o.made_ccg},
                                std::pair{&conf_champ, &o.conf_champ}, std::pair{&cfp, &o.cfp},
                                std::pair{&bye, &o.bye}, std::pair{&title, &o.title},
                                std::pair{&wins_sq_sum, &o.wins_sq_sum}}) {
        for (std::size_t t = 0; t < mine->size(); ++t) (*mine)[t] += (*theirs)[t];
    }
}

}  // namespace cfb
