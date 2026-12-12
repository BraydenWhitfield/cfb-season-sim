"""Possession-level simulation of one college football game.

How a game is simulated (details and calibration: docs/game_model.md):

1. Expected points. Each team's expected points come from its SP+ offense
   against the opponent's SP+ defense, plus special teams and home field.
   The expected margin then equals the rating gap plus home field.
2. Per-possession odds. Expected points are converted into the probability
   that one possession ends in a touchdown (7 pts) or a field goal (3 pts).
3. Regulation. Both teams get the same random number of possessions; each
   possession is one random draw. A coin flip decides who has the ball last;
   if that team trails by exactly 3, it plays for the tying field goal
   (higher field-goal chance on that one possession).
4. Overtime (if tied). College rules, simplified: rounds 1-2 each team gets one
   possession (TD = 7, FG = 3); from round 3, each team gets one two-point try.

Randomness: every game uses a fixed-length list of uniform random numbers
("draws"; layout in `DrawLayout`). By default they come from the generator
passed in, but they can also be supplied directly, which lets other versions
(vectorized NumPy, C++, CUDA) be checked for bit-identical results.
This module simulates ONE game at a time on purpose: it is the clear reference
version that faster (vectorized, C++, CUDA) versions are checked against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Team:
    """SP+ ratings, in points per game."""
    off: float          # points scored vs an average defense
    defense: float      # points allowed vs an average offense (lower is better)
    st: float = 0.0     # special-teams points


@dataclass(frozen=True)
class GameParams:
    # --- rating scale (from the snapshot's meta.json national averages)
    avg_off: float = 27.16          # expected points for an average team
    avg_def: float = 26.46
    home_field: float = 4.0         # points; snapshot meta "home_field_pts"

    # --- regulation
    poss_min: int = 11              # possessions per team: uniform on
    poss_max: int = 15              #   poss_min..poss_max (mean 13)
    fg_per_td: float = 0.37         # field goals per touchdown
    min_expected: float = 3.0       # floor on expected points per team
    max_score_prob: float = 0.90    # cap on P(TD) + P(FG) per possession
    late_fg_prob: float = 0.60      # P(FG) on the final possession when trailing by 3

    # --- overtime
    ot_td_avg: float = 0.45         # P(TD) on an OT possession, average matchup
    ot_fg_share: float = 0.60       # P(FG | no TD) on an OT possession
    two_pt_avg: float = 0.45        # P(two-point try succeeds), average matchup
    max_ot_rounds: int = 20         # then a coin flip decides (P < 1e-5 to get there)

    @property
    def mean_poss(self) -> float:
        return (self.poss_min + self.poss_max) / 2

    @classmethod
    def from_meta(cls, meta: dict, **overrides) -> "GameParams":
        """Rating-scale values from a snapshot's meta.json; other fields default."""
        na = meta["national_average"]
        values = {"avg_off": na["off"], "avg_def": na["def"],
                  "home_field": meta["tuning"]["home_field_pts"]}
        values.update(overrides)
        return cls(**values)


@dataclass(frozen=True)
class DrawLayout:
    """Positions of each random number in a game's draw list.

        [0]                         possession count
        [1 .. P]                    home possessions (only the first N used)
        [1+P .. 2P]                 away possessions
        [1+2P]                      who has the final possession (< 0.5: home)
        [2+2P .. 2+2P+2R-1]         overtime: round r uses home, away pairs
        [2+2P+2R]                   coin flip if still tied after R rounds
    with P = poss_max and R = max_ot_rounds."""
    poss_max: int
    max_ot_rounds: int

    @classmethod
    def of(cls, params: "GameParams") -> "DrawLayout":
        return cls(params.poss_max, params.max_ot_rounds)

    @property
    def n(self) -> int: return 0
    @property
    def home(self) -> int: return 1
    @property
    def away(self) -> int: return 1 + self.poss_max
    @property
    def last(self) -> int: return 1 + 2 * self.poss_max
    @property
    def ot(self) -> int: return 2 + 2 * self.poss_max
    @property
    def coin(self) -> int: return self.ot + 2 * self.max_ot_rounds
    @property
    def size(self) -> int: return self.coin + 1


def possession_count(u: float, params: "GameParams") -> int:
    """Uniform integer on poss_min..poss_max from one uniform draw."""
    return params.poss_min + int(u * (params.poss_max - params.poss_min + 1))


@dataclass(frozen=True)
class GameResult:
    home_pts: int
    away_pts: int
    ot_rounds: int  # 0 = decided in regulation


# ---------------------------------------------------------------- step 1

def expected_points(team: Team, opp: Team, params: GameParams) -> float:
    """Points `team` expects to score against `opp` at a neutral site.

    Offense rating, adjusted by how much worse (or better) than average the
    opposing defense is. So expected margin = (off - def + st) of one team minus
    the other's, i.e. the SP+ rating gap."""
    return team.off + (opp.defense - params.avg_def) + team.st


def matchup_expected_points(home: Team, away: Team, neutral: bool,
                            params: GameParams) -> tuple[float, float]:
    """Expected points (home, away), with home field split evenly."""
    hf = 0.0 if neutral else params.home_field / 2
    return (expected_points(home, away, params) + hf,
            expected_points(away, home, params) - hf)


# ---------------------------------------------------------------- step 2

def possession_probs(exp_pts: float, params: GameParams) -> tuple[float, float]:
    """(P(TD), P(FG)) for one possession, given expected points for the game.

    Points per possession e = exp_pts / mean_poss must equal 7*P(TD) + 3*P(FG),
    with P(FG) = fg_per_td * P(TD). Solving: P(TD) = e / (7 + 3*fg_per_td).
    Expected points are clipped so probabilities stay sensible."""
    r = params.fg_per_td
    max_pts = params.max_score_prob / (1 + r) * (7 + 3 * r) * params.mean_poss
    e = min(max(exp_pts, params.min_expected), max_pts) / params.mean_poss
    p_td = e / (7 + 3 * r)
    return p_td, r * p_td


# ---------------------------------------------------------------- step 3

def score_possessions(u: np.ndarray, p_td: float, p_fg: float) -> int:
    """Points from a sequence of possessions; u holds one uniform draw per
    possession. u < p_td -> TD; p_td <= u < p_td + p_fg -> FG; else no score."""
    tds = int(np.count_nonzero(u < p_td))
    fgs = int(np.count_nonzero(u < p_td + p_fg)) - tds
    return 7 * tds + 3 * fgs


def final_possession(u: float, p_td: float, p_fg: float, deficit: int,
                     params: GameParams) -> int:
    """Points from the last possession of regulation. `deficit` is how far
    the team with the ball trails (negative if leading). Trailing by exactly 3,
    the team plays for the tying field goal: P(FG) rises to late_fg_prob, and
    P(TD) is unchanged, so its chance of winning outright stays the same."""
    if deficit == 3:
        p_fg = max(p_fg, min(params.late_fg_prob, 1.0 - p_td))
    return 7 if u < p_td else (3 if u < p_td + p_fg else 0)


# ---------------------------------------------------------------- step 4

def _ot_strength(exp_pts: float, params: GameParams) -> float:
    """How much better than average this offense-vs-defense matchup is (1.0 = average)."""
    return max(exp_pts, params.min_expected) / params.avg_off


def _ot_possession(u: float, strength: float, params: GameParams) -> int:
    p_td = min(max(params.ot_td_avg * strength, 0.10), 0.85)
    p_fg = (1 - p_td) * params.ot_fg_share
    return 7 if u < p_td else (3 if u < p_td + p_fg else 0)


def _two_point_try(u: float, strength: float, params: GameParams) -> int:
    p = min(max(params.two_pt_avg * strength, 0.10), 0.85)
    return 2 if u < p else 0


# ---------------------------------------------------------------- game

def simulate_game(home: Team, away: Team, rng: np.random.Generator | None = None,
                  neutral: bool = False, params: GameParams = GameParams(),
                  draws: np.ndarray | None = None) -> GameResult:
    """Simulate one game.

    Uses one fixed-length list of uniform draws (see DrawLayout): taken from
    `rng` if `draws` is not given. A given seed or draw list always produces
    the same result."""
    L = DrawLayout.of(params)
    if draws is None:
        draws = rng.random(L.size)
    exp_h, exp_a = matchup_expected_points(home, away, neutral, params)
    td_h, fg_h = possession_probs(exp_h, params)
    td_a, fg_a = possession_probs(exp_a, params)

    # Regulation: same number of possessions for both teams.
    n = possession_count(draws[L.n], params)
    u_home = draws[L.home:L.home + n]
    u_away = draws[L.away:L.away + n]
    home_last = draws[L.last] < 0.5  # who has the ball at the end of the game

    # All possessions except the final one, then the final one, which can
    # depend on the score.
    if home_last:
        away_pts = score_possessions(u_away, td_a, fg_a)
        home_pts = score_possessions(u_home[:-1], td_h, fg_h)
        home_pts += final_possession(u_home[-1], td_h, fg_h, away_pts - home_pts, params)
    else:
        home_pts = score_possessions(u_home, td_h, fg_h)
        away_pts = score_possessions(u_away[:-1], td_a, fg_a)
        away_pts += final_possession(u_away[-1], td_a, fg_a, home_pts - away_pts, params)

    # Overtime.
    s_h, s_a = _ot_strength(exp_h, params), _ot_strength(exp_a, params)
    rounds = 0
    while home_pts == away_pts and rounds < params.max_ot_rounds:
        u_h, u_a = draws[L.ot + 2 * rounds], draws[L.ot + 2 * rounds + 1]
        rounds += 1
        if rounds <= 2:
            home_pts += _ot_possession(u_h, s_h, params)
            away_pts += _ot_possession(u_a, s_a, params)
        else:
            home_pts += _two_point_try(u_h, s_h, params)
            away_pts += _two_point_try(u_a, s_a, params)
    if home_pts == away_pts:  # still tied after max_ot_rounds: coin flip
        if draws[L.coin] < 0.5:
            home_pts += 2
        else:
            away_pts += 2

    return GameResult(home_pts, away_pts, rounds)
