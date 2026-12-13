"""Philox4x32-10 in NumPy: an independent check of the C++ fast mode.

The C++ fast mode (cpp/src/philox.hpp) draws season s's random numbers from
Philox stream (seed, s). This module computes the same streams in NumPy, so
`fast_season_draws` can turn them into a season_ref.SeasonDraws whose doubles
are u * 2^-32. season_ref.simulate_season on those draws must reproduce the
C++ fast mode season for season (tests/test_cpp_fast.py): integer thresholds
ceil(p * 2^32) make exactly the decisions the double comparisons make.

Stream layout (cuRAND's curand_init(seed, subsequence=season, offset=0)):
key = (seed lo, seed hi); number n is word n % 4 of
philox(counter = (n//4 lo, n//4 hi, season lo, season hi), key).
"""

from __future__ import annotations

import numpy as np

from cfbsim.game import DrawLayout
from cfbsim.season_ref import N_PLAYOFF_GAMES, League, SeasonDraws

M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
W0, W1 = 0x9E3779B9, 0xBB67AE85
MASK = np.uint64(0xFFFFFFFF)
TWO_POW_M32 = 2.0 ** -32


def philox4x32_10(ctr: np.ndarray, key: tuple[int, int]) -> np.ndarray:
    """ctr: (n, 4) uint32 counters -> (n, 4) uint32 outputs."""
    c = np.asarray(ctr, dtype=np.uint64).reshape(-1, 4).copy()
    k0, k1 = key[0] & 0xFFFFFFFF, key[1] & 0xFFFFFFFF
    for r in range(10):
        if r:
            k0, k1 = (k0 + W0) & 0xFFFFFFFF, (k1 + W1) & 0xFFFFFFFF
        p0, p1 = M0 * c[:, 0], M1 * c[:, 2]
        c = np.column_stack([(p1 >> np.uint64(32)) ^ c[:, 1] ^ np.uint64(k0), p1 & MASK,
                             (p0 >> np.uint64(32)) ^ c[:, 3] ^ np.uint64(k1), p0 & MASK])
    return c.astype(np.uint32)


def stream(seed: int, season: int, n: int, first: int = 0) -> np.ndarray:
    """Numbers first .. first+n-1 of season `season`'s stream (uint32)."""
    idx = np.arange(first, first + n, dtype=np.uint64)
    blocks = np.unique(idx >> np.uint64(2))
    ctr = np.column_stack([blocks & MASK, blocks >> np.uint64(32),
                           np.full_like(blocks, season & 0xFFFFFFFF), np.full_like(blocks, season >> 32)])
    out = philox4x32_10(ctr, (seed & 0xFFFFFFFF, seed >> 32))
    pos = np.searchsorted(blocks, idx >> np.uint64(2))
    return out[pos, (idx & np.uint64(3)).astype(np.int64)]


def fast_season_draws(league: League, seed: int, season: int) -> SeasonDraws:
    """The SeasonDraws that C++ fast mode uses for this season, as doubles u * 2^-32."""
    k = DrawLayout.of(league.params).size
    n_slots = league.n_games + league.n_conf + N_PLAYOFF_GAMES
    u = stream(seed, season, n_slots * k + league.n_teams).astype(np.float64) * TWO_POW_M32
    slots = u[: n_slots * k].reshape(n_slots, k)
    g, c = league.n_games, league.n_conf
    return SeasonDraws(slots[:g], slots[g:g + c], slots[g + c:], u[n_slots * k:])
