"""Download (or load from cache) everything one season needs.

Usage:
    python -m cfbsim.data.fetch --year 2025

About 7 API calls for a new season, and none once the cache is filled.
"""

from __future__ import annotations

import argparse

from cfbsim.data.cfbd import CFBDClient


def season_requests(year: int) -> list[tuple[str, dict]]:
    """(endpoint, params) pairs for one season."""
    return [
        ("teams/fbs", {"year": year}),
        ("games", {"year": year, "seasonType": "regular", "classification": "fbs"}),
        ("games", {"year": year, "seasonType": "postseason", "classification": "fbs"}),
        ("ratings/sp", {"year": year}),       # final SP+: hindsight, benchmark-only (option E)
        ("ratings/sp", {"year": year - 1}),   # prior-year SP+: preseason input (option A)
        ("rankings", {"year": year, "seasonType": "regular"}),
        ("rankings", {"year": year, "seasonType": "postseason"}),
    ]


def fetch_season(client: CFBDClient, year: int, refresh: bool = False) -> dict:
    out = {}
    for endpoint, params in season_requests(year):
        key = endpoint + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        out[key] = client.get(endpoint, refresh=refresh, **params)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, action="append", required=True,
                    help="season year; repeat for several")
    ap.add_argument("--refresh", action="store_true", help="ignore cache and re-download")
    args = ap.parse_args()

    client = CFBDClient()
    for year in args.year:
        for key, data in fetch_season(client, year, args.refresh).items():
            n = len(data) if isinstance(data, list) else 1
            print(f"{key:70s} {n:5d} rows")
    print(f"network calls this run: {client.calls_made}")


if __name__ == "__main__":
    main()
