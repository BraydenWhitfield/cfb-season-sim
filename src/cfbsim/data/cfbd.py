"""Minimal CollegeFootballData.com API client with an on-disk JSON cache.

The free tier allows 1,000 calls per month, so every response is cached under
data/raw/ and reused on later runs. A cached request never touches the network.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

BASE_URL = "https://api.collegefootballdata.com"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "raw"


class CFBDError(RuntimeError):
    pass


def cache_path(cache_dir: Path, endpoint: str, params: dict[str, Any]) -> Path:
    """Deterministic file path for a request, e.g. ratings/sp/year=2025.json."""
    parts = [p for p in endpoint.strip("/").split("/") if p]
    name = "_".join(f"{k}={params[k]}" for k in sorted(params)) or "all"
    return cache_dir.joinpath(*parts, f"{name}.json")


class CFBDClient:
    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        session: requests.Session | None = None,
    ):
        if api_key is None:
            load_dotenv(REPO_ROOT / ".env")
            api_key = os.environ.get("CFBD_API_KEY") or None
        self._api_key = api_key
        self.cache_dir = Path(cache_dir)
        self._session = session or requests.Session()
        self.calls_made = 0  # network calls this process (cache hits excluded)

    def get(self, endpoint: str, refresh: bool = False, **params: Any) -> Any:
        """GET an endpoint, serving from cache unless refresh=True."""
        path = cache_path(self.cache_dir, endpoint, params)
        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))

        if not self._api_key:
            raise CFBDError("CFBD_API_KEY is not set (add it to .env)")
        resp = self._session.get(
            f"{BASE_URL}/{endpoint.strip('/')}",
            params=params,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=60,
        )
        self.calls_made += 1
        if resp.status_code == 401:
            raise CFBDError("401 Unauthorized: check CFBD_API_KEY")
        if resp.status_code == 429:
            raise CFBDError("429: monthly quota or rate limit reached")
        if resp.status_code != 200:
            raise CFBDError(f"{resp.status_code} from {endpoint}: {resp.text[:200]}")

        data = resp.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return data

    def usage(self) -> Any:
        """Quota info (tier, remaining calls). Never cached. The docs don't say
        whether /info counts against the quota, so it is counted here."""
        resp = self._session.get(
            f"{BASE_URL}/info",
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=30,
        )
        self.calls_made += 1
        resp.raise_for_status()
        return resp.json()
