import json

import pytest

from cfbsim.data.cfbd import CFBDClient, CFBDError, cache_path


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else []
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.requests.append((url, params, headers))
        return self.response


def test_cache_path_is_deterministic_and_sorted(tmp_path):
    a = cache_path(tmp_path, "ratings/sp", {"year": 2025, "team": "X"})
    b = cache_path(tmp_path, "/ratings/sp/", {"team": "X", "year": 2025})
    assert a == b == tmp_path / "ratings" / "sp" / "team=X_year=2025.json"


def test_second_get_is_served_from_cache(tmp_path):
    session = FakeSession(FakeResponse(payload=[{"team": "A"}]))
    client = CFBDClient(api_key="secret", cache_dir=tmp_path, session=session)

    first = client.get("teams/fbs", year=2025)
    second = client.get("teams/fbs", year=2025)

    assert first == second == [{"team": "A"}]
    assert client.calls_made == 1
    assert len(session.requests) == 1


def test_refresh_bypasses_cache(tmp_path):
    session = FakeSession(FakeResponse(payload=[1]))
    client = CFBDClient(api_key="secret", cache_dir=tmp_path, session=session)
    client.get("games", year=2025)
    client.get("games", refresh=True, year=2025)
    assert client.calls_made == 2


def test_key_sent_as_bearer_and_not_written_to_cache(tmp_path):
    session = FakeSession(FakeResponse(payload=[{"ok": True}]))
    client = CFBDClient(api_key="secret-key-123", cache_dir=tmp_path, session=session)
    client.get("ratings/sp", year=2025)

    _, _, headers = session.requests[0]
    assert headers["Authorization"] == "Bearer secret-key-123"
    for f in tmp_path.rglob("*"):
        assert "secret-key-123" not in str(f)
        if f.is_file():
            assert "secret-key-123" not in f.read_text()


def test_missing_key_fails_only_when_network_needed(tmp_path):
    cached = cache_path(tmp_path, "teams/fbs", {"year": 2025})
    cached.parent.mkdir(parents=True)
    cached.write_text("[]")
    client = CFBDClient(api_key="", cache_dir=tmp_path, session=FakeSession(FakeResponse()))

    assert client.get("teams/fbs", year=2025) == []
    with pytest.raises(CFBDError, match="CFBD_API_KEY"):
        client.get("teams/fbs", year=2024)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_raise_and_do_not_cache(tmp_path, status):
    client = CFBDClient(api_key="k", cache_dir=tmp_path, session=FakeSession(FakeResponse(status)))
    with pytest.raises(CFBDError):
        client.get("games", year=2025)
    assert not any(tmp_path.rglob("*.json"))
