from __future__ import annotations

import io
import urllib.error
from pathlib import Path

from slipstream.data import bootstrap


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self) -> bytes:
        return b'[{"date":"2026-12-06T12:00:00Z","rainfall":1}]'


def test_weather_retries_rate_limit_and_honors_retry_after(monkeypatch, tmp_path: Path) -> None:
    attempts = 0
    sleeps: list[float] = []

    def urlopen(request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise urllib.error.HTTPError(
                request.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "0"},
                io.BytesIO(b""),
            )
        return _Response()

    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(bootstrap.time, "sleep", sleeps.append)

    frame = bootstrap._download_weather(123, tmp_path / "weather.parquet")

    assert attempts == 3
    assert sleeps == [0.0, 0.0]
    assert frame["rainfall"].tolist() == [1]
    assert (tmp_path / "weather.parquet").exists()
