from __future__ import annotations

import pytest

import slipstream.data.fastf1_pipeline as pipeline_module
from slipstream.data.fastf1_pipeline import _call_public_api


def test_rate_limit_retries_with_bounded_backoff(monkeypatch) -> None:
    attempts = 0
    sleeps: list[float] = []

    def call() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("Too Many Requests")
        return "ok"

    monkeypatch.setattr(pipeline_module.time, "sleep", sleeps.append)

    assert _call_public_api(call) == "ok"
    assert attempts == 3
    assert sleeps == [5.0, 10.0]


def test_other_public_api_errors_are_not_retried(monkeypatch) -> None:
    attempts = 0

    def call() -> None:
        nonlocal attempts
        attempts += 1
        raise ValueError("invalid response")

    monkeypatch.setattr(pipeline_module.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="invalid response"):
        _call_public_api(call)
    assert attempts == 1
