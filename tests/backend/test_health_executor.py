"""The executor health check must actually run: it used to import a function that
did not exist, so the ImportError was swallowed and it never reported anything."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import backend.api.routers.executor as executor_router
from backend.api.routers.executor import executor_health_snapshot
from backend.health import HealthChecker


def _engine(
    *,
    alive: bool = True,
    enabled: bool = True,
    paused: bool = False,
    last_run_age_s: float | None = 60.0,
    last_run_status: str = "success",
    inactive_age_s: float | None = None,
):
    now = datetime.now(UTC)
    thread = MagicMock()
    thread.is_alive.return_value = alive
    return SimpleNamespace(
        _thread=thread,
        is_paused=paused,
        config=SimpleNamespace(enabled=enabled, interval_seconds=300),
        status=SimpleNamespace(
            last_run_at=None if last_run_age_s is None else now - timedelta(seconds=last_run_age_s),
            last_run_status=last_run_status,
            last_error="boom" if last_run_status == "error" else None,
        ),
        recent_errors=[],
        inverter_profile=None,
        last_inactive_at=None
        if inactive_age_s is None
        else now - timedelta(seconds=inactive_age_s),
    )


def _check(monkeypatch, engine, config: dict | None = None) -> list[str | None]:
    monkeypatch.setattr(executor_router, "_executor_engine", engine)
    checker = HealthChecker.__new__(HealthChecker)
    checker._config = config if config is not None else {"executor": {"enabled": True}}
    return [issue.code for issue in checker.check_executor()]


def test_healthy_executor_reports_nothing(monkeypatch):
    assert _check(monkeypatch, _engine()) == []


def test_dead_loop_is_critical(monkeypatch):
    assert _check(monkeypatch, _engine(alive=False)) == ["EXECUTOR_NOT_RUNNING"]


def test_stale_loop_is_reported(monkeypatch):
    assert _check(monkeypatch, _engine(last_run_age_s=3600)) == ["EXECUTOR_STALE"]


def test_failed_last_run_is_reported(monkeypatch):
    assert _check(monkeypatch, _engine(last_run_status="error")) == ["EXECUTOR_LAST_RUN_FAILED"]


def test_missing_engine_is_critical_only_when_enabled(monkeypatch):
    assert _check(monkeypatch, None) == ["EXECUTOR_NOT_INITIALIZED"]
    assert _check(monkeypatch, None, {"executor": {"enabled": False}}) == []


def test_check_never_creates_an_engine(monkeypatch):
    created = MagicMock()
    monkeypatch.setattr(executor_router, "get_executor_instance", created)
    _check(monkeypatch, None)
    created.assert_not_called()


@pytest.mark.parametrize("state", [{"paused": True}, {"enabled": False}])
def test_paused_or_disabled_is_healthy_and_never_stale(monkeypatch, state):
    engine = _engine(last_run_age_s=7200, **state)
    snapshot = executor_health_snapshot(engine)
    assert snapshot["is_healthy"] is True
    assert snapshot["is_stale"] is False
    assert _check(monkeypatch, engine) == []


def test_resume_after_long_pause_is_not_stale_before_first_tick():
    # Last tick two hours ago, but the loop was paused until ten seconds ago.
    snapshot = executor_health_snapshot(_engine(last_run_age_s=7200, inactive_age_s=10))
    assert snapshot["is_stale"] is False
    assert snapshot["last_run_age_seconds"] < 60


def test_naive_local_last_run_is_compared_in_local_time():
    engine = _engine()
    engine.status.last_run_at = datetime.now() - timedelta(seconds=60)
    engine.last_inactive_at = datetime.now(UTC) - timedelta(seconds=3600)
    snapshot = executor_health_snapshot(engine)
    assert 30 < snapshot["last_run_age_seconds"] < 120
    assert snapshot["is_stale"] is False
