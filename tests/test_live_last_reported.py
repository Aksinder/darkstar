"""GET /api/states freezes last_reported while a value is steady (found 2027-01-01).

A resting battery's SoC read 59 min "old" in the planner while HA heard it every few
seconds. Freshness must come from the live value, and never look better than HA says.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from backend.core.ha_timestamps import last_reported_template, with_live_report
from executor.actions import HAClient

NOW = datetime(2027, 1, 1, 21, 28, tzinfo=UTC)


def _iso(**ago: float) -> str:
    return (NOW - timedelta(**ago)).isoformat()


def _state(**ago: float) -> dict:
    return {"state": "97.7", "last_updated": _iso(**ago), "last_reported": _iso(**ago)}


@pytest.mark.asyncio
async def test_frozen_report_is_replaced_by_the_live_one():
    state = _state(minutes=63)
    out = await with_live_report(state, AsyncMock(return_value=_iso(seconds=2) + "\n"), NOW)
    assert out is not None
    assert out["last_reported"] == _iso(seconds=2)
    assert out["last_updated"] == state["last_updated"]  # value-change clock untouched
    assert state["last_reported"] == _iso(minutes=63)  # input not mutated


@pytest.mark.asyncio
async def test_fresh_state_costs_no_extra_call():
    lookup = AsyncMock()
    state = _state(seconds=5)
    assert await with_live_report(state, lookup, NOW) is state
    lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [None, "", "unknown", _iso(hours=5)])
async def test_unusable_or_older_answer_keeps_the_state(raw):
    state = _state(minutes=63)
    assert await with_live_report(state, AsyncMock(return_value=raw), NOW) is state


@pytest.mark.asyncio
async def test_failed_lookup_keeps_the_state():
    state = _state(minutes=63)
    lookup = AsyncMock(side_effect=TimeoutError("ha down"))
    assert await with_live_report(state, lookup, NOW) is state


@pytest.mark.asyncio
async def test_missing_state_or_timestamp_is_passed_through():
    lookup = AsyncMock()
    assert await with_live_report(None, lookup, NOW) is None
    assert await with_live_report({"state": "1"}, lookup, NOW) == {"state": "1"}
    lookup.assert_not_awaited()


def test_template_rejects_anything_but_an_entity_id():
    assert "states['sensor.battery_level']" in (
        last_reported_template("sensor.battery_level") or ""
    )
    for bad in ("", "none", "sensor.a'] }}", "sensor.a\n", "Sensor.A"):
        assert last_reported_template(bad) is None


@pytest.mark.asyncio
async def test_executor_client_reads_the_live_report():
    client = HAClient("http://ha.test", "t")
    old = datetime.now(UTC) - timedelta(hours=1)
    live = datetime.now(UTC).isoformat()
    state = {"state": "0", "last_updated": old.isoformat(), "last_reported": old.isoformat()}
    with (
        patch.object(client, "get_state", AsyncMock(return_value=state)),
        patch.object(client, "_fetch_last_reported", AsyncMock(return_value=live)) as fetch,
    ):
        out = await client.get_reported_state("sensor.charger_power")
    fetch.assert_awaited_once_with("sensor.charger_power")
    assert out is not None and out["last_reported"] == live


@pytest.mark.asyncio
@pytest.mark.parametrize(("live_age_min", "warns"), [(0, False), (90, True)])
async def test_resting_battery_warns_only_when_really_silent(tmp_path, caplog, live_age_min, warns):
    import yaml

    from backend.core.ha_client import get_initial_state
    from planner.preflight import check_soc_staleness

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "system": {"battery": {"capacity_kwh": 16.0}},
                "input_sensors": {"battery_soc": "sensor.battery_level"},
            }
        )
    )
    now = datetime.now(UTC)
    old = (now - timedelta(minutes=90)).isoformat()
    live = (now - timedelta(minutes=live_age_min)).isoformat()
    soc = {"state": "97.7", "last_updated": old, "last_reported": old}
    with (
        patch("backend.core.secrets.load_home_assistant_config", return_value={}),
        patch("backend.core.ha_client.get_ha_entity_state", AsyncMock(return_value=soc)),
        patch("backend.core.ha_client.get_ha_last_reported", AsyncMock(return_value=live)),
    ):
        initial = await get_initial_state(str(config_path))
    check_soc_staleness({"initial_state": initial}, now=now)
    assert ("DATA_STALE" in caplog.text) is warns
