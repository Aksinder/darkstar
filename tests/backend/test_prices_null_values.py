"""A null price from Nordpool costs as little as possible.

- A null in tomorrow's prices must not throw away today's good ones.
- A null in today's prices serves the last good series, never a series with a hole.
- The repair of a past day prices every other slot of that day.
"""

from unittest.mock import patch

import pytest

from backend.core import prices as P

from tests.backend.test_prices_resilience import _forecast_rows, _quarters, _run, cfg, local  # noqa: F401


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(P, "_fetch_fail_until", 0.0)
    monkeypatch.setattr(P, "_tomorrow_retry_at", 0.0)
    monkeypatch.setattr(P, "_last_good_series", [])
    monkeypatch.setattr(P, "_last_good_key", "")


def _with_null(day, index=40):
    rows = _quarters(day)
    rows[index]["value"] = None
    return rows


@pytest.mark.asyncio
async def test_null_tomorrow_keeps_today_and_uses_the_forecast(cfg):  # noqa: F811
    today, tomorrow = local(2026, 11, 10), local(2026, 11, 11)
    slots, _, fb = await _run(
        cfg,
        local(2026, 11, 10, 18),
        {today.date(): _quarters(today), tomorrow.date(): _with_null(tomorrow)},
        forecast=_forecast_rows(tomorrow),
    )
    fb.assert_called_once()
    assert len([s for s in slots if not s["price_is_forecast"]]) == 96
    assert len([s for s in slots if s["price_is_forecast"]]) == 96


@pytest.mark.asyncio
async def test_null_today_serves_the_last_good_series(cfg):  # noqa: F811
    day1, day2 = local(2026, 11, 10), local(2026, 11, 11)
    await _run(
        cfg,
        local(2026, 11, 10, 18),
        {day1.date(): _quarters(day1), day2.date(): _quarters(day2, 777.0)},
    )
    slots, _, _ = await _run(cfg, local(2026, 11, 11, 8), {day2.date(): _with_null(day2)})
    assert len(slots) == 64  # 08:00-24:00 without a hole
    assert {s["spot_price_sek_kwh"] for s in slots} == {0.777}


@pytest.mark.asyncio
async def test_null_in_a_past_day_skips_only_that_slot(cfg):  # noqa: F811
    day = local(2026, 11, 3)
    raw = {"areas": {"SE3": {"values": _with_null(day)}}}
    with patch.object(P.Prices, "fetch", return_value=raw):
        slots = await P.get_nordpool_data_for_date(day.date(), cfg)
    assert len(slots) == 95
    assert day.replace(hour=10) not in {s["start_time"] for s in slots}


@pytest.mark.asyncio
async def test_malformed_past_day_returns_empty(cfg):  # noqa: F811
    day = local(2026, 11, 3)
    rows = [{**r, "value": "n/a"} for r in _quarters(day)]
    with patch.object(P.Prices, "fetch", return_value={"areas": {"SE3": {"values": rows}}}):
        assert await P.get_nordpool_data_for_date(day.date(), cfg) == []
