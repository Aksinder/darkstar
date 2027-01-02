import asyncio
import contextlib
import logging
import math
import re
import threading
import time as _time
from collections.abc import AsyncGenerator, Callable, Coroutine
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytz
import yaml

from backend.core import secrets
from backend.core.ev_arrival import (
    OVERRIDE_AUTO,
    OVERRIDE_FORCE_OFF,
    come_home_probability,
    load_arrival_profile,
    reserve_kwh,
)
from backend.core.ev_presence import ev_is_home, haversine_km
from backend.core.ha_timestamps import (
    last_reported_template,
    reading_timestamp,
    with_live_report,
)
from backend.core.load_windows import (
    MODE_WINDOW,
    load_mode,
    plan_windows_for_load,
    windows_to_iso,
)
from backend.health import set_load_forecast_status

logger = logging.getLogger("darkstar.core.ha_client")

# Shared Home Assistant HTTP clients (port of upstream fdc75330, made opt-in per loop).
# A fresh httpx.AsyncClient per call built a new SSL context every time - real CPU on
# the 2-vCPU box. Only LONG-LIVED loops opt in: the FastAPI server loop (lifespan) and
# the executor's background loop. Each gets its own client, because a client's pool is
# bound to the loop that first used it. Every other loop (short asyncio.run loops in
# recorder/ml scripts, to_thread helpers) gets a per-call client closed on exit, exactly
# as before - caching those would leak sockets until GC once the loop is gone.
# Value None = loop registered, client not created yet.
_ha_http_clients: dict[asyncio.AbstractEventLoop, httpx.AsyncClient | None] = {}
_ha_http_clients_lock = threading.Lock()


def enable_shared_ha_http_client() -> None:
    """Opt the CURRENT running loop in to a shared HA client.

    Call only from a long-lived loop that will call close_ha_http_client() on exit.
    """
    loop = asyncio.get_running_loop()
    with _ha_http_clients_lock:
        for dead in [lp for lp in _ha_http_clients if lp.is_closed()]:
            _ha_http_clients.pop(dead, None)
        _ha_http_clients.setdefault(loop, None)


def _shared_client_for(loop: asyncio.AbstractEventLoop) -> httpx.AsyncClient | None:
    with _ha_http_clients_lock:
        if loop not in _ha_http_clients:
            return None
        client = _ha_http_clients[loop]
        if client is None or client.is_closed is not False:
            client = httpx.AsyncClient()
            _ha_http_clients[loop] = client
        return client


@contextlib.asynccontextmanager
async def ha_http_client() -> AsyncGenerator[httpx.AsyncClient]:
    """Yield an httpx client for one HA call.

    On a registered loop: the shared client, left open. Anywhere else: a fresh client,
    closed on exit. Callers pass their own per-request ``timeout=``.
    """
    shared = _shared_client_for(asyncio.get_running_loop())
    if shared is not None:
        yield shared
        return
    async with httpx.AsyncClient() as client:
        yield client


async def close_ha_http_client() -> None:
    """Close the current loop's shared client and opt the loop out again."""
    loop = asyncio.get_running_loop()
    with _ha_http_clients_lock:
        client = _ha_http_clients.pop(loop, None)
    if client is not None and client.is_closed is False:
        await client.aclose()
        logger.info("Closed shared Home Assistant HTTP client")


def _reset_ha_http_clients_for_tests() -> None:
    """Forget every registration (test isolation only; does not close clients)."""
    with _ha_http_clients_lock:
        _ha_http_clients.clear()


# Last good EV SoC per charger, and how long it may stand in for a missing reading.
#
# This was 6 h — "shorter than a night", so a hold could not plan a whole night on a
# stale number. That reasoning had the risks backwards. A hold that expires at 02:49 does
# not produce a cautious plan; it drops the car out of the plan in the middle of the
# cheapest window, hours before a 07:30 departure. Meanwhile the number it was protecting
# against barely moves: a parked car's SoC does not change at all, and a charging car's
# only rises, bounded by its own charge limit.
#
# 24 h keeps the cliff outside any single charging window while still refusing to plan on
# a reading old enough that the car has probably been driven since.
_LAST_GOOD_EV_SOC: dict[str, tuple[float, float]] = {}
_EV_SOC_HOLD_S = 24 * 3600.0

# Last readable presence per charger, same shape and the same reasoning as the SoC hold:
# a tracker that stopped answering has not told us the car left. 24 h, because the risk it
# guards (planning on a stale location) is far smaller than the risk it removes (dropping
# a car that is sitting on the drive, plugged in, with a morning deadline).
_LAST_GOOD_EV_HOME: dict[str, tuple[bool, float]] = {}
_EV_HOME_HOLD_S = 24 * 3600.0
# Plug sensor, same disease as the two above. 2026-09-10 20:42 the Tesla Fleet
# integration went dark; binary_sensor.my_tesla_charge_cable read "unknown", the
# bool coercion made that "unplugged", and a car sitting in its cable at 33 % got
# nothing for eleven hours. Hold the last READABLE answer; only a sensor that
# positively says "off" unplugs the car.
_LAST_GOOD_EV_PLUG: dict[str, tuple[bool, float]] = {}
_EV_PLUG_HOLD_S = 24 * 3600.0

# The three holds above are backed by disk (backend/core/ev_hold_store.py) once the
# application has enabled it, so an add-on restart during a blackout of the car's
# entities does not turn a plugged-in car into "never read -> unplugged".
_HOLD_NAMESPACE = "planner"


def restore_ev_holds() -> None:
    """Refill the hold dicts from disk. Called once at startup, after the store is
    enabled. A reading already in memory wins if it is newer than the persisted one."""
    from backend.core import ev_hold_store

    persisted = ev_hold_store.load(_HOLD_NAMESPACE)
    targets: tuple[tuple[str, dict[str, Any], type], ...] = (
        ("soc", cast("dict[str, Any]", _LAST_GOOD_EV_SOC), float),
        ("home", cast("dict[str, Any]", _LAST_GOOD_EV_HOME), bool),
        ("plug", cast("dict[str, Any]", _LAST_GOOD_EV_PLUG), bool),
    )
    restored = 0
    for kind, memory, want in targets:
        for key, (value, ts) in persisted.get(kind, {}).items():
            if want is bool and not isinstance(value, bool):
                continue
            if want is float and (isinstance(value, bool) or not isinstance(value, int | float)):
                continue
            held = memory.get(key)
            if held is None or held[1] < ts:
                memory[key] = (want(value), ts)
                restored += 1
    if restored:
        logger.info("EV holds: restored %d last-good reading(s) from disk", restored)


def _persist_ev_holds() -> None:
    """Hand the current holds to the store (throttled there; a no-op when it is off)."""
    from backend.core import ev_hold_store

    if not ev_hold_store.is_enabled():
        return
    ev_hold_store.save(
        _HOLD_NAMESPACE,
        {
            "soc": dict(_LAST_GOOD_EV_SOC),
            "home": dict(_LAST_GOOD_EV_HOME),
            "plug": dict(_LAST_GOOD_EV_PLUG),
        },
        _time.time(),
    )
_UNREADABLE_STATES = ("", "unknown", "unavailable", "none")


def _as_float(value: Any) -> float | None:
    """Best-effort float, or None (for optional lat/lon/attribute values)."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def make_ha_headers(token: str) -> dict[str, str]:
    """Return headers for Home Assistant REST calls."""
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


async def gather_sensor_reads(
    reads: list[tuple[str, Callable[[], Coroutine[Any, Any, Any]]]],
    context: str = "sensor_batch",
) -> dict[str, Any]:
    """Run multiple sensor reads concurrently using asyncio.gather().

    Args:
        reads: List of (name, coroutine_factory) pairs. Each factory is called
               to produce a coroutine (e.g., lambda: get_ha_sensor_float(entity_id)).
        context: Label included in log messages to identify the call site.

    Returns:
        Dict mapping each name to its result value, or None if that read failed.
    """
    names = [name for name, _ in reads]
    coros = [fn() for _, fn in reads]
    raw = await asyncio.gather(*coros, return_exceptions=True)

    out: dict[str, Any] = {}
    failures = 0
    for name, result in zip(names, raw, strict=True):
        if isinstance(result, Exception):
            logger.warning("[%s] Sensor read failed for '%s': %s", context, name, result)
            out[name] = None
            failures += 1
        else:
            out[name] = result

    if failures > 0 and failures == len(reads):
        logger.warning("[%s] All %d sensor reads failed", context, failures)

    return out


async def get_ha_entity_state(entity_id: str) -> dict[str, Any] | None:
    """Fetch a single entity state from Home Assistant asynchronously."""
    ha_config = secrets.load_home_assistant_config()
    url = ha_config.get("url")
    token = ha_config.get("token")

    if not url or not token or not entity_id:
        print(
            f"[get_ha_entity_state] Missing config: url={bool(url)}, token={bool(token)}, entity={entity_id}"
        )
        return None

    endpoint = f"{url.rstrip('/')}/api/states/{entity_id}"
    try:
        async with ha_http_client() as client:
            response = await client.get(endpoint, headers=make_ha_headers(token), timeout=10.0)
            response.raise_for_status()
            data = response.json()
            return data
    except Exception as exc:
        print(f"Warning: Could not fetch HA entity {entity_id}: {exc}")
        return None


async def get_ha_last_reported(entity_id: str) -> str | None:
    """Live ``last_reported`` (ISO) via a template; None if HA cannot tell.

    The REST state carries a frozen copy, see backend/core/ha_timestamps.py.
    """
    template = last_reported_template(entity_id)
    ha_config = secrets.load_home_assistant_config()
    url = ha_config.get("url")
    token = ha_config.get("token")
    if template is None or not url or not token:
        return None
    try:
        async with ha_http_client() as client:
            response = await client.post(
                f"{url.rstrip('/')}/api/template",
                headers=make_ha_headers(token),
                json={"template": template},
                timeout=5.0,
            )
            response.raise_for_status()
            return response.text
    except Exception as exc:
        logger.warning("Could not read last_reported for %s: %s", entity_id, exc)
        return None


def _state_float(state: dict[str, Any] | None) -> float | None:
    """Parse an HA state's value as float; None if missing/unknown/unavailable."""
    if not state:
        return None

    raw_value = state.get("state")
    if raw_value in (None, "unknown", "unavailable"):
        return None

    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


# A car counts as "charging now" from this power upward. Well below any charger's
# minimum (6 A single-phase = 1.4 kW), well above standby/preconditioning noise.
EV_CHARGING_NOW_MIN_KW = 0.5


async def get_ha_sensor_float(entity_id: str) -> float | None:
    """Return numeric state of HA sensor asynchronously."""
    return _state_float(await get_ha_entity_state(entity_id))


async def get_ha_sensor_kw_normalized(entity_id: str) -> float | None:
    """Return numeric state of HA sensor normalized to kW (scales W to kW)."""
    state_data = await get_ha_entity_state(entity_id)
    if not state_data:
        return None

    raw_value = state_data.get("state")
    if raw_value in (None, "unknown", "unavailable"):
        return None

    try:
        value = float(raw_value)
        # Check units
        attributes = state_data.get("attributes", {})
        unit = str(attributes.get("unit_of_measurement", "")).upper()
        if unit == "W":
            return value / 1000.0
        return value
    except (TypeError, ValueError):
        return None


def _normalize_energy_to_kwh(value: float, unit: str | None) -> float:
    """Normalize energy value to kWh based on Home Assistant unit_of_measurement.

    Handles common energy units: Wh, kWh, MWh with case-insensitive matching.
    Uses magnitude-based heuristic when no unit is specified.

    Args:
        value: The raw numeric value from HA
        unit: The unit_of_measurement attribute from HA state

    Returns:
        Value normalized to kWh
    """
    if not unit:
        if value > 100_000:
            result = value / 1000.0
            logger.info(
                "Energy normalization: %s (no unit) → %s kWh (Wh inferred from magnitude)",
                value,
                result,
            )
            return result
        logger.debug("Energy normalization: %s (no unit) → %s kWh (assumed kWh)", value, value)
        return value

    unit_clean = re.sub(r"[^A-Z0-9]", "", str(unit).upper())

    if unit_clean in ("WH", "WATTHOUR", "WATTHOURS"):
        result = value / 1000.0
        logger.debug(
            "Energy normalization: %s %s → %s kWh (from unit_of_measurement)", value, unit, result
        )
        return result
    elif unit_clean in ("KWH", "KILOWATTHOUR", "KILOWATTHOURS"):
        logger.debug(
            "Energy normalization: %s %s → %s kWh (from unit_of_measurement)", value, unit, value
        )
        return value
    elif unit_clean in ("MWH", "MEGAWATTHOUR", "MEGAWATTHOURS"):
        result = value * 1000.0
        logger.debug(
            "Energy normalization: %s %s → %s kWh (from unit_of_measurement)", value, unit, result
        )
        return result
    else:
        logger.warning(
            "Energy normalization: unknown unit '%s' for value %s, assuming kWh", unit, value
        )
        return value


async def get_energy_from_power_history(
    entity_id: str,
    start: datetime,
    end: datetime,
    *,
    idle_kw: float | None = None,
) -> float | None:
    """Fetch power sensor history and compute energy via average power x time.

    ``idle_kw``: see :func:`integrate_power_history_kwh` (standby cutoff).

    Returns energy in kWh, or None if history unavailable.
    """
    ha_config = secrets.load_home_assistant_config()
    url = ha_config.get("url")
    token = ha_config.get("token")

    if not url or not token or not entity_id:
        return None

    api_url = f"{url.rstrip('/')}/api/history/period/{start.isoformat()}"
    params = {
        "filter_entity_id": entity_id,
        "end_time": end.isoformat(),
        "significant_changes_only": False,
        "minimal_response": False,
    }

    try:
        async with ha_http_client() as client:
            response = await client.get(
                api_url, headers=make_ha_headers(token), params=params, timeout=12.0
            )
            response.raise_for_status()
            data = response.json()

        if not data or not data[0]:
            return None

        return integrate_power_history_kwh(
            data[0],
            start,
            end,
            idle_kw=idle_kw,
            fallback_unit=await _current_unit_if_series_has_none(entity_id, data[0]),
            entity_id=entity_id,
        )

    except Exception as exc:
        logger.warning("get_energy_from_power_history(%s): %s", entity_id, exc)
        return None


async def get_power_history_batch(
    entity_ids: list[str],
    start: datetime,
    end: datetime,
) -> dict[str, list[dict[str, Any]]] | None:
    """HA state history of several entities over [start, end] in ONE request.

    Returns ``{entity_id: states}`` (an entity HA returned nothing for is absent),
    or None when HA is not configured or the request failed.
    """
    ha_config = secrets.load_home_assistant_config()
    url = ha_config.get("url")
    token = ha_config.get("token")
    wanted = [e for e in dict.fromkeys(entity_ids) if e]
    if not url or not token or not wanted:
        return None

    api_url = f"{url.rstrip('/')}/api/history/period/{start.isoformat()}"
    params = {
        "filter_entity_id": ",".join(wanted),
        "end_time": end.isoformat(),
        "significant_changes_only": False,
        "minimal_response": False,
    }
    try:
        async with ha_http_client() as client:
            response = await client.get(
                api_url, headers=make_ha_headers(token), params=params, timeout=12.0
            )
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        logger.warning("get_power_history_batch(%s): %s", ",".join(wanted), exc)
        return None

    result: dict[str, list[dict[str, Any]]] = {}
    for series in cast("list[Any]", data or []):
        if not isinstance(series, list) or not series:
            continue
        entity = (
            str(cast("dict[str, Any]", series[0]).get("entity_id", ""))
            if isinstance(series[0], dict)
            else ""
        )
        if entity:
            result[entity] = series
    # A series with no unit anywhere gets the entity's current unit written into (a copy
    # of) its first state, so callers that integrate the raw states need no extra plumbing.
    for entity, series in list(result.items()):
        unit = await _current_unit_if_series_has_none(entity, series)
        if unit:
            first = dict(series[0])
            first["attributes"] = {**(first.get("attributes") or {}), "unit_of_measurement": unit}
            result[entity] = [first, *series[1:]]
    return result


# Entities already warned about for a missing/unknown power unit (once per process).
_power_unit_warned: set[str] = set()


def _state_unit(state: Any) -> str | None:
    """The non-empty ``unit_of_measurement`` an HA state carries, else None."""
    if not isinstance(state, dict):
        return None
    attributes = cast("dict[str, Any]", state).get("attributes")
    if not isinstance(attributes, dict):
        return None
    unit = str(cast("dict[str, Any]", attributes).get("unit_of_measurement") or "").strip()
    return unit or None


def _power_kw_factor(unit: str | None) -> float | None:
    """Multiplier taking a power value in ``unit`` to kW; None for an unrecognised unit.

    HA spells milliwatt "mW" and megawatt "MW", so those two match case-sensitively
    first; everything else (W, kW, MW, GW) is case-insensitive.
    """
    if not unit:
        return None
    if unit == "mW":
        return 1e-6
    return {"W": 1e-3, "KW": 1.0, "MW": 1e3, "GW": 1e6}.get(unit.upper())


def _parse_power_samples(
    states: list[dict[str, Any]],
    *,
    fallback_unit: str | None = None,
    entity_id: str | None = None,
) -> tuple[list[tuple[datetime, float]], list[float]]:
    """HA power-sensor states -> (time-sorted (timestamp, kW) points, untimed kW values).

    unknown/unavailable/unparsable AND non-finite values are skipped: "nan"/"inf"
    parse as floats and a single one poisons the whole integral (nan) or makes it
    infinite.

    Unit resolution, per sample (mW / W / kW / MW / GW):

    1. the unit the sample itself carries;
    2. else the unit of the nearest earlier state that carries one, INCLUDING
       unknown/unavailable states. HA's history API answers with a minimal response
       (the ``minimal_response`` key enables it by mere presence), so only the first
       state of a series has attributes -- and when that state is ``unavailable`` it
       is the only place the unit lives;
    3. else the first unit found anywhere later in the series;
    4. else ``fallback_unit`` (the entity's current state, resolved by the caller);
    5. else kW, with a warning once per entity.

    The unit used to be read once, from the first NUMERIC sample. A W sensor that was
    unavailable at the start of the window was then read as kW: 1000x too high (a
    water heater idling at ~1 W became 1 kW of phantom heating).
    """
    points: list[tuple[datetime, float]] = []
    bare_kw: list[float] = []
    first_unit = next((u for u in map(_state_unit, states) if u), None) or fallback_unit
    unit: str | None = None

    for state in states:
        # Learn the unit BEFORE the value can be skipped.
        unit = _state_unit(state) or unit

        state_val = state.get("state", "")
        if state_val in ("unknown", "unavailable", "", None):
            continue
        try:
            value = float(state_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue

        sample_unit = unit or first_unit
        factor = _power_kw_factor(sample_unit)
        if factor is None:
            key = entity_id or "<unknown entity>"
            if key not in _power_unit_warned:
                _power_unit_warned.add(key)
                logger.warning(
                    "Power history for %s has %s; assuming kW",
                    key,
                    f"unrecognised unit {sample_unit!r}" if sample_unit else "no unit",
                )
            factor = 1.0  # Assume kW
        kw = value * factor

        raw_ts = state.get("last_changed") or state.get("last_updated")
        ts: datetime | None = None
        if isinstance(raw_ts, str):
            try:
                ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            except ValueError:
                ts = None
        elif isinstance(raw_ts, datetime):
            ts = raw_ts
        if ts is not None and ts.tzinfo is None:
            # HA timestamps are UTC when the offset is missing.
            ts = ts.replace(tzinfo=UTC)

        if ts is None:
            bare_kw.append(kw)
        else:
            points.append((ts, kw))

    points.sort(key=lambda p: p[0])
    return points, bare_kw


async def _current_unit_if_series_has_none(
    entity_id: str, states: list[dict[str, Any]]
) -> str | None:
    """The entity's current unit when ``states`` is non-empty yet carries none at all.

    One extra state read, only in that (rare) case; None when the series already has a
    unit or the lookup fails.
    """
    if not states or any(_state_unit(s) for s in states):
        return None
    try:
        return _state_unit(await get_ha_entity_state(entity_id))
    except Exception:
        return None


def integrate_power_history_kwh(
    states: list[dict[str, Any]],
    start: datetime,
    end: datetime,
    *,
    idle_kw: float | None = None,
    fallback_unit: str | None = None,
    entity_id: str | None = None,
) -> float | None:
    """Time-weighted integral of a power-sensor history over [start, end], in kWh.

    The old implementation was an UNWEIGHTED mean of the state changes times the
    window length. State-change history is event-driven, so a 5-minute element
    burst contributes dozens of samples while a long idle stretch contributes
    one — the mean was dominated by whichever mode changed most often, not by
    time. Live consequence (2026-08-25): the house VVB's 3.5 kW bursts landed as
    0.000 kWh whenever the (mis-chosen) window caught the idle side, and would
    have been over-counted with a correct window. Each sample now covers exactly
    the span until the next sample (clamped to the window), i.e. the standard
    step-function integral of HA state history.

    A sample whose value is unknown/unavailable/unparsable/non-finite is skipped
    and the previous numeric value carries across the gap — the sensor's last
    report is the best estimate of what the element was doing while it was mute.

    ``idle_kw``: when set, a sample at or below it counts as 0 kW (standby draw —
    electronics, a spa's circulation pump — is not heating; same rule as the
    executor's ``idle_power_w``). None integrates the raw power.

    Samples without a parsable timestamp fall back to the legacy mean-times-
    duration estimate, so callers that only have bare values still get an answer.

    ``fallback_unit`` / ``entity_id``: see :func:`_parse_power_samples`.
    Returns None when no numeric samples exist at all.
    """
    points, bare_kw = _parse_power_samples(states, fallback_unit=fallback_unit, entity_id=entity_id)
    if idle_kw is not None:
        points = [(ts, 0.0 if kw <= idle_kw else kw) for ts, kw in points]
        bare_kw = [0.0 if kw <= idle_kw else kw for kw in bare_kw]

    if not points:
        if not bare_kw:
            return None
        duration_hours = (end - start).total_seconds() / 3600.0
        return (sum(bare_kw) / len(bare_kw)) * duration_hours

    total_kwh = 0.0
    for i, (ts, kw) in enumerate(points):
        seg_start = max(ts, start)
        seg_end = min(points[i + 1][0], end) if i + 1 < len(points) else end
        if seg_end > seg_start:
            total_kwh += kw * (seg_end - seg_start).total_seconds() / 3600.0
    return total_kwh


def integrate_power_history_split_kwh(
    states: list[dict[str, Any]],
    start: datetime,
    end: datetime,
) -> tuple[float, float] | None:
    """Sign-split step integral of a SIGNED power history over [start, end].

    Returns ``(positive_kwh, negative_kwh)`` — each held interval is booked to the
    side of its own sign, the negative side as a magnitude — so a net meter that
    imports for 5 minutes and exports for 10 yields both flows instead of their
    difference. Same sample rules as :func:`integrate_power_history_kwh`;
    untimed samples are not supported here (None). None when nothing is numeric.
    """
    # Only the first state of a minimal history response names its entity.
    entity_id = next(
        (str(s["entity_id"]) for s in states if isinstance(s, dict) and s.get("entity_id")),
        None,
    )
    points, _ = _parse_power_samples(states, entity_id=entity_id)
    if not points:
        return None
    positive = 0.0
    negative = 0.0
    for i, (ts, kw) in enumerate(points):
        seg_start = max(ts, start)
        seg_end = min(points[i + 1][0], end) if i + 1 < len(points) else end
        if seg_end > seg_start:
            kwh = kw * (seg_end - seg_start).total_seconds() / 3600.0
            if kwh >= 0:
                positive += kwh
            else:
                negative -= kwh
    return positive, negative


_TRUE_STATES = {"on", "true", "yes", "1", "armed_away", "armed_home", "armed_night"}


async def get_ha_bool_or_none(entity_id: str) -> bool | None:
    """Tri-state read: True/False for a readable entity, None when it cannot answer.

    ``get_ha_bool`` folds "unknown"/"unavailable"/missing into False, which is the
    right default for a vacation flag and the wrong one for a plug sensor — an
    integration that stopped talking has not said the cable is out. Callers that
    hold a last-good value need to see the difference.
    """
    state = await get_ha_entity_state(entity_id)
    if not state:
        return None
    raw = str(state.get("state", "")).strip().lower()
    if raw in _UNREADABLE_STATES:
        return None
    return raw in _TRUE_STATES


async def _control_paused_via(entities: Any) -> str | None:
    """The first control-pause entity that reads ``on``, else None.

    The planner-side twin of the executor's control_pause_entity, with the same
    fail-safe direction: an unreadable helper is NOT a pause, or one HA hiccup would
    silently drop a device out of the plan.
    """
    # A single entity may be written as a bare string in YAML; iterating that would
    # ask HA for each CHARACTER and never see the pause.
    if isinstance(entities, str):
        entities = [entities]
    for ent_any in cast("list[Any]", entities or []):
        ent = str(ent_any or "").strip()
        if not ent:
            continue
        try:
            raw = await get_ha_entity_state(ent)
        except Exception as exc:
            logger.warning(
                "control_pause read failed for %s (%s) - treating as NOT paused", ent, exc
            )
            continue
        if raw and str(raw.get("state", "")).strip().lower() == "on":
            return ent
    return None


async def get_ha_bool(entity_id: str) -> bool:
    """Return True if entity is 'on', 'true', 'armed', etc."""
    state = await get_ha_entity_state(entity_id)
    if not state:
        return False

    raw = str(state.get("state", "")).lower()
    # Common 'on' states in Home Assistant
    true_states = {"on", "true", "yes", "1", "armed_away", "armed_home", "armed_night"}
    is_true = raw in true_states
    if is_true and "vacation" in entity_id:
        print(f"DEBUG: Vacation mode detected TRUE. Raw state: '{raw}' from entity '{entity_id}'")
    return is_true


def _water_day_bucket_start(now: datetime, defer_hours: float, tz: Any) -> datetime:
    """Start of the water day-bucket that ``now`` belongs to, matching kepler.

    kepler (planner/solver/kepler.py:888-893) buckets each slot by its LOCAL date,
    moving slots whose local hour is < ``defer_up_to_hours`` into the PREVIOUS day.
    Equivalently the day boundary is at wall-clock hour ``ceil(defer_hours)`` local
    (00:00 when defer_hours == 0). This applies the identical rule to ``now`` so the
    heated-today window is exactly the current bucket [boundary_hour:00, now], never
    a naive local-midnight window when defer differs.
    """
    boundary_hour = math.ceil(defer_hours) if defer_hours > 0 else 0
    boundary_hour = max(0, min(23, boundary_hour))
    bucket_date = now.date()
    if defer_hours > 0 and now.hour < defer_hours:
        bucket_date = bucket_date - timedelta(days=1)
    naive = datetime(bucket_date.year, bucket_date.month, bucket_date.day, boundary_hour, 0, 0)
    # pytz tz => use localize; stdlib/zoneinfo tz => replace(tzinfo=...)
    localize = getattr(tz, "localize", None)
    if callable(localize):
        return cast("datetime", localize(naive))
    return naive.replace(tzinfo=tz)


async def get_water_heated_today_by_tank(config: dict[str, Any]) -> dict[str, float]:
    """MEASURED, per-tank water energy already delivered in the current day-bucket.

    COLD-SHOWER-SAFE by construction:
      * SOURCE is measured, per-tank: summed ONLY from the learning store's
        ``slot_device_energy`` rows (savings-v2, device_id == heater id) over the
        current day-bucket. That sum is integrated per 15-min slot by the recorder and
        cannot exceed what actually ran. We deliberately do NOT fall back to a direct
        power-history integral over the (multi-hour) bucket: mean-of-samples x a long
        window can OVER-estimate, and over-crediting would zero the reliability floor.
      * CONSERVATIVE: every value is clamped to ``[0, min_kwh_per_day]`` so a big
        draw-day can never credit MORE than the daily floor (which would zero the
        cold-shower backstop). When a tank has NO store rows (sparse DB / store read
        failed), it credits 0.0 — the safe OVER-heating direction, never under-heating.

    Returns ``{heater_id: heated_today_kwh}`` for enabled heaters; empty on failure.
    """
    result: dict[str, float] = {}
    try:
        water_heaters = [wh for wh in config.get("water_heaters", []) if wh.get("enabled", True)]
        # Cyclic loads are credited by the same rule: the recorder writes their
        # per-slot energy under their id, and the pre-scheduler deducts it from
        # today's need exactly as kepler does for a tank. Same clamp, same
        # zero-on-uncertainty direction (over-run a filter, never under-run it).
        # mode: window loads (room heaters) have no daily need to credit against.
        water_heaters = water_heaters + [
            c
            for c in cast(
                "list[dict[str, Any] | list[Any] | str | float | None]",
                config.get("cyclic_loads", []) or [],
            )
            if isinstance(c, dict)
            and c.get("enabled", True)
            and load_mode(c) != MODE_WINDOW
        ]
        if not water_heaters:
            return {}

        wh_cfg = config.get("water_heating", {})
        defer_hours = float(wh_cfg.get("defer_up_to_hours", 0.0) or 0.0)
        tz = pytz.timezone(config.get("timezone", "Europe/Stockholm"))
        now = datetime.now(tz)
        bucket_start = _water_day_bucket_start(now, defer_hours, tz)

        # 1) Preferred source: measured per-tank rows from the learning store.
        seen_ids: set[str] = set()
        measured_by_id: dict[str, float] = {}
        db_path = config.get("learning", {}).get("sqlite_path", "data/planner_learning.db")
        store: Any = None
        try:
            from backend.learning.store import LearningStore

            store = LearningStore(db_path, tz)
            rows = await store.get_device_energy_rows_between(
                bucket_start.isoformat(), now.isoformat()
            )
            for r in rows:
                did = str(r.get("device_id", ""))
                if not did:
                    continue
                measured_by_id[did] = measured_by_id.get(did, 0.0) + float(r.get("kwh", 0.0) or 0.0)
                seen_ids.add(did)
        except Exception as exc:  # store unavailable => fall back per-tank below
            logger.warning(
                "heated_today: slot_device_energy read failed (%s); using power history", exc
            )
        finally:
            if store is not None:
                with contextlib.suppress(Exception):
                    await store.close()

        # 2) Per-tank: credit ONLY the store's summed per-slot measured energy, clamped.
        # The store sum cannot exceed what actually ran (it is integrated per 15-min slot
        # by the recorder). A direct power-history integral over the whole multi-hour
        # bucket, by contrast, can OVER-estimate (mean-of-samples x long duration), and
        # over-crediting would drive kepler's day_min to 0 and zero the reliability floor
        # -> cold shower. So a tank with NO store rows (sparse DB, or the store read
        # raised above leaving seen_ids empty) credits 0.0 = the safe OVER-heat direction,
        # never under-heat. Do NOT reintroduce a long-window power-history fallback here.
        for wh in water_heaters:
            hid = str(wh.get("id", ""))
            if not hid:
                continue
            min_kwh = float(wh.get("min_kwh_per_day", 0.0) or 0.0)
            if hid in seen_ids:
                credited = max(0.0, min(measured_by_id.get(hid, 0.0), min_kwh))
                source = "store"
            else:
                credited = 0.0  # no trusted measurement -> over-heat, never under-heat
                source = "no_store_rows"

            result[hid] = credited
            logger.info(
                "heated_today[%s]: credited=%.3f kWh (min_kwh=%.2f, bucket_start=%s, source=%s)",
                hid,
                credited,
                min_kwh,
                bucket_start.isoformat(),
                source,
            )
        return result
    except Exception as exc:
        logger.warning("heated_today crediting failed; falling back to 0.0 for all tanks: %s", exc)
        return {}


async def get_water_absorption_stats(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-tank MEASURED absorption stats for the planner's absorption cap (2026-08-10).

    Returns ``{heater_id: {"absorbed_today_kwh": float, "absorbed_daily_avg_kwh": float | None}}``.

    - ``absorbed_today_kwh``: UNCLAMPED slot_device_energy sum for the current
      day-bucket. Deliberately separate from get_water_heated_today_by_tank, whose
      values are clamped to [0, min_kwh] for the cold-shower-safe reliability floor —
      the cap needs the raw number or a boost-heavy morning leaves it too generous.
    - ``absorbed_daily_avg_kwh``: trailing mean over the previous 7 COMPLETE
      day-buckets, divided by the fixed window length (a day the tank absorbed
      nothing is a real zero — the thermostat was satisfied — not missing data).
      This is thermostat-limited measured intake, i.e. the honest estimate of
      draw + standing losses. None when the window holds no rows for the tank
      (fresh install / new device) => the adapter applies NO cap => fail-open.

    Failure of any kind returns {} — callers must treat missing stats as "no cap".
    """
    result: dict[str, dict[str, Any]] = {}
    try:
        water_heaters = [wh for wh in config.get("water_heaters", []) if wh.get("enabled", True)]
        if not water_heaters:
            return {}

        wh_cfg = config.get("water_heating", {})
        defer_hours = float(wh_cfg.get("defer_up_to_hours", 0.0) or 0.0)
        tz = pytz.timezone(config.get("timezone", "Europe/Stockholm"))
        now = datetime.now(tz)
        bucket_start = _water_day_bucket_start(now, defer_hours, tz)
        window_start = bucket_start - timedelta(days=7)

        db_path = config.get("learning", {}).get("sqlite_path", "data/planner_learning.db")
        store: Any = None
        today_by_id: dict[str, float] = {}
        window_by_id: dict[str, float] = {}
        covered_days_by_id: dict[str, set[Any]] = {}
        try:
            from backend.learning.store import LearningStore

            store = LearningStore(db_path, tz)
            rows = await store.get_device_energy_rows_between(
                window_start.isoformat(), now.isoformat()
            )
            for r in rows:
                did = str(r.get("device_id", ""))
                if not did:
                    continue
                kwh = float(r.get("kwh", 0.0) or 0.0)
                # Datetime comparison, NOT string: slot_start is a local-offset ISO
                # string, and during the autumn DST fall-back the repeated hour makes
                # lexicographic order diverge from time order ("02:xx+02:00" sorts
                # above "02:yy+01:00") — the repo's recurring tz-trap class.
                try:
                    slot_dt = datetime.fromisoformat(str(r.get("slot_start", "")))
                except (TypeError, ValueError):
                    continue
                if slot_dt.tzinfo is None:
                    continue
                if slot_dt >= bucket_start:
                    today_by_id[did] = today_by_id.get(did, 0.0) + kwh
                else:
                    window_by_id[did] = window_by_id.get(did, 0.0) + kwh
                    # Coverage: which complete day-buckets the recorder actually
                    # covered for this device (it writes rows every slot when healthy,
                    # including 0.0 — so presence means "measured", absence means
                    # "recorder outage", and outage days must not bias the average low).
                    row_bucket = slot_dt.astimezone(tz).date()
                    if slot_dt.astimezone(tz).hour < defer_hours:
                        row_bucket = row_bucket - timedelta(days=1)
                    covered_days_by_id.setdefault(did, set()).add(row_bucket)
        finally:
            if store is not None:
                with contextlib.suppress(Exception):
                    await store.close()

        # The bucket the today-numbers belong to: the planner must NOT subtract them
        # from a NEWER bucket if the solve crosses the 10:00 boundary mid-flight.
        bucket_date_iso = bucket_start.astimezone(tz).date().isoformat()

        for wh in water_heaters:
            hid = str(wh.get("id", ""))
            if not hid:
                continue
            covered = covered_days_by_id.get(hid, set())
            # Average over days the recorder COVERED, not the fixed window length:
            # an outage day is missing data, while a covered day with only 0.0 rows
            # is a genuine "thermostat was satisfied" zero and still counts.
            avg = window_by_id.get(hid, 0.0) / len(covered) if covered else None
            result[hid] = {
                "absorbed_today_kwh": max(0.0, today_by_id.get(hid, 0.0)),
                "absorbed_daily_avg_kwh": avg,
                "absorbed_bucket_date": bucket_date_iso,
            }
        return result
    except Exception as exc:
        logger.warning("water absorption stats failed; planner runs uncapped: %s", exc)
        return {}


async def _attach_bathing_inputs(
    config: dict[str, Any],
    heaters_cfg: list[Any],
    water_heater_states: list[dict[str, Any]],
) -> None:
    """Fill ``water_heater_states[id]["bathing_inputs"]`` for bathing-enabled tanks.

    ``{"windows": [[iso, iso], ...] | None, "temp_c": float | None,
    "ambient_c": float | None, "read_at": aware iso}``. Windows come from the same
    calendar reader as the room heaters (7-day lookahead, 6 h last-good), with no
    preheat: the planner applies ``ready_margin_minutes`` itself.
    """
    from backend.core.spa_bathing_config import heater_bathing_config

    for wh_any in heaters_cfg:
        if not isinstance(wh_any, dict):
            continue
        wh_d = cast("dict[str, Any]", wh_any)
        hid = str(wh_d.get("id", ""))
        if not hid or not wh_d.get("enabled", True):
            continue
        try:
            bcfg = heater_bathing_config(wh_d)
        except Exception as exc:  # parse never raises, but never let it cost the state
            logger.warning("spa bathing %s: config parse failed (%s)", hid, exc)
            continue
        if bcfg is None or not bcfg.enabled:
            continue
        try:
            tz_b = pytz.timezone(config.get("timezone", "Europe/Stockholm"))
        except Exception as exc:
            logger.warning("spa bathing %s: bad timezone (%s), using Europe/Stockholm", hid, exc)
            tz_b = pytz.timezone("Europe/Stockholm")
        now_b = datetime.now(tz_b)
        windows_iso: list[list[str]] | None = None
        try:
            found_b = await plan_windows_for_load(
                {
                    "id": hid,
                    "window_entities": list(bcfg.window_entities),
                    "window_event_match": bcfg.window_event_match,
                    "preheat_minutes": 0,
                },
                now_b,
                tz_b,
                get_state=get_ha_entity_state,
            )
            windows_iso = None if found_b is None else windows_to_iso(found_b)
        except Exception as exc:
            logger.warning("spa bathing %s: window read failed (%s)", hid, exc)
            windows_iso = None
        temp_c: float | None = None
        if bcfg.temp_sensor:
            try:
                temp_c = await get_ha_sensor_float(bcfg.temp_sensor)
            except Exception as exc:
                logger.warning("spa bathing %s: temperature read failed (%s)", hid, exc)
                temp_c = None
        ambient_c: float | None = None
        if bcfg.ambient_sensor:
            try:
                ambient_c = await get_ha_sensor_float(bcfg.ambient_sensor)
            except Exception as exc:
                logger.warning("spa bathing %s: ambient read failed (%s)", hid, exc)
                ambient_c = None
        inputs: dict[str, Any] = {
            "windows": windows_iso,
            "temp_c": temp_c,
            "ambient_c": ambient_c,
            "read_at": now_b.isoformat(),
        }
        for st_e in water_heater_states:
            if st_e.get("id") == hid:
                st_e["bathing_inputs"] = inputs
                break
        else:
            water_heater_states.append(
                {"id": hid, "heated_today_kwh": 0.0, "bathing_inputs": inputs}
            )


async def get_initial_state(
    config_path: str = "config.yaml",
    ev_plugged_in_override: bool | None = None,
    ev_plug_override_charger_id: str | None = None,
) -> dict[str, Any]:
    """
    Get the initial battery state (Asynchronous).

    Args:
        config_path: Path to config.yaml
        ev_plugged_in_override: If provided, use this value for the specific charger
            identified by ev_plug_override_charger_id (or all chargers if None).
        ev_plug_override_charger_id: Charger ID to apply the plug state override to.
            If None and ev_plugged_in_override is set, applies to the first enabled charger
            (legacy behaviour). With per-device replans, this should always be set.
    """
    with Path(config_path).open() as f:
        config = yaml.safe_load(f)

    # Use system.battery if available, otherwise fall back to battery
    battery_config = config.get("system", {}).get("battery", config.get("battery", {}))
    capacity_kwh = battery_config.get("capacity_kwh", 10.0)
    battery_soc_percent = 50.0
    battery_cost_sek_per_kwh = config.get("battery_economics", {}).get(
        "battery_cycle_cost_kwh", 0.20
    )

    # HA Config
    ha_config = secrets.load_home_assistant_config()
    input_sensors = config.get("input_sensors", {})
    soc_entity_id = input_sensors.get("battery_soc", ha_config.get("soc_entity_id"))

    soc_timestamp: datetime | None = None

    if soc_entity_id:
        soc_state = await get_ha_entity_state(soc_entity_id)
        ha_soc = _state_float(soc_state)
        if ha_soc is not None:
            battery_soc_percent = ha_soc
            # Age of the reading for planner/preflight.py::check_soc_staleness.
            # Uses last_reported (advances on every poll, even when the value is
            # unchanged) so a steady-but-alive Modbus SoC is not flagged stale;
            # falls back to last_updated/last_changed on HA < 2024.3.
            # The REST copy of last_reported is frozen while the value is unchanged, so
            # an old-looking one is checked against HA's live value first.
            soc_state = await with_live_report(
                soc_state, lambda: get_ha_last_reported(soc_entity_id)
            )
            soc_timestamp = reading_timestamp(soc_state)
        else:
            # Critical safety check: Do not default to 50% if we expected a live reading.
            # This causes "phantom charging" when HA is down.
            # Typed + transient (upstream 5acfad38): an HA outage backs off and
            # retries instead of surfacing as an UNKNOWN planner failure.
            from planner.errors import PlannerError, PlannerErrorCode

            raise PlannerError(
                PlannerErrorCode.HA_UNAVAILABLE,
                details={"entity_id": soc_entity_id},
            )

    battery_soc_percent = max(0.0, min(100.0, battery_soc_percent))
    battery_kwh = capacity_kwh * battery_soc_percent / 100.0

    system_config = config.get("system", {})
    # Per-tank MEASURED heated-today (kepler credits this against min_kwh_per_day so
    # it stops re-inserting the full daily floor every replan — the "walking block"
    # root cause). Cold-shower-safe: clamped per tank and 0.0 on any uncertainty.
    water_heater_states: list[dict[str, Any]] = []
    water_heated_today_kwh = 0.0
    try:
        heated_by_id = await get_water_heated_today_by_tank(config)
        # Absorption-cap stats (2026-08-10): unclamped today + trailing 7d average.
        # {} on any failure => the adapter applies no cap (fail-open).
        absorption_stats = await get_water_absorption_stats(config)
        for hid, kwh in heated_by_id.items():
            entry: dict[str, Any] = {"id": hid, "heated_today_kwh": kwh}
            stats = absorption_stats.get(hid)
            if stats:
                entry["absorbed_today_kwh"] = stats.get("absorbed_today_kwh", 0.0)
                entry["absorbed_daily_avg_kwh"] = stats.get("absorbed_daily_avg_kwh")
                entry["absorbed_bucket_date"] = stats.get("absorbed_bucket_date")
            water_heater_states.append(entry)
        water_heated_today_kwh = sum(heated_by_id.values())
    except Exception as exc:
        logger.warning("heated_today: initial-state crediting failed, using 0.0: %s", exc)
        water_heater_states = []
        water_heated_today_kwh = 0.0

    # CONTROL PAUSE, surfaced to the PLANNER. The executor has always honoured these
    # helpers by skipping actuation, but the planner never saw them — so a paused tank
    # was still scheduled, and planned water heat goes straight into kepler's node
    # balance (kepler.py ~576). A device that cannot draw was therefore reserving PV or
    # grid import in the plan's arithmetic: on a sunny day the solver could decline to
    # charge the battery because it expected the tank to soak the surplus, and export it
    # instead. 2026-09-09: the villavagn tank sat paused for three days, cold, with its
    # 3 kWh reliability floor booked every replan and never once actuated.
    #
    # FAIL-SAFE DIRECTION IS THE SAME AS THE EXECUTOR'S and must stay that way: an
    # unreadable helper reads as NOT paused. Inverting it here would let one HA hiccup
    # silently drop a tank out of the plan, which is worse than the phantom load.
    _wh_cfg_list = cast("list[Any]", config.get("water_heaters", []) or [])
    for wh_any in _wh_cfg_list:
        if not isinstance(wh_any, dict):
            continue
        wh_d = cast("dict[str, Any]", wh_any)
        hid = str(wh_d.get("id", ""))
        if not hid:
            continue
        paused_via: str | None = None
        for ent_any in cast("list[Any]", wh_d.get("control_pause_entities", []) or []):
            ent = str(ent_any or "")
            if not ent:
                continue
            try:
                raw_p = await get_ha_entity_state(ent)
            except Exception as exc:
                logger.warning(
                    "control_pause read failed for %s (%s) - treating as NOT paused", ent, exc
                )
                continue
            if raw_p and str(raw_p.get("state", "")).strip().lower() == "on":
                paused_via = ent
                break
        if paused_via is None:
            continue
        for st_e in water_heater_states:
            if st_e.get("id") == hid:
                st_e["control_paused"] = True
                st_e["control_paused_via"] = paused_via
                break
        else:
            # No heated-today entry for this tank (it has not run) — it still needs to
            # reach the adapter, or the filter cannot see that it is paused.
            water_heater_states.append(
                {
                    "id": hid,
                    "heated_today_kwh": 0.0,
                    "control_paused": True,
                    "control_paused_via": paused_via,
                }
            )

    # SPA BATHING TIMES: windows, measured water temperature and ambient for every
    # tank with ``bathing.enabled``. Every read fails to None ("unknown"); the planner
    # then falls back to the legacy daily-kWh plan. A window is never invented.
    await _attach_bathing_inputs(config, _wh_cfg_list, water_heater_states)

    # Cyclic loads: when did each last run? The pre-scheduler's max-gap rule is
    # anchored here, so a filter that last ran at 16:11 is not left idle until
    # tomorrow's cheap hours just because the first planned hour lies beyond the
    # gap. Read from the switch: ON = running now; OFF = its last_changed.
    cyclic_load_states: list[dict[str, Any]] = []
    for cyclic in cast(
        "list[dict[str, Any] | list[Any] | str | float | None]",
        config.get("cyclic_loads", []) or [],
    ):
        if not isinstance(cyclic, dict) or not cyclic.get("enabled", True):
            continue
        cid = str(cyclic.get("id", ""))
        sw = cyclic.get("switch_entity")
        if not cid or not sw:
            continue
        entry_c: dict[str, Any] = {"id": cid, "heated_today_kwh": 0.0, "last_run_end": None}
        for st in water_heater_states:
            if st.get("id") == cid:
                entry_c["heated_today_kwh"] = float(st.get("heated_today_kwh", 0.0) or 0.0)
        # Control pause reaches the planner for cyclic loads too (it used to be read
        # for the tanks only, so a paused pump or heater was still booked as fixed
        # load). Same fail-safe direction: only a definite "on" pauses.
        paused_via_c = await _control_paused_via(cyclic.get("control_pause_entities"))
        if paused_via_c is not None:
            entry_c["control_paused"] = True
            entry_c["control_paused_via"] = paused_via_c
            cyclic_load_states.append(entry_c)
            continue
        if load_mode(cyclic) == MODE_WINDOW:
            # A room heater: ON while a window (calendar event) is active. No gap
            # anchor to read — hand the planner the windows of its horizon instead.
            # None = unknown, and the planner then books nothing for it.
            try:
                tz_w = pytz.timezone(config.get("timezone", "Europe/Stockholm"))
                found_w = await plan_windows_for_load(
                    cyclic, datetime.now(tz_w), tz_w, get_state=get_ha_entity_state
                )
            except Exception as exc:
                logger.warning("window load %s: window read failed (%s)", cid, exc)
                found_w = None
            entry_c["windows"] = None if found_w is None else windows_to_iso(found_w)
            # Price rules (cheap early start, peak off): where the executor's latch
            # and peak-off clocks stand now, from its status sensor, so the
            # planner's forward simulation starts from the plug's real state.
            from executor.window_load import status_entity_id
            from executor.window_price import PriceRules

            if PriceRules.from_mapping(cyclic).enabled:
                try:
                    status = await get_ha_entity_state(status_entity_id(cid))
                except Exception:
                    status = None
                entry_c["price_rule_state"] = (status or {}).get("attributes") or None
            cyclic_load_states.append(entry_c)
            continue
        try:
            raw = await get_ha_entity_state(str(sw))
            if raw:
                if str(raw.get("state", "")).lower() == "on":
                    entry_c["last_run_end"] = datetime.now(UTC).isoformat()
                elif raw.get("last_changed"):
                    entry_c["last_run_end"] = str(raw["last_changed"])
        except Exception as exc:
            logger.debug("cyclic %s: switch read failed (%s); no gap anchor", cid, exc)
        cyclic_load_states.append(entry_c)

    # Per-device EV state fetching
    has_ev_charger = system_config.get("has_ev_charger", False)
    ev_chargers_cfg: list[dict[str, Any]] = config.get("ev_chargers") or []
    enabled_ev_chargers = [ev for ev in ev_chargers_cfg if ev.get("enabled", True)]

    # Build per-device EV state list
    ev_charger_states: list[dict[str, Any]] = []
    kepler_cfg = cast("dict[str, Any]", config.get("kepler") or {})
    ev_start_penalty_on = float(kepler_cfg.get("ev_start_penalty_sek", 0.0) or 0.0) > 0.0

    if has_ev_charger and enabled_ev_chargers:
        # Build batch reads for all enabled chargers
        per_device_reads: list[tuple[str, Any]] = []
        for ev in enabled_ev_chargers:
            charger_id = ev.get("id", "")
            soc_sensor = ev.get("soc_sensor", "")
            plug_sensor = ev.get("plug_sensor", "")

            if soc_sensor:
                key = f"ev_soc_{charger_id}"
                per_device_reads.append((key, lambda e=soc_sensor: get_ha_sensor_float(e)))

            # Only fetch plug from HA if no override applies to this charger
            is_override_charger = ev_plug_override_charger_id == charger_id or (
                ev_plug_override_charger_id is None and ev is enabled_ev_chargers[0]
            )
            if plug_sensor and not (ev_plugged_in_override is not None and is_override_charger):
                key = f"ev_plug_{charger_id}"
                # Tri-state on purpose: the hold below must see "could not read".
                per_device_reads.append((key, lambda e=plug_sensor: get_ha_bool_or_none(e)))

            # Home-zone presence (e.g. device_tracker for the car). When configured we
            # read its state so the EV can be excluded from the plan while away — the
            # car's API reports plug/charging regardless of location, which would
            # otherwise become a phantom load.
            home_entity = ev.get("home_entity", "")
            if home_entity:
                key = f"ev_home_{charger_id}"
                per_device_reads.append((key, lambda e=home_entity: get_ha_entity_state(e)))

            # Manual override helper (input_select: auto / force_reserve / force_off) for
            # the come-home prediction + gate, so it can be driven from the dashboard.
            ch_cfg: dict[str, Any] = ev.get("come_home", {}) or {}
            override_entity = ch_cfg.get("override_entity", "")
            if override_entity:
                key = f"ev_override_{charger_id}"
                per_device_reads.append((key, lambda e=override_entity: get_ha_entity_state(e)))

            # Is the car drawing power right now? Only read when the start penalty is
            # on: a replan mid-session must not price "keep charging" as a new start.
            # The power sensor is used (not a switch) because the servo, not the
            # planner, owns the charger switch on this kind of setup.
            power_sensor = ev.get("sensor", "")
            if ev_start_penalty_on and power_sensor:
                key = f"ev_power_{charger_id}"
                per_device_reads.append(
                    (key, lambda e=power_sensor: get_ha_sensor_kw_normalized(e))
                )

        per_device_results: dict[str, Any] = {}
        if per_device_reads:
            per_device_results = await gather_sensor_reads(
                per_device_reads, context="ev_initial_state"
            )

        for ev in enabled_ev_chargers:
            charger_id = ev.get("id", "")
            soc_sensor = ev.get("soc_sensor", "")
            plug_sensor = ev.get("plug_sensor", "")

            # SoC. An unreadable sensor used to default to 0%, and 0% is not a neutral
            # number here: the penalty ladder reads it as "empty", which is precisely the
            # state that is meant to outbid price. 2026-09-06 21:00 the Tesla integration
            # dropped every my_tesla_* entity to unknown while the spot price stood at
            # 1.27 SEK/kWh; nothing was force-charged only because the controller happened
            # to fall out of the surplus list first. That is luck of ordering, not a guard.
            #
            # 100% would be no better, only wrong in the other direction — it would sleep
            # through the night a genuinely empty car needed. So this invents neither:
            # hold the last good reading while it is still plausible, and otherwise say
            # "unknown" out loud and let the car sit this cycle out.
            soc_percent = 0.0
            soc_known = True
            if soc_sensor:
                ha_soc_val = per_device_results.get(f"ev_soc_{charger_id}")
                if ha_soc_val is not None:
                    soc_percent = float(ha_soc_val)
                    _LAST_GOOD_EV_SOC[charger_id] = (soc_percent, _time.time())
                    _persist_ev_holds()
                else:
                    held = _LAST_GOOD_EV_SOC.get(charger_id)
                    age = _time.time() - held[1] if held else None
                    if held is not None and age is not None and age <= _EV_SOC_HOLD_S:
                        soc_percent = held[0]
                        logger.warning(
                            "EV %s SoC sensor %s returned no data — holding last good "
                            "%.0f%% (%.0f min old, hold expires at %.0f min)",
                            charger_id, soc_sensor, soc_percent, age / 60.0,
                            _EV_SOC_HOLD_S / 60.0,
                        )
                    else:
                        soc_known = False
                        why = "never read" if age is None else f"{age / 60.0:.0f} min old"
                        logger.warning(
                            "EV %s SoC sensor %s returned no data and no recent reading "
                            "to hold (%s) — SoC UNKNOWN, sitting this cycle out rather "
                            "than assuming a number",
                            charger_id, soc_sensor, why,
                        )

            # Plug state
            is_override_charger = ev_plug_override_charger_id == charger_id or (
                ev_plug_override_charger_id is None and ev is enabled_ev_chargers[0]
            )
            if ev_plugged_in_override is not None and is_override_charger:
                plugged_in = ev_plugged_in_override
                logger.debug(
                    "EV %s: using plug state override=%s", charger_id, ev_plugged_in_override
                )
            elif plug_sensor:
                raw_plug = per_device_results.get(f"ev_plug_{charger_id}")
                if isinstance(raw_plug, bool):
                    plugged_in = raw_plug
                    _LAST_GOOD_EV_PLUG[charger_id] = (plugged_in, _time.time())
                    _persist_ev_holds()
                else:
                    # Unreadable. Hold the last readable answer, whichever it was —
                    # a car last seen UNPLUGGED is not dragged into the plan either.
                    held_plug = _LAST_GOOD_EV_PLUG.get(charger_id)
                    plug_age = _time.time() - held_plug[1] if held_plug else None
                    if (
                        held_plug is not None
                        and plug_age is not None
                        and plug_age <= _EV_PLUG_HOLD_S
                    ):
                        plugged_in = held_plug[0]
                        logger.warning(
                            "EV %s plug sensor %s unreadable — holding last good "
                            "%s (%.0f min old, hold expires at %.0f min)",
                            charger_id, plug_sensor,
                            "plugged" if plugged_in else "unplugged",
                            plug_age / 60.0, _EV_PLUG_HOLD_S / 60.0,
                        )
                    else:
                        plugged_in = False
                        logger.warning(
                            "EV %s plug sensor %s unreadable and nothing recent to "
                            "hold (%s) — treating as unplugged",
                            charger_id, plug_sensor,
                            "never read" if plug_age is None else f"{plug_age / 60.0:.0f} min old",
                        )
            else:
                # No plug sensor → assume plugged in (let enabled flag be the control)
                plugged_in = True

            # Home-zone gate (robust both ways): zone OR distance-within-radius OR a
            # grace window after the tracker flips away. See backend/core/ev_presence.py.
            at_home = True
            ev_reserve = 0.0
            come_home_zone = "home"
            home_entity = ev.get("home_entity", "")
            if home_entity:
                home_obj = per_device_results.get(f"ev_home_{charger_id}")
                zone_state = ""
                car_lat: float | None = None
                car_lon: float | None = None
                last_changed: datetime | None = None
                if isinstance(home_obj, dict):
                    ho = cast("dict[str, Any]", home_obj)
                    zone_state = str(ho.get("state", ""))
                    attrs = ho.get("attributes")
                    if isinstance(attrs, dict):
                        a = cast("dict[str, Any]", attrs)
                        car_lat = _as_float(a.get("latitude"))
                        car_lon = _as_float(a.get("longitude"))
                    lc = ho.get("last_changed")
                    if isinstance(lc, str):
                        last_changed = datetime.fromisoformat(lc.replace("Z", "+00:00"))
                loc = config.get("system", {}).get("location", {})
                home_lat = _as_float(loc.get("latitude"))
                home_lon = _as_float(loc.get("longitude"))
                at_home, reason = ev_is_home(
                    zone_state,
                    home_states=ev.get("home_states") or ["home"],
                    home_lat=home_lat,
                    home_lon=home_lon,
                    car_lat=car_lat,
                    car_lon=car_lon,
                    radius_km=float(ev.get("home_radius_km", 0.0) or 0.0),
                    last_changed=last_changed,
                    grace_minutes=float(ev.get("home_grace_minutes", 0.0) or 0.0),
                    now=datetime.now(UTC),
                )

                # Manual override helper (auto / force_reserve / force_off).
                override = OVERRIDE_AUTO
                ov_obj = per_device_results.get(f"ev_override_{charger_id}")
                if isinstance(ov_obj, dict):
                    override = str(cast("dict[str, Any]", ov_obj).get("state", "")) or OVERRIDE_AUTO
                # An unreadable tracker is not a car that drove away. 2026-09-06 20:49
                # the Tesla integration dropped every my_tesla_* entity to unknown; the
                # zone check read "" and returned away, and the car — parked, plugged in,
                # 11% SoC, departure 07:30 — was silently excluded from the plan. The
                # grace window did not help: it is measured from last_changed, which the
                # flip to unknown had just reset.
                #
                # So presence is held exactly like the SoC above: a readable state is
                # remembered, an unreadable one keeps the last one. Only a tracker that
                # positively says the car is elsewhere may exclude it.
                if str(zone_state or "").strip().lower() not in _UNREADABLE_STATES:
                    _LAST_GOOD_EV_HOME[charger_id] = (at_home, _time.time())
                    _persist_ev_holds()
                elif not at_home:
                    held_home = _LAST_GOOD_EV_HOME.get(charger_id)
                    if held_home is not None:
                        age = _time.time() - held_home[1]
                        if age <= _EV_HOME_HOLD_S and held_home[0]:
                            at_home = True
                            reason = f"tracker unreadable, holding home ({age / 60.0:.0f} min)"
                            logger.warning(
                                "EV %s: presence tracker unreadable — holding last known "
                                "HOME (%.0f min old) rather than treating silence as away",
                                charger_id, age / 60.0,
                            )

                if override == OVERRIDE_FORCE_OFF:
                    at_home = False  # force off also blocks charging now
                    reason = "override:force_off"
                if not at_home:
                    logger.info("EV %s not home (%s); excluding from plan", charger_id, reason)

                # Come-home prediction (Step 1): soft, capped, low-weight battery buffer
                # to pre-position for a likely arrival. Only when away (home -> charge now).
                ch_cfg2: dict[str, Any] = ev.get("come_home", {}) or {}
                if ch_cfg2.get("enabled", False) and not at_home:
                    dist: float | None = None
                    if (
                        car_lat is not None
                        and car_lon is not None
                        and home_lat is not None
                        and home_lon is not None
                    ):
                        dist = haversine_km(car_lat, car_lon, home_lat, home_lon)
                    p, come_home_zone, ch_reason = come_home_probability(
                        datetime.now(UTC),
                        dist,
                        load_arrival_profile(config, charger_id),
                        override=override,
                        near_radius_km=float(ch_cfg2.get("near_radius_km", 0.0) or 0.0),
                        extended_radius_km=float(ch_cfg2.get("extended_radius_km", 0.0) or 0.0),
                    )
                    ev_reserve = reserve_kwh(
                        p,
                        float(ch_cfg2.get("buffer_kwh", 0.0) or 0.0),
                        float(ch_cfg2.get("max_reserve_kwh", 0.0) or 0.0),
                    )
                    if ev_reserve > 0:
                        logger.info(
                            "EV %s come-home: zone=%s p=%.2f reserve=%.2f kWh (%s)",
                            charger_id,
                            come_home_zone,
                            p,
                            ev_reserve,
                            ch_reason,
                        )

            # An unknown SoC must not read as a plugged-in car with an empty battery.
            # plugged_in is the one lever every consumer already honours, so the car is
            # withheld from planning and actuation for exactly as long as the reading is
            # missing — and returns by itself the moment the sensor answers again.
            if not soc_known and plugged_in:
                logger.warning(
                    "EV %s: withholding from the plan this cycle — SoC unknown", charger_id
                )
                plugged_in = False

            ev_charger_states.append(
                {
                    "id": charger_id,
                    "soc_percent": soc_percent,
                    "soc_known": soc_known,
                    "plugged_in": plugged_in,
                    "at_home": at_home,
                    "charging_now": float(per_device_results.get(f"ev_power_{charger_id}") or 0.0)
                    >= EV_CHARGING_NOW_MIN_KW,
                    "reserve_kwh": ev_reserve,
                    "come_home_zone": come_home_zone,
                }
            )

    # Build aggregate values for backward compatibility
    ev_soc_percent = ev_charger_states[0]["soc_percent"] if ev_charger_states else 0.0
    ev_plugged_in = ev_charger_states[0]["plugged_in"] if ev_charger_states else False

    # Effekttariff inputs (only fetched when the feature is on: cost > 0).
    grid_cfg = cast("dict[str, Any]", config.get("grid", {}) or {})
    peak_power_baseline_kw = float(grid_cfg.get("peak_power_baseline_kw", 0.0) or 0.0)
    peak_hour_elapsed_import_kwh = 0.0
    if float(grid_cfg.get("peak_power_cost_sek_per_kw", 0.0) or 0.0) > 0.0:
        # Baseline: month-to-date peak import (kW) so the planner only pays for RAISING
        # the monthly peak. Unit-aware (W/kW via unit_of_measurement); a unitless value
        # falls back to a magnitude heuristic; an unreadable entity keeps the literal.
        peak_entity = str(grid_cfg.get("peak_power_baseline_entity", "") or "").strip()
        if peak_entity:
            peak_state = await get_ha_entity_state(peak_entity)
            live_peak: float | None = None
            peak_unit = ""
            if peak_state:
                raw_peak = peak_state.get("state")
                if raw_peak not in (None, "unknown", "unavailable"):
                    try:
                        live_peak = float(raw_peak)
                    except (TypeError, ValueError):
                        live_peak = None
                peak_unit = str(
                    cast("dict[str, Any]", peak_state.get("attributes", {}) or {}).get(
                        "unit_of_measurement", ""
                    )
                ).strip()
            if live_peak is None:
                logger.warning(
                    "peak_power_baseline_entity %s unreadable; using literal %.2f kW",
                    peak_entity,
                    peak_power_baseline_kw,
                )
            else:
                if peak_unit.upper() == "W":
                    live_peak = live_peak / 1000.0
                elif not peak_unit and abs(live_peak) > 1000.0:
                    # No unit set: a household month-peak above 1000 is almost surely W.
                    logger.warning(
                        "peak_power_baseline_entity %s = %.0f has no unit; assuming W "
                        "(set the sensor's unit_of_measurement to kW or W to silence this)",
                        peak_entity,
                        live_peak,
                    )
                    live_peak = live_peak / 1000.0
                peak_power_baseline_kw = float(live_peak)

        # Elapsed import of the in-progress clock hour up to the horizon start (the
        # planner floors "now" to the plan resolution), so a mid-hour replan prices the
        # billed FULL-hour mean instead of just the remaining fraction. Best-effort:
        # unavailable history => 0.0 (the pre-fix behaviour for this hour only).
        import_entity = str(
            input_sensors.get("grid_import_power") or input_sensors.get("grid_power") or ""
        ).strip()
        if import_entity:
            res_min = int(config.get("nordpool", {}).get("resolution_minutes", 15) or 15)
            now_local = datetime.now().astimezone()
            hour_start = now_local.replace(minute=0, second=0, microsecond=0)
            horizon_start = now_local.replace(
                minute=(now_local.minute // res_min) * res_min, second=0, microsecond=0
            )
            if horizon_start > hour_start:
                elapsed = await get_energy_from_power_history(
                    import_entity, hour_start, horizon_start
                )
                if elapsed is None:
                    logger.warning(
                        "effekttariff: no import history for %s in the current hour; "
                        "assuming 0 kWh elapsed",
                        import_entity,
                    )
                else:
                    # net meter can go negative (export); billed import can't
                    peak_hour_elapsed_import_kwh = max(0.0, float(elapsed))

    initial_state: dict[str, Any] = {
        "battery_soc_percent": battery_soc_percent,
        "battery_kwh": battery_kwh,
        "battery_cost_sek_per_kwh": battery_cost_sek_per_kwh,
        "water_heated_today_kwh": water_heated_today_kwh,
        # Per-tank measured heated-today (pipeline consumes this into
        # water_heated_today_by_id; kepler subtracts it from min_kwh_per_day).
        "water_heater_states": water_heater_states,
        "cyclic_load_states": cyclic_load_states,
        # Legacy scalar fields (backward compat)
        "ev_soc_percent": ev_soc_percent,
        "ev_plugged_in": ev_plugged_in,
        # Per-device EV state list
        "ev_charger_states": ev_charger_states,
        # Effekttariff: month-to-date peak import (kW) + elapsed import of the
        # in-progress clock hour before the horizon start (kWh)
        "peak_power_baseline_kw": peak_power_baseline_kw,
        "peak_hour_elapsed_import_kwh": peak_hour_elapsed_import_kwh,
    }
    if soc_timestamp is not None:
        initial_state["soc_timestamp"] = soc_timestamp.isoformat()
    return initial_state


_SLOT_SECONDS = 15 * 60


def _distribute_interval_energy(
    slot_sums: list[float],
    interval_start: datetime,
    interval_end: datetime,
    energy_kwh: float,
    local_tz: Any,
    window_start: datetime,
    window_end: datetime,
) -> None:
    """Spread ``energy_kwh`` consumed over [interval_start, interval_end)
    uniformly in time across 96 local time-of-day slots, adding into ``slot_sums``.

    The interval is walked in absolute (UTC) time in 15-minute steps, so it may
    cross local midnight (wrapping from slot 95 to slot 0), span several days,
    or cross a DST transition. Each piece is mapped to the local wall-clock slot
    it falls in: on a 25 h day the repeated hour lands in its wall-clock slots
    twice, on a 23 h day the skipped hour's slots receive nothing. All real UTC
    offsets are multiples of 15 minutes, so UTC and local slot boundaries align.

    Energy is apportioned over the full interval duration; only the part that
    overlaps [window_start, window_end) is recorded, keeping the caller's
    fixed 7-day averaging denominator honest.
    """
    total_seconds = (interval_end - interval_start).total_seconds()
    if total_seconds <= 0 or energy_kwh <= 0:
        return

    start_utc = max(interval_start, window_start).astimezone(pytz.UTC)
    end_utc = min(interval_end, window_end).astimezone(pytz.UTC)
    if end_utc <= start_utc:
        return

    epoch_seconds = start_utc.timestamp()
    cursor = start_utc
    # First boundary strictly after cursor on the 15-minute UTC grid.
    next_boundary = datetime.fromtimestamp(
        (epoch_seconds // _SLOT_SECONDS + 1) * _SLOT_SECONDS, tz=pytz.UTC
    )
    while cursor < end_utc:
        piece_end = min(next_boundary, end_utc)
        local_cursor = cursor.astimezone(local_tz)
        slot_idx = (local_cursor.hour * 60 + local_cursor.minute) // 15
        slot_sums[slot_idx] += energy_kwh * (piece_end - cursor).total_seconds() / total_seconds
        cursor = piece_end
        next_boundary = next_boundary + timedelta(seconds=_SLOT_SECONDS)


async def get_load_profile_from_ha(config: dict[str, Any]) -> list[float]:
    """Fetch actual load profile from Home Assistant historical data (Async)."""
    ha_config = secrets.load_home_assistant_config()
    url: str | None = cast("str | None", ha_config.get("url"))
    token = cast("str", ha_config.get("token", ""))

    _sensors_cfg: Any = config.get("input_sensors", {})
    if isinstance(_sensors_cfg, dict):
        input_sensors: dict[str, Any] = cast("dict[str, Any]", _sensors_cfg)
    else:
        input_sensors = {}

    entity_id: str | None = input_sensors.get(
        "total_load_consumption", ha_config.get("consumption_entity_id")
    )

    if not all([url, token, entity_id]):
        print("Warning: Missing Home Assistant configuration for load profile")
        return get_dummy_load_profile(config)

    headers = make_ha_headers(token)
    end_time = datetime.now(pytz.UTC)
    start_time = end_time - timedelta(days=7)

    url_str: str = cast("str", url)
    api_url = f"{url_str.rstrip('/')}/api/history/period/{start_time.isoformat()}"
    params = {
        "filter_entity_id": entity_id,
        "end_time": end_time.isoformat(),
        "significant_changes_only": False,
        "minimal_response": False,
    }

    try:
        print(f"Fetching {entity_id} data from Home Assistant...")
        async with ha_http_client() as client:
            response = await client.get(api_url, headers=headers, params=params, timeout=30.0)
            response.raise_for_status()

            data = response.json()
        if not data or not data[0]:
            print(f"Warning: No data received from Home Assistant for {entity_id}")
            return get_dummy_load_profile(config)

        states = data[0]
        if len(states) < 2:
            print(f"Warning: Insufficient data points from Home Assistant for {entity_id}")
            return get_dummy_load_profile(config)

        # Convert to local timezone for processing
        local_tz = pytz.timezone("Europe/Stockholm")

        # Energy per local time-of-day slot, summed over the 7-day window
        slot_sums = [0.0] * 96
        # Seconds of history behind each slot's sum (same spreading as the energy).
        slot_seconds = [0.0] * 96
        prev_state = None
        prev_time = None
        # Seeded from the entity's current state when the history carries no unit at all.
        cached_unit: str | None = await _current_unit_if_series_has_none(
            str(entity_id), states
        )

        # A cumulative meter cannot plausibly advance this much between two state
        # changes; a bigger jump is a counter artefact (e.g. a Fronius lifetime
        # sensor resetting to 0 overnight and coming back), not consumption.
        _recorder_cfg: Any = config.get("recorder", {})
        max_meter_delta_kwh = float(
            cast("dict[str, Any]", _recorder_cfg if isinstance(_recorder_cfg, dict) else {}).get(
                "max_meter_delta_kwh", 50.0
            )
        )
        skipped_delta_count = 0
        largest_skipped_delta = 0.0

        for state in states:
            try:
                # Learn the unit BEFORE skipping: with HA's minimal history response only
                # the first state carries attributes, and it may be an unavailable one.
                cached_unit = _state_unit(state) or cached_unit

                # Skip unavailable/unknown/null states silently
                state_val = state.get("state", "")
                if state_val in ("unavailable", "unknown", "null", "", None):
                    continue

                current_time = datetime.fromisoformat(state["last_changed"])
                if current_time.tzinfo is None:
                    current_time = current_time.replace(tzinfo=pytz.UTC)
                current_time = current_time.astimezone(local_tz)
                current_value = float(state_val)

                # Normalize energy unit to kWh (handles Wh, kWh, MWh)
                attributes = state.get("attributes", {})
                unit = attributes.get("unit_of_measurement")
                if unit is not None and unit != "":
                    cached_unit = unit
                if unit is None or unit == "":
                    unit = cached_unit
                current_value = _normalize_energy_to_kwh(current_value, unit)

                if prev_state is not None and prev_time is not None:
                    # Calculate energy delta (ensure positive)
                    raw_delta = current_value - prev_state
                    energy_delta = max(0, raw_delta)

                    if raw_delta < 0 or energy_delta > max_meter_delta_kwh:
                        # A counter that went backwards (the drop of a reset) or jumped
                        # implausibly (the return from it) says nothing about this
                        # interval's consumption. Skip it entirely -- energy AND its
                        # seconds, so the slots it spans average over the remaining
                        # history -- instead of tripping the 500 kWh/day bound and
                        # discarding the whole profile. Advance the baseline so later
                        # deltas stay correct.
                        if energy_delta > max_meter_delta_kwh:
                            skipped_delta_count += 1
                            largest_skipped_delta = max(largest_skipped_delta, energy_delta)
                        prev_state = current_value
                        prev_time = current_time
                        continue

                    # Distribute across time buckets
                    time_diff = current_time - prev_time
                    minutes_diff = time_diff.total_seconds() / 60

                    if minutes_diff > 0:
                        _distribute_interval_energy(
                            slot_seconds,
                            prev_time,
                            current_time,
                            time_diff.total_seconds(),
                            local_tz,
                            window_start=start_time,
                            window_end=end_time,
                        )

                    if minutes_diff > 0 and energy_delta > 0:
                        _distribute_interval_energy(
                            slot_sums,
                            prev_time,
                            current_time,
                            energy_delta,
                            local_tz,
                            window_start=start_time,
                            window_end=end_time,
                        )

                prev_state = current_value
                prev_time = current_time

            except (ValueError, TypeError, KeyError) as e:
                print(f"Warning: Skipping invalid state data for {entity_id}: {e}")
                continue

        if skipped_delta_count:
            print(
                f"Warning: Skipped {skipped_delta_count} implausible cumulative-meter "
                f"delta(s) for {entity_id} (largest {largest_skipped_delta:.1f} kWh, "
                f"max allowed {max_meter_delta_kwh:.1f} kWh)"
            )

        # Average daily profile: each slot is divided by the number of days that
        # actually contributed to it. Dividing by a fixed 7 understated the whole
        # profile whenever Home Assistant held less than a week of history for the
        # counter (new install, renamed entity, recorder purge): three days of data
        # came out at 3/7 of the real consumption. Never by less than one day — a
        # slot seen for a few minutes is not extrapolated up to a full quarter.
        daily_profile = [
            slot_sum / max(1.0, seconds / _SLOT_SECONDS)
            for slot_sum, seconds in zip(slot_sums, slot_seconds, strict=True)
        ]

        # Validate and clean the profile
        total_daily = sum(daily_profile)
        if total_daily > 500:
            print(
                f"Warning: Daily total {total_daily:.1f} kWh/day for {entity_id} exceeds 500 kWh sanity bound, using dummy profile"
            )
            return get_dummy_load_profile(config)
        if total_daily <= 0:
            print(f"Warning: No valid energy consumption data found for {entity_id}")
            return get_dummy_load_profile(config)

        print(f"Successfully loaded HA data: {total_daily:.2f} kWh/day average")

        # Ensure all values are positive and reasonable
        for i in range(96):
            if daily_profile[i] < 0:
                daily_profile[i] = 0
            elif daily_profile[i] > 10:  # Cap at 10kW per 15min
                daily_profile[i] = 10

        return daily_profile

    except (httpx.HTTPStatusError, httpx.RequestError) as e:
        print(f"Warning: Failed to fetch data from Home Assistant for {entity_id}: {e}")
        return get_dummy_load_profile(config)
    except Exception as e:
        print(f"Warning: Error processing Home Assistant data for {entity_id}: {e}")
        return get_dummy_load_profile(config)


def get_dummy_load_profile(config: dict[str, Any]) -> list[float]:
    """Create a dummy load profile or a synthetic scaled profile.

    If config.input_sensors.total_load_consumption is a number (estimated daily kWh),
    we generate a synthetic winter heat-pump curve scaled to that daily total.
    Otherwise, we fall back to a 0.5 kWh flat dummy profile.
    """
    import logging

    logger = logging.getLogger(__name__)

    # Check if the user provided an estimated daily kWh (from Startup Wizard)
    # The wizard stores this as a string, e.g. "20", in the total_load_consumption field
    # if they selected 'synthetic' mode.
    estimated_daily_kwh = None
    sensors = config.get("input_sensors", {})
    raw_val = sensors.get("total_load_consumption")

    if raw_val is not None:
        try:
            val = float(raw_val)
            if val > 0 and not str(raw_val).startswith(("sensor.", "input_")):
                estimated_daily_kwh = val
        except (ValueError, TypeError):
            pass

    if estimated_daily_kwh is not None:
        logger.info(
            f"Generating Synthetic Heat Pump profile scaled to {estimated_daily_kwh} kWh/day."
        )
        set_load_forecast_status("synthetic", "estimated")

        # Base normalized heat pump curve (higher in night/morning, lower in afternoon)
        # 96 slots representing a standard winter day shape. Sums to ~1.0.
        base_curve = [
            1.2,
            1.2,
            1.1,
            1.1,
            1.1,
            1.1,
            1.2,
            1.2,  # 00:00 - 02:00
            1.2,
            1.3,
            1.3,
            1.3,
            1.4,
            1.4,
            1.5,
            1.6,  # 02:00 - 04:00
            1.7,
            1.8,
            1.9,
            1.9,
            2.0,
            2.0,
            1.9,
            1.8,  # 04:00 - 06:00
            1.7,
            1.6,
            1.5,
            1.4,
            1.3,
            1.2,
            1.1,
            1.0,  # 06:00 - 08:00
            0.9,
            0.9,
            0.8,
            0.8,
            0.8,
            0.7,
            0.7,
            0.7,  # 08:00 - 10:00
            0.7,
            0.6,
            0.6,
            0.6,
            0.6,
            0.5,
            0.5,
            0.5,  # 10:00 - 12:00
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.6,  # 12:00 - 14:00
            0.6,
            0.6,
            0.7,
            0.7,
            0.8,
            0.8,
            0.9,
            1.0,  # 14:00 - 16:00
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
            1.7,
            1.7,  # 16:00 - 18:00
            1.6,
            1.5,
            1.4,
            1.3,
            1.2,
            1.1,
            1.0,
            1.0,  # 18:00 - 20:00
            0.9,
            0.9,
            0.9,
            1.0,
            1.0,
            1.0,
            1.1,
            1.1,  # 20:00 - 22:00
            1.1,
            1.1,
            1.1,
            1.2,
            1.2,
            1.2,
            1.2,
            1.2,  # 22:00 - 00:00
        ]

        curve_sum = sum(base_curve)
        # Scale the curve so its integral (sum) equals the estimated daily kWh
        return [(val / curve_sum) * estimated_daily_kwh for val in base_curve]

    logger.warning(
        "⚠️ Using DEMO load profile (0.5 kWh flat) - no historical data available. Configure total_load_consumption sensor for accurate forecasts."
    )

    # REV F65 Phase 5b: Set degraded status when using demo data
    set_load_forecast_status("degraded", "demo")

    return [0.5] * 96
