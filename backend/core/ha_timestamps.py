"""Freshness timestamps for live Home Assistant sensor readings.

HA exposes three timestamps per state:

- ``last_changed``: the value changed
- ``last_updated``: the value or attributes changed
- ``last_reported`` (HA >= 2024.3): any report, even an identical value

The age of a *live* reading must be judged from ``last_reported`` so a healthy
sensor that keeps reporting a steady value is not mistaken for a silent one.
History-series consumers (ML features, history import, energy recorder
scaling) intentionally keep using value-change time and must not use this.

``GET /api/states/<id>`` does NOT deliver a live ``last_reported``: HA caches the
rendered state, so the field stays frozen while the value is unchanged and a healthy
steady sensor looks silent (measured 2027-01-01: battery SoC 63 min "old" over REST,
2 s old in HA). Only a template sees the real one. :func:`with_live_report` patches a
REST state with it.
"""

import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

# A REST timestamp younger than this is fresh enough for every consumer (the strictest,
# the load balancer, calls a reading stale at 30 s), so the extra call is skipped.
REPORT_LOOKUP_MIN_AGE_S = 20.0

_ENTITY_ID = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+")

_FRESHNESS_KEYS = ("last_reported", "last_updated", "last_changed")


def _parse(raw: Any) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def reading_timestamp(state: Mapping[str, Any] | None) -> datetime | None:
    """Return when HA last received a report for this state, tz-aware.

    Tries ``last_reported`` → ``last_updated`` → ``last_changed``, skipping
    missing or unparseable values. Returns ``None`` if none is usable.
    """
    if not state:
        return None
    for key in _FRESHNESS_KEYS:
        parsed = _parse(state.get(key))
        if parsed is not None:
            return parsed
    return None


def last_reported_template(entity_id: str) -> str | None:
    """Template rendering the entity's live ``last_reported``; None for a bad id."""
    if not _ENTITY_ID.fullmatch(entity_id):
        return None
    return f"{{% set s = states['{entity_id}'] %}}{{{{ s.last_reported.isoformat() if s else '' }}}}"


async def with_live_report(
    state: dict[str, Any] | None,
    lookup: Callable[[], Awaitable[str | None]],
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Return ``state`` with its real ``last_reported``, asking HA only when it looks old.

    ``lookup`` fetches the live value. It can only move the timestamp forward; a failed
    or unusable lookup leaves the state as it was, so a reading is never made to look
    fresher than HA says it is. The input is not mutated.
    """
    stamp = reading_timestamp(state)
    if state is None or stamp is None:
        return state
    if ((now or datetime.now(UTC)) - stamp).total_seconds() <= REPORT_LOOKUP_MIN_AGE_S:
        return state
    try:
        raw = await lookup()
    except Exception as exc:
        logger.debug("Live last_reported lookup failed: %s", exc)
        return state
    live = _parse(raw.strip()) if isinstance(raw, str) else None
    if live is None or live <= stamp:
        return state
    return {**state, "last_reported": live.isoformat()}
