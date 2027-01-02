"""Vacation mode: who is on vacation, and what that switches off.

Pure functions, no I/O, shared by the planner and the executor so the two can
never disagree about whether the house is away or which device follows it.

- :func:`resolve_vacation_enabled` — is the house away (config flag vs HA boolean).
- :func:`ha_vacation_from_input` — the HA boolean as the planner's input carries it.
- :func:`partition_vacation_water_heaters` — which tanks follow vacation.
- :func:`anti_legionella_heaters` — which of those still get the weekly hot cycle.
- :func:`room_heaters_off` — whether a room heater (``cyclic_loads`` in
  ``mode: window``) is switched off for the vacation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping


def resolve_vacation_enabled(config_enabled: bool, ha_vacation: bool, entity_wired: bool) -> bool:
    """Decide whether vacation mode is active from its two sources.

    When an HA boolean is WIRED (input_sensors.vacation_mode set), it is authoritative
    in BOTH directions — the person flipping it off in the app must end vacation even
    if ``water_heating.vacation_mode.enabled`` was left true in the config (a stale
    config flag once kept suppressing comfort heating half a day after homecoming,
    with the tank empty). Without a wired entity, the config flag decides.
    """
    if entity_wired:
        return ha_vacation
    return config_enabled or ha_vacation


def ha_vacation_from_input(input_data: Mapping[str, Any] | None) -> bool:
    """The HA vacation boolean as the planner's input carries it.

    backend/core/forecasts.py reads input_sensors.vacation_mode into
    ``input_data["context"]["vacation_mode"]`` — never into ``initial_state``,
    which is where the planner used to look. With the boolean wired (and so
    authoritative) that read was always False: the planner never saw a vacation
    switched on in HA, only the UI's config flag, and only on sites without the
    boolean. ``initial_state`` stays as a fallback for replays and callers that
    put it there.
    """
    data = input_data or {}
    for key in ("context", "initial_state"):
        section = data.get(key)
        if isinstance(section, dict) and cast("dict[str, Any]", section).get("vacation_mode"):
            return True
    return False


def excluded_from_vacation(entry: Mapping[str, Any] | None) -> bool:
    """``exclude_from_vacation: true`` — this device keeps its normal behaviour while
    the house is away (e.g. a Villavagn rented out, or a room a guest sleeps in)."""
    return bool((entry or {}).get("exclude_from_vacation", False))


def partition_vacation_water_heaters(
    water_heaters_cfg: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split enabled water heaters into ``(excluded, included)`` for vacation mode.

    Excluded tanks (``exclude_from_vacation: true`` — e.g. a Villavagn rented out while the
    owners are away) keep their NORMAL comfort heating. Included tanks have comfort heating
    cleared and only get an anti-legionella cycle when one is due. Disabled tanks drop out of
    both lists.
    """
    enabled = [wh for wh in water_heaters_cfg if wh.get("enabled", True)]
    excluded = [wh for wh in enabled if excluded_from_vacation(wh)]
    included = [wh for wh in enabled if not excluded_from_vacation(wh)]
    return excluded, included


def anti_legionella_heaters(included_cfg: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The on-vacation tanks that still get the anti-legionella cycle.

    ``anti_legionella: false`` on a water heater opts it out: a spa (hot tub) cannot
    reach 65 C anyway — its own controller tops out near 40 C — so the cycle only
    buys hours of heating an empty house never uses. Only an explicit false opts
    out; absent keeps today's behaviour.
    """
    return [wh for wh in included_cfg if wh.get("anti_legionella", True) is not False]


def room_heaters_off(
    vacation_strategy: Mapping[str, Any] | None,
    vacation_enabled: bool,
    load_cfg: Mapping[str, Any] | None,
) -> bool:
    """True => this room heater stays out of its calendar windows while away.

    Opt-in through ``vacation.room_heaters_off: true`` (absent => today's behaviour:
    the calendar keeps heating the room every evening of the vacation). Applies to
    ``cyclic_loads`` in ``mode: window`` only — a pool pump's daily need is not
    comfort and is left alone. A load with ``exclude_from_vacation: true`` (a guest
    in that room) keeps its calendar. The setback temperature, if configured, still
    holds: away is "always outside the window", not "frost allowed".
    """
    if not vacation_enabled:
        return False
    if (vacation_strategy or {}).get("room_heaters_off") is not True:
        return False
    return not excluded_from_vacation(load_cfg)
