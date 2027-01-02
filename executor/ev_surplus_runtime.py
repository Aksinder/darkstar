"""
EV surplus controller — runtime wiring (config + live read + actuation).

Wraps the pure control law in ``ev_surplus.py``: reads the live sensors and each charger's
state from HA, calls ``compute_ev_surplus``, then actuates through the write-guard. Default
OFF. Tesla current is set via ``number.set_value``; the Easee via its flash-SAFE
``easee.set_charger_dynamic_limit`` service (NEVER the non-dynamic max/circuit limits).

Kept separate from the engine so the integration there is a two-line construct-and-call.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from planner.ev_priority import live_floor_soc, track_floor_band

from .ev_surplus import (
    ChargerCommand,
    ChargerState,
    EVSurplusConfig,
    EVSurplusInputs,
    EVSurplusTick,
    WriteGuardConfig,
    _deadline_required_w,
    _fuse_own_draw_a,
    battery_fill_slack_kwh,
    battery_reserve_active,
    battery_tier_active,
    compute_ev_surplus,
    ev_priority_battery_cap_w,
    fuse_battery_charge_cap_w,
    should_write_current,
)

logger = logging.getLogger("darkstar.ev_surplus")

# How often to re-attempt releasing an expired override selector back to "auto". Slow,
# because the happy path needs exactly one write: the next read then sees "auto" and the
# clock clears itself. This cadence only governs RETRIES after a failed write, and it
# also bounds the log to one line per interval instead of one per 60 s tick forever.
_OVERRIDE_RESET_RETRY_S = 600.0
# A foreign clamp that never moves again is presumed STALE, not present. The latch
# suppresses raises, and the release predicate needs the device value to rise — which
# only Darkstar or the adversary can do, and Darkstar has stopped writing. Without an
# expiry the latch is self-sustaining: one spurious detection pins a charger at its
# floor for the rest of the session (measured 2026-09-12, the Tesla held 5 A from 09:39
# with ~3 kW of surplus exporting past it). Expiring lets normal control write once
# more; a live adversary rewrites the register and re-latches within a tick, so the cost
# of being wrong is one write per hour, not a fight.
_CLAMP_STALE_AFTER_S = 3600.0
# Hold horizon for the plug / home reads when their entity cannot answer. An
# integration that went dark has not said the cable is out or the car left — the
# 2026-09-10 outage turned "unknown" into "unplugged" and idled a 33 % car all night.
_EV_READ_HOLD_S = 24 * 3600.0
# A held SoC is rolled forward by delivered energy while the charger draws more than
# this; one tick may credit at most _HELD_SOC_MAX_DT_S. Without a capacity_kwh to roll
# against, the hold is dropped after _HELD_SOC_BLIND_DRAW_S of drawing.
_HELD_SOC_DRAW_MIN_W = 100.0
_HELD_SOC_MAX_DT_S = 120.0
_HELD_SOC_BLIND_DRAW_S = 1800.0
# A one-off departure that passed with the car still plugged in and below its trip
# target stays an URGENT deadline (sized as if this many hours were left, i.e. full
# power) for up to _MISSED_DEPARTURE_GRACE_S after it, then is dropped.
_MISSED_DEPARTURE_GRACE_S = 4 * 3600.0
_MISSED_DEPARTURE_URGENT_H = 0.25
# ...unless it is within this many SoC points of that target: the urgent floor
# sizes ANY gap against 0.25 h, so a car resting a point or two under its own
# charge limit (rounding, settle-back, a dead-reckoned SoC) would be held at full
# power for the whole grace. Default of executor.ev_surplus.
# missed_departure_tolerance_percent; applies to the post-departure grace ONLY.
_MISSED_DEPARTURE_TOLERANCE_PCT = 2.0
# The grace only arms for a departure the car was OBSERVED plugged in at home for
# (continuously since at or before the departure, within one tick of slack). An
# observation gap longer than _PRESENCE_GAP_S (restart, stalled loop) breaks the
# continuity — the car may have left and come back unseen. The gap exceeds the
# store's SAVE_MIN_INTERVAL_S (the on-disk last-seen may lag by that) plus a restart.
_PRESENCE_GAP_S = 900.0
# ...unless the gap was a BLACKOUT the servo itself sat through (ticks ran, the
# plug/home entities were unreadable and held): charger/cloud outages around the
# departure are what the grace exists for. The run is bridged when the first fresh
# reading after it is plugged + home and a fresh SoC has not dropped by more than
# this since before the blackout (a drop means the car drove).
_PRESENCE_SOC_DROP_PCT = 1.0
# An ACTIVE grace keeps its urgent deadline through this long without a fresh
# plug/home reading (3 ticks at the 60 s cadence), so a flapping sensor does not
# start/stop the charger; a longer blackout pauses it.
_MISSED_DEPARTURE_STALE_HOLD_S = 180.0
_MISSED_DEPARTURE_PRESENCE_SLACK_S = 180.0
# Namespace of this controller's holds in backend/core/ev_hold_store.py.
_HOLD_NAMESPACE = "servo"
# A switch state must be this much newer than our last command to overrule it:
# HA's optimistic echo of the command itself lands within a second or two.
_SWITCH_RECONCILE_MARGIN_S = 30.0
# A switch that has disagreed with our memory for this long is believed whatever its
# timestamps say. Longer than one Tesla Fleet poll (~10 min), so a state that is merely
# late is never adopted; short enough that a wrong belief costs minutes, not a night.
_SWITCH_DISAGREE_ADOPT_S = 900.0
# At most one forced refresh per charger this often when a stop cannot wait.
_STOP_VERIFY_INTERVAL_S = 120.0

# Waking a car we cannot SEE. The wake button used to be pressed only after a failed
# start — so a car whose entities went blank (the Tesla Fleet integration reports
# everything `unknown` after a Home Assistant restart until the car next comes
# online) was woken at the moment charging was already due, if at all. With a
# deadline coming, that is too late to find out the car is unreachable.
_BLIND_WAKE_AFTER_S = 3600.0        # unreadable this long before a wake is spent on it
_BLIND_WAKE_WINDOW_H = 12.0         # ...and only with a deadline this close
_BLIND_WAKE_COOLDOWN_S = 3 * 3600.0  # at most four presses inside the window
_FROZEN_WAKE_AFTER_S = 1800.0       # offline this long before its snapshot is doubted
_FROZEN_WAKE_COOLDOWN_S = 2 * 3600.0  # a car that really is away costs <= 6 presses a night
# Tesla Fleet holds a wake press open until the car answers: wake_up, then sleeps of
# 5/10/15 s between checks, about 30 s at most. The client's 5 s write deadline cut
# every press short, and its retries pressed twice more (the 7 s triplets of
# 2026-11-15/16). One press, allowed to finish.
_WAKE_PRESS_TIMEOUT_S = 40.0
_UNREADABLE = {"", "unknown", "unavailable", "none"}
# Before sending switch.turn_on, a power reading older than this is re-fetched
# (homeassistant.update_entity) so a car that started itself is adopted instead of
# commanded. The Tesla Fleet integration polls every ~10 min while awake and not at
# all while asleep, so a 9-minute-old zero is ignorance, not evidence.
_START_VERIFY_STALE_S = 120.0

_TRUEISH = {"on", "home", "true", "charging", "connected", "plugged", "1"}


@dataclass
class EVSurplusChargerCfg:
    """One charger's control wiring for the surplus controller."""

    id: str
    switch_entity: str | None = None  # on/off
    current_entity: str | None = None  # number.* set_value path (e.g. Tesla)
    # Where to READ the device's current limit back from. Defaults to current_entity,
    # which for a number.* is both the write target and the readback. Only needs setting
    # where the two differ — the Easee is written through a service and would read back
    # from a sensor, and its dynamic-limit sensor updates only every ~37 min, so it is
    # deliberately left unset for now (see readback_entity).
    current_readback_entity: str | None = None
    easee_device_id: str | None = None  # easee.set_charger_dynamic_limit device (e.g. Easee)
    power_entity: str | None = None
    plug_entity: str | None = None
    home_entity: str | None = None  # device_tracker; absent => assume home
    home_states: tuple[str, ...] = ("home",)
    override_entity: str | None = None  # input_select auto/force_on/force_off
    # A force expires back to auto after this many minutes (0 = never). The heaters
    # have had this from the start; the EVs did not, and the failure mode is worse
    # here: a forgotten Tesla force_on grid-charges at 16 A three-phase to the car's
    # own limit, at any price, indefinitely. The clock starts when the selection is
    # first SEEN (the executor may have been down when it was flipped).
    override_timeout_minutes: float = 0.0
    # Optional button that wakes a sleeping car (e.g. button.my_tesla_wake).
    # A sleeping Tesla answers switch.turn_on with HTTP 500, so a plugged-in car
    # sitting on surplus can never start. On an actuation failure the runtime
    # presses this once (cooldown-limited) so the backoff retry lands on a woken
    # car. Pressing costs one API call and no vehicle wake-lock beyond the usual.
    wake_entity: str | None = None
    # Vehicle online/asleep sensor (binary_sensor, "on" = online). While it reads off,
    # every other entity of the car is a frozen snapshot from its last poll.
    online_entity: str | None = None
    # Believe what we COMMANDED while the power sensor has not yet caught up with it.
    # A Tesla reports charger power on a multi-minute poll, so right after a start the
    # servo reads 0 W from a car that is already pulling 5 kW — and since the control
    # law is "target = measured draw + headroom", a car that has just eaten the export
    # looks exactly like a cloud. The servo then switches off the load it just created.
    # Only ever substitutes while the reading demonstrably predates our own write.
    trust_commanded_draw: bool = True
    # ...and for at most this long. Without a bound the substitution never ends: on a
    # poll-and-write-on-change sensor the value does NOT move when the car declines, so
    # last_updated never advances past our write. Measured on this exact site,
    # sensor.my_tesla_charger_power held 0.0 with a frozen last_updated for 3.6 h
    # while the integration reported every 600 s.
    #
    # Sized as R + T, where R is the charger's REPORT interval and T the 60 s servo tick:
    #   Tesla  R = 600 s — tesla_fleet publishes the whole charging cluster on a hard
    #          grid (every recorded value change lands 600.0 s apart, and last_reported
    #          keeps beating while the car is asleep and disconnected) => ttl >= 660.
    #   Easee  R ~ 6 s — event-driven, it pushes the result of our own write
    #          (2026-08-30 08:28:08 115 W -> 08:28:14 1801 W) => ttl >= 66.
    # Ceiling is that charger's min_off_s: never believe the fiction for longer than the
    # lockout it exists to prevent. Tesla [660, 900], Easee [66, 180] — so NO single
    # global value exists, and this is deliberately per-charger.
    #
    # NOT the value-change interval, which is far longer (median ~450 s, max ~8954 s)
    # and measures something else entirely: how often the car's draw happens to change.
    commanded_draw_ttl_s: float = 900.0
    priority: int = 0
    min_current_a: float = 6.0
    max_current_a: float = 16.0
    phases: int = 3
    voltage_v: float = 230.0
    # --- Departure / target-SoC awareness (all optional) ---
    soc_entity: str | None = None  # current SoC (input_number.fmb_soc / sensor.*_battery_level)
    target_soc_entity: str | None = None  # user-settable target % (input_number); None => no cap
    # Config-constant comfort cap, used when no target_soc_entity is wired (owner decision:
    # the FMB's 150 km cap is a plain config value, not another helper). An entity, when
    # configured AND readable, wins; this is the fallback. None + no entity => no cap.
    target_soc: float | None = None
    # Comfort-demotion threshold: at/above this SoC the charger yields surplus to every
    # non-demoted charger but keeps charging on what remains, up to the cap (owner:
    # "FMB till 150 km, sedan Teslan, sedan FMB mer"). An ACTIVE manual priority
    # selection disables demotion — an explicit order is taken literally.
    comfort_soc: float | None = None
    departure_entity: str | None = None  # input_datetime (date+time) -> 'timestamp' attr (epoch)
    # SoC target for a ONE-OFF departure (input_number, %). When the active deadline
    # is the user-set departure entity (not the weekday recurrence), the grid-backed
    # floor charges toward THIS instead of floor_soc: an explicit trip means "have the
    # car ready", best effort from plug-in time. The recurrence keeps the low
    # guarantee band — that distinction is what fixed the old price-blind
    # charge-to-90-every-night bug, and it is preserved. None => floor_soc always.
    departure_target_entity: str | None = None
    # The guarantee band's upper SoC (what the deadline floor charges toward). Plain config
    # value per owner decision — the current SoC comes from soc_entity, the comfort cap from
    # target_soc_entity; this is the third, distinct number. None => floor uses the cap (legacy).
    floor_soc: float | None = None
    # Owner-settable minimum level (input_number, %). When wired AND readable it replaces
    # floor_soc as the guarantee target, and the plan-floor gate moves with it; unreadable
    # or out of range => floor_soc. One-off departures still charge toward the trip target.
    floor_soc_entity: str | None = None
    # Recurring deadline (e.g. the commuter car's weekday 07:30): days as lowercase
    # three-letter names, local wall-clock time "HH:MM" in `timezone`. Effective deadline =
    # earliest(future departure_entity timestamp, next recurring occurrence) — the
    # input_datetime stays as a one-off override (an extra trip), the recurrence never rots.
    recurring_deadline_days: tuple[str, ...] = ()
    recurring_deadline_time: str | None = None
    capacity_kwh: float = 0.0  # usable battery capacity (sizes the deadline floor); 0 => no floor
    charge_efficiency: float = 0.9  # plug->battery efficiency for the deadline floor
    # When vacation is active (see EVSurplusRuntimeConfig.vacation_entity) the target switches to
    # this. e.g. FMB -> 15 (cap at 15%, solar-only since it has no departure deadline). None =>
    # vacation does not change this charger's target (e.g. the Tesla leaving FOR the trip).
    vacation_target_soc: float | None = None
    # Per-charger write pacing (None => the global guard). Lets an API-expensive
    # charger (Tesla: every write wakes the car) be paced harder than a cheap one
    # (Easee dynamic limit: RAM-safe, free).
    write_guard: WriteGuardConfig | None = None
    # Which grid phases this car's DRAW lands on (lowercase names matching the fuse
    # guard's phase_entities keys). EMPTY = unknown => conservative (all phases).
    # Maps the CAR, not the box: the 3-phase-wired Easee carries the 1-phase FMB.
    phase_map: tuple[str, ...] = ()
    # Restart dwell after a stop (s): once stopped, the charger may not restart for
    # this long. Deadline floors are exempt. 0 = no dwell (legacy).
    min_off_s: float = 0.0
    # S3 bridge: honour kepler's per-slot charging plan as a grid-backed FLOOR for
    # this charger (price-optimal night placement instead of the evenly-smeared
    # deadline backstop). Default OFF for staged rollout.
    plan_floor: bool = False
    # Plan floors are honoured only BELOW this SoC — single-sourced at parse time
    # from the PLANNER's first penalty band (its guarantee band), NOT floor_soc:
    # the FMB's guarantee band tops at 86 while its emergency floor_soc is 40, and
    # gating on 40 would kill night charging for the whole 40-86 band (S3 note).
    # Above the gate, planned slots are surplus HINTS, never grid-backed (F11:
    # a cloud gap in a topup slot must not buy 0.35-valued energy at import price).
    plan_gate_soc: float | None = None
    # Per-charger shadow: log decisions + advance the write-guard state, but never
    # call HA services. Rollout gate for a re-introduced charger — the GLOBAL
    # executor shadow flag would shadow battery/water too.
    shadow: bool = False

    @property
    def controllable(self) -> bool:
        return bool(self.current_entity or self.easee_device_id)

    @property
    def readback_entity(self) -> str | None:
        """Entity to read the device's current limit back from, or None for no readback.

        Falls back to current_entity so a number.*-controlled charger gets the readback
        with no config change at all. A charger written through a service (the Easee)
        has no readable analogue here and simply gets None — the reconciliation and the
        foreign-clamp rule then never engage for it, which is today's behaviour.
        """
        return self.current_readback_entity or self.current_entity


@dataclass
class EVSurplusRuntimeConfig:
    """Full executor.ev_surplus config: sources + policy + chargers."""

    enabled: bool = False
    pv_power_entity: str | None = None
    grid_power_entity: str | None = None  # signed, + import
    battery_power_entity: str | None = None  # signed, + charge
    battery_soc_entity: str | None = None
    price_entity: str | None = None
    remaining_solar_entity: str | None = None  # optional; absent => battery-assist tier inert
    vacation_entity: str | None = None  # input_boolean.vacation_mode; flips per-charger vacation targets
    # Manual fleet priority (owner-adjustable): an input_select whose selected option maps,
    # via priority_orders, to an explicit charger ordering for the SURPLUS class only —
    # floors (deadline/plan) always outrank, so the selector distributes comfort, not need.
    # Missing/unknown option (or unreadable entity) => configured per-charger priorities.
    priority_entity: str | None = None  # e.g. input_select.darkstar_ev_priority
    priority_orders: dict[str, list[str]] = field(default_factory=dict)
    # Owner alert: when a deadline floor grid-forces a car at an import price above
    # this, home charging costs more than supercharging on the road would — notify
    # (once per plug-in session) so the owner can choose. None => never.
    supercharger_price_sek_per_kwh: float | None = None
    notify_service: str | None = None  # e.g. notify.notify_owner
    # Local timezone for recurring deadlines (wall-clock "07:30" must survive DST — the
    # naive-datetime trap class; never compare naive local against epoch).
    timezone: str = "Europe/Stockholm"
    # Missed one-off departure grace: no catch-up charging when the car is within
    # this many SoC points of its trip target (0 = only at/above the target).
    missed_departure_tolerance_percent: float = _MISSED_DEPARTURE_TOLERANCE_PCT
    # --- 25 A/phase main-fuse guard ---
    # phase_entities maps phase name -> grid meter current sensor (|A|, the actual
    # fuse current). Stale/unreadable readings (age > stale_after_s, or unavailable)
    # trigger the fail-safe: all cars OFF — a blind guard must not hold 16 A commands
    # while VVB/battery/house stack underneath (min-clamp math: 36.8 A = guaranteed
    # fuse blow). The meter and these sensors share one Modbus integration and die
    # together, so the fail-safe also arms from the core-sensor skip path.
    fuse_guard_enabled: bool = False
    fuse_limit_a: float = 25.0
    fuse_margin_a: float = 2.0
    fuse_phase_entities: dict[str, str] = field(default_factory=dict)
    fuse_stale_after_s: float = 180.0
    policy: EVSurplusConfig = field(default_factory=EVSurplusConfig)
    guard: WriteGuardConfig = field(default_factory=WriteGuardConfig)
    chargers: list[EVSurplusChargerCfg] = field(default_factory=lambda: [])


def _f(v: Any) -> float | None:
    if v is None or v in ("unknown", "unavailable", ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


_DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _hhmm(v: Any) -> str | None:
    """Coerce a config time to "HH:MM"; YAML 1.1 parses unquoted 7:30 as int 450."""
    if isinstance(v, int):
        return f"{v // 60:02d}:{v % 60:02d}" if 0 <= v <= 1439 else None
    return str(v or "") or None


def next_recurring_deadline_ts(
    days: tuple[str, ...], time_str: str | None, now_ts: float, tz_name: str
) -> float | None:
    """Epoch of the next occurrence of a recurring local wall-clock deadline, else None.

    ``days`` are lowercase three-letter names; ``time_str`` is local "HH:MM". All wall-clock
    math runs in the configured IANA timezone and only the final result is converted to epoch
    — the container runs LOCAL time and naive/epoch mixups are this repo's recurring bug
    class (see the tz-trap incidents), so no naive datetime ever leaves this function.
    Invalid day names are ignored; no valid day or time => None (feature off).
    """
    if not days or not time_str:
        return None
    # YAML 1.1 sexagesimal defense (mirrors the planner's calculate_ev_deadline): an
    # unquoted `recurring_deadline_time: 7:30` parses as int 450 (minutes since midnight).
    if isinstance(time_str, int):
        if 0 <= time_str <= 1439:
            time_str = f"{time_str // 60:02d}:{time_str % 60:02d}"
        else:
            logger.warning("EV surplus: invalid recurring_deadline_time integer %r", time_str)
            return None
    try:
        hour, minute = (int(p) for p in time_str.split(":"))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError
    except (ValueError, AttributeError):
        logger.warning("EV surplus: invalid recurring_deadline_time %r", time_str)
        return None
    wanted = {d for d in days if d in _DAY_NAMES}
    if not wanted:
        logger.warning("EV surplus: no valid recurring_deadline_days in %r", days)
        return None
    try:
        tz = ZoneInfo(tz_name)
    except (KeyError, ZoneInfoNotFoundError):
        logger.warning("EV surplus: unknown timezone %r, using Europe/Stockholm", tz_name)
        tz = ZoneInfo("Europe/Stockholm")
    now_local = datetime.fromtimestamp(now_ts, tz)
    for day_offset in range(8):  # today + 7 covers every weekday pattern
        cand = (now_local + timedelta(days=day_offset)).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        if _DAY_NAMES[cand.weekday()] in wanted and cand.timestamp() > now_ts:
            return cand.timestamp()
    return None  # unreachable with a valid day set; defensive


def _valid_phase_map(
    raw_map: list[Any], fg: dict[str, Any], charger_id: str
) -> tuple[str, ...]:
    """Lowercase the map and drop names not in fuse_guard.phase_entities.

    A typo ('l1' vs 'a') would otherwise make every reading lookup miss and
    silently turn the mapped charger into a no-increase hold — dropping to ()
    instead degrades to the CONSERVATIVE all-phases budget, loudly.
    """
    names = tuple(str(p).lower() for p in raw_map)
    known = {str(k).lower() for k in cast("dict[str, Any]", fg.get("phase_entities") or {})}
    if not names or not known:
        return names
    kept = tuple(n for n in names if n in known)
    if kept != names:
        logger.warning(
            "Charger %s: phase_map %r has names outside phase_entities %r — "
            "using conservative all-phases budgeting",
            charger_id, names, sorted(known),
        )
        return ()
    return kept


def _plan_gate_soc(planner_entry: dict[str, Any] | None, charger_id: str) -> float | None:
    """The plan-floor soc-gate = the PLANNER's first penalty band's max_soc.

    Single source (F6): the gate IS the guarantee band, so an owner edit to the
    band moves the gate with it. None (no planner entry / no bands) => a
    plan_floor charger gets NO grid-backed plan floors (gate everything).
    """
    if not planner_entry:
        return None
    bands: Any = planner_entry.get("penalty_levels") or []
    if not bands:
        return None
    v = _f(bands[0].get("max_soc"))
    if v is None:
        logger.warning("Charger %s: unparsable first penalty band — plan floors gated off", charger_id)
    return v


def _parse_auto_order(raw: Any) -> str:
    """Validate policy.auto_order; an unknown value falls back LOUDLY to legacy.

    Silent fallback would leave a typo ("soc-gap") running the old order for weeks
    with nothing in the log — the same dead-config class as the deprecated
    max_hours_between_heating.
    """
    if raw is None:
        return "priority"
    value = str(raw).strip().lower()
    if value in ("priority", "soc_gap"):
        return value
    logger.warning(
        "EV surplus: unknown policy.auto_order %r — using 'priority' (valid: "
        "priority, soc_gap)", raw,
    )
    return "priority"


def parse_ev_surplus_config(
    executor_data: dict[str, Any],
    timezone: str | None = None,
    planner_ev_chargers: list[dict[str, Any]] | None = None,
) -> EVSurplusRuntimeConfig | None:
    """Build the runtime config from ``executor.ev_surplus``; None if absent.

    ``timezone`` is the RESOLVED site timezone (root-level config key) — the caller must
    pass it; ``executor.timezone`` does not exist in the schema, so reading it here would
    silently pin recurring deadlines to the Stockholm fallback on every non-SE site.
    ``planner_ev_chargers`` is the ROOT ev_chargers list — the plan-floor soc-gate is
    single-sourced from each charger's FIRST penalty band so servo gate and planner
    guarantee band can never drift apart (F6).
    """
    raw_any = executor_data.get("ev_surplus")
    if not isinstance(raw_any, dict):
        return None
    raw = cast("dict[str, Any]", raw_any)
    pol = cast("dict[str, Any]", raw.get("policy", {}) or {})
    ba = cast("dict[str, Any]", pol.get("battery_assist", {}) or {})
    guard_raw = cast("dict[str, Any]", raw.get("write_guard", {}) or {})
    policy = EVSurplusConfig(
        enabled=bool(raw.get("enabled", False)),
        cheap_grid_price_sek=_f(pol.get("cheap_grid_price_sek")),
        cheap_grid_allowance_w=float(pol.get("cheap_grid_allowance_w", 3680.0)),
        battery_assist_enabled=bool(ba.get("enabled", False)),
        battery_assist_max_price_sek=float(ba.get("max_price_sek", 0.0)),
        battery_assist_min_remaining_solar_kwh=float(ba.get("min_remaining_solar_kwh", 8.0)),
        battery_assist_floor_soc=float(ba.get("floor_soc", 40.0)),
        battery_assist_allowance_w=float(ba.get("allowance_w", 6000.0)),
        battery_assist_soc_hysteresis=float(ba.get("soc_hysteresis", 3.0)),
        ev_priority_battery_cap_enabled=bool(
            cast("dict[str, Any]", pol.get("ev_priority_battery_cap") or {}).get("enabled", False)
        ),
        ev_priority_cap_hysteresis_w=float(
            cast("dict[str, Any]", pol.get("ev_priority_battery_cap") or {}).get("hysteresis_w", 200.0)
        ),
        gain=float(pol.get("gain", 0.5)),
        deadband_w=float(pol.get("deadband_w", 250.0)),
        auto_order=_parse_auto_order(pol.get("auto_order")),
        # NOTE: must match the pure-layer default (1.0) — a diverging parse default
        # here silently reintroduces the coarse 2 A grid on sites without the key.
        current_step_a=float(pol.get("current_step_a", 1.0)),
        start_hysteresis=float(pol.get("start_hysteresis", 0.15)),
        quantum_deadband_k=float(pol.get("quantum_deadband_k", 1.5)),
        schmitt_fraction=float(pol.get("schmitt_fraction", 0.7)),
        battery_yield_soc=float(pol.get("battery_yield_soc", 0.0)),
        battery_capacity_kwh=float(pol.get("battery_capacity_kwh", 0.0)),
        battery_charge_efficiency=float(pol.get("battery_charge_efficiency", 0.95)),
        battery_fill_margin_kwh=float(pol.get("battery_fill_margin_kwh", 3.0)),
        battery_fill_margin_hysteresis_kwh=float(
            pol.get("battery_fill_margin_hysteresis_kwh", 2.0)
        ),
    )

    def _parse_guard(raw_g: dict[str, Any], fallback: WriteGuardConfig) -> WriteGuardConfig:
        def _opt(key: str) -> float | None:
            v = _f(raw_g.get(key))
            return v if v is not None else getattr(fallback, key)

        return WriteGuardConfig(
            min_step_a=float(raw_g.get("min_step_a", fallback.min_step_a)),
            min_interval_s=float(raw_g.get("min_interval_s", fallback.min_interval_s)),
            min_interval_up_s=_opt("min_interval_up_s"),
            min_interval_down_s=_opt("min_interval_down_s"),
        )

    guard = _parse_guard(guard_raw, WriteGuardConfig())
    fg = cast("dict[str, Any]", raw.get("fuse_guard", {}) or {})
    fuse_enabled = bool(fg.get("enabled", False))
    if fuse_enabled and (
        not bool(raw.get("enabled", False))
        or not raw.get("chargers")
        or not fg.get("phase_entities")
    ):
        # A guard that can never run its read path would permanently zero the
        # engine's battery cap (never-read => fail-safe 0) or fail-safe every
        # tick on an empty entity map — reject the combination loudly instead.
        logger.warning(
            "fuse_guard disabled: requires ev_surplus.enabled, chargers and "
            "phase_entities"
        )
        fuse_enabled = False
    # The pure clamp activates via policy.fuse_budget_a (limit minus margin).
    if fuse_enabled:
        policy.fuse_budget_a = float(fg.get("limit_a", 25.0)) - float(fg.get("margin_a", 2.0))
    planner_by_id: dict[str, dict[str, Any]] = {
        str(e.get("id", "")): e for e in (planner_ev_chargers or [])
    }
    chargers: list[EVSurplusChargerCfg] = []
    for c in cast("list[dict[str, Any]]", raw.get("chargers", []) or []):
        if not c.get("id"):
            continue
        chargers.append(
            EVSurplusChargerCfg(
                id=str(c["id"]),
                switch_entity=c.get("switch_entity") or None,
                current_entity=c.get("current_entity") or None,
                current_readback_entity=c.get("current_readback_entity") or None,
                easee_device_id=c.get("easee_device_id") or None,
                power_entity=c.get("power_entity") or None,
                plug_entity=c.get("plug_entity") or None,
                home_entity=c.get("home_entity") or None,
                home_states=tuple(c.get("home_states", ["home"])),
                override_entity=c.get("override_entity") or None,
                override_timeout_minutes=float(c.get("override_timeout_minutes", 0.0) or 0.0),
                wake_entity=c.get("wake_entity") or None,
                online_entity=c.get("online_entity") or None,
                trust_commanded_draw=bool(c.get("trust_commanded_draw", True)),
                commanded_draw_ttl_s=float(c.get("commanded_draw_ttl_s", 900.0)),
                priority=int(c.get("priority", 0)),
                min_current_a=float(c.get("min_current_a", 6.0)),
                max_current_a=float(c.get("max_current_a", 16.0)),
                phases=int(c.get("phases", 3)),
                voltage_v=float(c.get("voltage_v", 230.0)),
                soc_entity=c.get("soc_entity") or None,
                target_soc_entity=c.get("target_soc_entity") or None,
                target_soc=_f(c.get("target_soc")),
                comfort_soc=_f(c.get("comfort_soc")),
                departure_entity=c.get("departure_entity") or None,
                departure_target_entity=c.get("departure_target_entity") or None,
                floor_soc=_f(c.get("floor_soc")),
                floor_soc_entity=c.get("floor_soc_entity") or None,
                recurring_deadline_days=tuple(
                    str(d).lower()[:3]
                    for d in cast("list[Any]", c.get("recurring_deadline_days", []) or [])
                ),
                recurring_deadline_time=_hhmm(c.get("recurring_deadline_time")),
                capacity_kwh=float(c.get("capacity_kwh", 0.0)),
                charge_efficiency=float(c.get("charge_efficiency", 0.9)),
                vacation_target_soc=_f(c.get("vacation_target_soc")),
                write_guard=(
                    _parse_guard(cast("dict[str, Any]", c["write_guard"]), guard)
                    if isinstance(c.get("write_guard"), dict)
                    else None
                ),
                phase_map=_valid_phase_map(
                    cast("list[Any]", c.get("phase_map", []) or []),
                    fg if fuse_enabled else {},
                    str(c.get("id", "?")),
                ),
                min_off_s=float(c.get("min_off_s", 0.0)),
                plan_floor=bool(c.get("plan_floor", False)),
                plan_gate_soc=_plan_gate_soc(
                    planner_by_id.get(str(c.get("id", ""))), str(c.get("id", "?"))
                ),
                shadow=bool(c.get("shadow", False)),
            )
        )
        # Easee 6 A hard floor (owner-confirmed: the FMB STOPS CHARGING below 6 A).
        # Structural backstop against a config typo — parse clamps + warns; the
        # runtime additionally hard-refuses any 1-5 A Easee write (belt & braces).
        last = chargers[-1]
        if last.easee_device_id and last.min_current_a < 6.0:
            logger.warning(
                "Charger %s: min_current_a %.1f below the Easee 6 A floor — clamping to 6",
                last.id,
                last.min_current_a,
            )
            last.min_current_a = 6.0
    for _cc in chargers:
        if _cc.plan_floor:
            _pe = planner_by_id.get(_cc.id) or {}
            if str(_pe.get("switch_entity") or "").strip():
                # Two live actuation paths would fight in the same tick — hard-
                # disable the bridge for this charger rather than just warning.
                logger.warning(
                    "Charger %s: plan_floor DISABLED — the planner entry has a "
                    "switch_entity and the legacy _control_ev_charger path runs "
                    "BEFORE the servo in the same tick (F4). Clear the planner "
                    "switch_entity to enable the bridge.",
                    _cc.id,
                )
                _cc.plan_floor = False
            elif _cc.plan_gate_soc is None:
                logger.warning(
                    "Charger %s: plan_floor is set but no planner guarantee band "
                    "was found — every plan slot will be gated off (silent no-op "
                    "otherwise). Add penalty_levels to the planner entry.",
                    _cc.id,
                )
    tolerance = _f(raw.get("missed_departure_tolerance_percent"))
    if tolerance is None or not math.isfinite(tolerance) or tolerance < 0.0:
        if raw.get("missed_departure_tolerance_percent") is not None:
            logger.warning(
                "EV surplus: invalid missed_departure_tolerance_percent %r — using %.0f",
                raw.get("missed_departure_tolerance_percent"),
                _MISSED_DEPARTURE_TOLERANCE_PCT,
            )
        tolerance = _MISSED_DEPARTURE_TOLERANCE_PCT
    return EVSurplusRuntimeConfig(
        enabled=bool(raw.get("enabled", False)),
        pv_power_entity=raw.get("pv_power_entity") or None,
        grid_power_entity=raw.get("grid_power_entity") or None,
        battery_power_entity=raw.get("battery_power_entity") or None,
        battery_soc_entity=raw.get("battery_soc_entity") or None,
        price_entity=raw.get("price_entity") or None,
        remaining_solar_entity=raw.get("remaining_solar_entity") or None,
        vacation_entity=raw.get("vacation_entity") or None,
        priority_entity=raw.get("priority_entity") or None,
        supercharger_price_sek_per_kwh=_f(raw.get("supercharger_price_sek_per_kwh")),
        notify_service=raw.get("notify_service") or None,
        priority_orders={
            str(k).lower(): [str(cid) for cid in cast("list[Any]", v)]
            for k, v in cast(
                "dict[str, Any]", raw.get("priority_orders", {}) or {}
            ).items()
            if isinstance(v, list)
        },
        timezone=str(timezone or executor_data.get("timezone") or "Europe/Stockholm"),
        missed_departure_tolerance_percent=tolerance,
        fuse_guard_enabled=fuse_enabled,
        fuse_limit_a=float(fg.get("limit_a", 25.0)),
        fuse_margin_a=float(fg.get("margin_a", 2.0)),
        fuse_phase_entities={
            str(k).lower(): str(v)
            for k, v in cast("dict[str, Any]", fg.get("phase_entities", {}) or {}).items()
            if v
        },
        fuse_stale_after_s=float(fg.get("stale_after_s", 180.0)),
        policy=policy,
        guard=guard,
        chargers=chargers,
    )


@dataclass
class ActuationResult:
    """What ``_actuate`` ACTUALLY pushed to the device this tick — not what it wanted.

    Before 2026-09-01 ``_actuate`` returned None and the run loop appended
    ``cmd.set_current_a`` to ``applied`` regardless of whether any service call had
    been made. ``_actuate`` has six early ``return`` paths, four of them silent, so
    the summary line

        EV surplus: ... -> [('tesla', True, 16.0)]

    could repeat unchanged for 41 consecutive ticks off a SINGLE write. It did, on the
    night of 2026-08-31: an HA automation clamped the car to 5 A at 02:20:00 while the
    servo kept logging 16.0, because ``should_write_current`` saw its own stale intent
    (|16.0 - 16.0| = 0 < min_step_a) and suppressed every subsequent write. Reading that
    log as evidence of delivery cost an investigation an hour and produced a wrong
    root cause. ``a_written`` is the fix: it is None whenever nothing left the process.

    ``suppressed`` names WHY no current write happened, so the four silent returns are
    visible for the first time:
    ``guard`` (write-guard pacing / min-step), ``schmitt`` (quantizer dead zone),
    ``easee_floor`` (sub-6 A refusal), ``no_current_write`` (off, uncontrollable, or no
    amps in the command).

    ``shadow`` records that service calls were suppressed by shadow mode, which is NOT
    the same as being suppressed by a guard — shadow deliberately keeps the full decision
    path so its logs show realistic write rates.
    """

    a_written: float | None = None
    switch_written: bool | None = None
    suppressed: str | None = None
    shadow: bool = False


class EVSurplusController:
    """Stateful runtime: reads HA, computes, actuates through the write-guard."""

    def __init__(self, cfg: EVSurplusRuntimeConfig):
        self.cfg = cfg
        # Per-charger write-guard memory.
        self._last_a: dict[str, float] = {}
        # The last current value Darkstar actually PUT ON THE REGISTER. Distinct from
        # _last_a, which is intent plus every later reconciliation: a downward readback
        # sync writes it, and so does the reality-adoption path (power / (phases*volts)).
        # Only this dict can answer "did we put that value there?", which is exactly the
        # question the foreign-clamp discriminator asks.
        self._written_a: dict[str, float] = {}
        # Last readable plug / home answers, for the unreadable-entity hold.
        self._last_good_plug: dict[str, tuple[bool, float]] = {}
        self._last_good_home: dict[str, tuple[bool, float]] = {}
        # Last SoC actually read per charger, and which chargers are running on it
        # right now. A parked car's SoC does not fall, so the remembered value is
        # good enough to keep the deadline and plan floors armed through a
        # blackout — with no SoC at all both floors switch off and the car gets
        # nothing (2026-09-27/28: 13 %, departure 07:30, zero charge).
        self._last_good_soc: dict[str, tuple[float, float]] = {}
        self._soc_held: set[str] = set()
        # While a HELD SoC is in use and the charger delivers, the car is no longer
        # parked: energy delivered since the hold began (kWh at the plug), seconds of
        # drawing, and the previous tick's timestamp. Cleared by a fresh reading.
        self._held_soc_kwh: dict[str, float] = {}
        self._held_soc_draw_s: dict[str, float] = {}
        self._held_soc_tick_ts: dict[str, float] = {}
        self._hold_warned: set[str] = set()
        # Missed one-off departures: the departure ts whose grace has ENDED (car left,
        # target met, SoC unknown) per charger, and which chargers are in grace now.
        self._missed_dep_done: dict[str, float] = {}
        self._missed_dep_active: set[str] = set()
        self._missed_dep_paused: set[str] = set()
        # Blackout bookkeeping for the presence run (in-memory: a restart inside a
        # blackout falls back to "not seen", i.e. no grace). Per charger: the
        # (first, last) tick of the current run of HELD plug/home readings, and the
        # SoC at the last fresh plugged-at-home reading.
        self._presence_dark: dict[str, tuple[float, float]] = {}
        self._present_soc: dict[str, float] = {}
        # Per charger: (since, last_seen) of the current CONTINUOUS plugged-at-home
        # observation run. Both this and _missed_dep_done are persisted with the holds,
        # so a restart neither re-arms an ended grace nor forgets a car that never left.
        self._present_run: dict[str, tuple[float, float]] = {}
        # ...and their copy on disk: without it an add-on restart during a blackout
        # of the car's entities reads "nothing to hold (never read) -> False", the car
        # drops out of the fleet, no start is ever commanded and so the wake button —
        # pressed only after a FAILED start — is never pressed (2026-09-28, 19 %).
        self._restore_holds()
        # When each charger's power sensor last REPORTED (last_reported), and its age
        # at the last tick — the engine's charge-failure notifier reads the latter so
        # it does not count zero-ticks from a sensor that has not spoken.
        self._power_report_ts: dict[str, float | None] = {}
        self.last_power_report_age_s: dict[str, float | None] = {}
        self._last_ts: dict[str, float] = {}
        self._last_switch: dict[str, bool] = {}
        # When the switch entity was first seen disagreeing with _last_switch (per charger).
        self._switch_disagree_since: dict[str, float] = {}
        self._last_stop_ts: dict[str, float] = {}  # min-OFF dwell anchors
        self._battery_tier_prev: bool = False  # battery-assist SoC hysteresis memory
        self._battery_reserve_prev: bool = False  # battery fill-deadline hysteresis memory
        # Fuse-guard state, also consumed by the engine's battery-charge cap.
        self.last_phase_currents_a: dict[str, float] = {}
        self.last_phase_ok_ts: float | None = None
        self.last_battery_w: float = 0.0
        self.last_grid_w: float = 0.0
        # Ampere increases the EV clamp granted THIS tick, per phase — the engine's
        # battery cap subtracts these so the two levers never double-spend the same
        # meter snapshot (review-caught).
        self.last_ev_alloc_a: dict[str, float] = {}
        self._core_skip_since: float | None = None
        self._price_fallback_warn_ts: float | None = None
        # S3 continuity hold: (held_w, until_ts) per charger. Kepler's 15-min replans
        # can flip equivalent-cost slot checkerboards; without a hold each flip would
        # stop/start the car (Tesla wakes, Easee relay churn). A started plan floor is
        # held for >= PLAN_HOLD_S even if the next replan drops the slot — bounded
        # cost (<= 30 min at the held level), and the soc-gate still ends it early.
        self._plan_hold: dict[str, tuple[float, float]] = {}
        # Effective guarantee floor per charger this tick (helper, else config).
        self._live_floor_soc: dict[str, float | None] = {}
        # Why each plan_floor charger did/didn't act this tick ('active' /
        # 'gated' / 'vacation' / 'idle') — read by the engine's EV-charge-failure
        # notifier so an intentionally soc-gated plan is never counted as failure.
        self.last_plan_note: dict[str, str] = {}
        # Actuation-failure backoff: (last_fail_ts, consecutive_failures) per charger.
        # A failed HA call (Tesla asleep => switch 500) must NOT retry every tick —
        # the failure doesn't update _last_switch, so without backoff the servo
        # re-sends up to 60 calls/h against an API with a documented rate-limit ban
        # history. Exponential: 120 s doubling to a 900 s ceiling; any SUCCESSFUL
        # actuation clears it.
        self._act_fail: dict[str, tuple[float, int]] = {}
        # Chargers already told "home charging beats supercharging is FALSE right
        # now" this plug-in session; cleared when the car unplugs/leaves.
        self._suc_notified: set[str] = set()
        # Chargers whose one-off departure entity holds a FUTURE timestamp as of
        # the latest read — the only state the supercharger alert may fire in.
        self._dep_future: set[str] = set()
        self._last_wake_ts: dict[str, float] = {}
        # When each car's SoC first went unreadable, and when a wake was last spent
        # on that (see _wake_blind_cars).
        self._blind_since: dict[str, float] = {}
        self._last_blind_wake_ts: dict[str, float] = {}
        # Frozen-snapshot wake: online state per charger this tick, and when it went offline.
        self._online: dict[str, bool | None] = {}
        self._offline_since: dict[str, float] = {}
        self._last_frozen_wake_ts: dict[str, float] = {}
        # When we last WROTE anything for a charger — a power reading older than
        # this cannot reflect the command (see trust_commanded_draw).
        self._last_cmd_ts: dict[str, float] = {}
        self._last_stop_verify_ts: dict[str, float] = {}
        # Epoch of the FIRST command of the current UNCONFIRMED episode — what the
        # commanded_draw_ttl_s bound is measured from. Deliberately not _last_cmd_ts,
        # which every write restamps and which would therefore let a servo that keeps
        # writing every tick extend the fiction indefinitely. Cleared on sensor
        # confirmation, on every stop, and on unplug/away.
        self._subst_since: dict[str, float] = {}
        self._subst_warned: set[str] = set()
        # Foreign-clamp latch: the device's current limit was found at or below the
        # charger's floor without Darkstar having put it there. While latched, Darkstar
        # yields the RAISE (it stops writing increases above the clamp) but keeps the
        # switch and keeps its right to REDUCE — yielding downward would be a safety
        # regression on a shared fuse. See _read_charger for the predicate.
        self._clamp_a: dict[str, float] = {}
        self._clamp_since: dict[str, float] = {}
        self._clamp_notified: set[str] = set()
        # EV-priority battery cap for the engine (see ev_priority_battery_cap_w).
        # None = do not touch the battery. Reset to None on every skipped or
        # fail-safe tick, so a stale cap can never outlive the tick that computed it.
        self.last_ev_priority_cap_w: float | None = None
        # charger id -> (epoch when this override was first seen, which one)
        self._override_since: dict[str, tuple[float, str]] = {}
        # charger id -> epoch of the last "release this selector to auto" attempt, so a
        # write that fails is retried on a slow cadence instead of latching the override.
        self._override_reset_ts: dict[str, float] = {}
        # The global shadow flag for the tick in progress, stashed by run() because the
        # read helpers below are called from _read_charger, which does not carry it.
        self._shadow_tick: bool = False

    def fuse_battery_cap_w(self, now_ts: float) -> float | None:
        """Battery charge-setpoint cap for the engine, or None when the guard is off.

        Fresh phase readings => iterative headroom cap (see fuse_battery_charge_cap_w).
        Stale/never-read => 0.0: no grid charging on blind sensors — the battery is the
        guard's only non-EV shed lever, so it must fail SAFE (PV falls through to
        export, which costs nothing; recovery is automatic when readings return).
        """
        if not self.cfg.fuse_guard_enabled:
            return None
        budget = self.cfg.fuse_limit_a - self.cfg.fuse_margin_a
        if (
            self.last_phase_ok_ts is None
            or (now_ts - self.last_phase_ok_ts) > self.cfg.fuse_stale_after_s
        ):
            return 0.0
        return fuse_battery_charge_cap_w(
            self.last_phase_currents_a,
            self.last_battery_w,
            budget,
            grid_w=self.last_grid_w,
            ev_alloc_a=self.last_ev_alloc_a,
        )

    def _update_ev_priority_cap(self, cap: float | None) -> None:
        """Store this tick's cap, with hysteresis against register churn.

        The dispatcher dedups battery writes by exact value only (no threshold on
        this register), so a cap that drifts by a few watts per tick would write the
        inverter every tick. It moves only when the change is at least
        ev_priority_cap_hysteresis_w — or when it appears or disappears, which must
        never be delayed: "disappear" is the release back to full charging.
        """
        prev = self.last_ev_priority_cap_w
        if cap is None or prev is None:
            self.last_ev_priority_cap_w = cap
            return
        if abs(cap - prev) >= self.cfg.policy.ev_priority_cap_hysteresis_w:
            self.last_ev_priority_cap_w = cap

    def ev_priority_battery_cap_w(self, now_ts: float) -> float | None:
        """Battery charge-setpoint cap so the cars get the surplus first, or None.

        None means "do not touch the battery" — the opposite fail-safe of
        fuse_battery_cap_w, on purpose: capping the home battery on a doubt is an
        energy loss, not a safety win. ``now_ts`` is accepted for signature parity
        with the fuse accessor; the value is always this tick's, never older, because
        every skipped tick resets it.
        """
        del now_ts
        return self.last_ev_priority_cap_w

    @property
    def fuse_budget_a(self) -> float | None:
        """Limit minus margin, or None when the guard is off. Shared with the water
        layer, which uses the same budget as its own shed trigger."""
        if not self.cfg.fuse_guard_enabled:
            return None
        return self.cfg.fuse_limit_a - self.cfg.fuse_margin_a

    def commanded_current_a(self, charger_id: str) -> float | None:
        """The amps we last commanded this charger, or None if we never have.

        Public so the fuse balancer can read the live setpoint without reaching
        into servo internals — one owner of "what did we actually command", the
        same reason read_phase_currents is shared rather than reimplemented.
        """
        return self._last_a.get(charger_id)

    async def read_phase_currents(
        self, ha: Any, now_ts: float
    ) -> dict[str, float] | None:
        """Public alias so the water layer can share ONE freshness policy with the
        EV clamp — two readers would eventually disagree about what 'stale' means."""
        return await self._read_phase_currents(ha, now_ts)

    async def _read_phase_currents(
        self, ha: Any, now_ts: float
    ) -> dict[str, float] | None:
        """Fresh per-phase |A| readings, or None if ANY phase is stale/unreadable.

        Freshness uses last_updated age (the sensors jitter at 10 s cadence, so a
        frozen last_updated IS staleness); unavailable/unknown/parse failure counts
        immediately. All-or-nothing: a partially blind guard budgets wrong phases.
        """
        out: dict[str, float] = {}
        for phase, entity in self.cfg.fuse_phase_entities.items():
            try:
                st = cast("dict[str, Any] | None", await ha.get_state(entity))
            except Exception:
                # A non-retryable read error (404 renamed entity — this site's
                # documented history — 401 rotated token, decode failure) is
                # BLINDNESS, not a reason to crash past the fail-safe.
                logger.exception("EV surplus: phase read failed for %s", entity)
                return None
            if not st:
                return None
            val = _f(st.get("state"))
            if val is None:
                return None
            lu = st.get("last_updated")
            if lu:
                try:
                    age = now_ts - datetime.fromisoformat(str(lu)).timestamp()
                except (ValueError, TypeError):
                    return None
                if age > self.cfg.fuse_stale_after_s:
                    return None
            out[phase] = abs(val)
        return out or None

    async def _failsafe_stop_all(
        self, ha: Any, now_ts: float, why: str, shadow: bool
    ) -> None:
        """Guard-blind => cars OFF. Stops need no sensors and bypass all pacing.

        ``shadow`` is the GLOBAL observe-only flag threaded from run() — an
        observe-only executor must not actuate live devices even to fail safe
        (review-caught: the hardcoded False here sent a real Easee stop in
        shadow mode). Per-charger shadow composes inside _actuate as before.
        """
        logger.warning("EV surplus FUSE FAIL-SAFE: %s — stopping all chargers", why)
        for ccfg in self.cfg.chargers:
            cmd = ChargerCommand(
                ccfg.id, switch_on=False,
                set_current_a=0.0 if ccfg.controllable else None,
                target_power_w=0.0, reason=f"off: fuse fail-safe ({why})",
                fuse_limited=True,
            )
            try:
                act = await self._actuate(ha, ccfg, cmd, now_ts, shadow)
            except Exception:
                logger.exception(
                    "EV surplus: fail-safe stop failed for %s — continuing", ccfg.id
                )
            else:
                # The intent/delivery gap matters MOST here. This path logs
                # "stopping all chargers" and then trusts _actuate silently — but a
                # stop no-ops whenever _last_switch already says False, which is
                # exactly the stale-intent state that let a foreign writer clamp the
                # Tesla unnoticed on 2026-08-31. A fail-safe that quietly sent
                # nothing must not read like one that stopped the car.
                if act.shadow:
                    logger.warning(
                        "EV surplus fail-safe: %s NOT stopped — shadow mode "
                        "(observe-only; no service call was made)", ccfg.id,
                    )
                elif act.switch_written is None and act.a_written is None:
                    logger.warning(
                        "EV surplus fail-safe: %s — NOTHING WAS SENT (%s). The servo "
                        "already believed this charger was off; if it is in fact "
                        "drawing, that belief is stale.",
                        ccfg.id, act.suppressed or "no write path",
                    )
                else:
                    logger.info(
                        "EV surplus fail-safe: %s stopped (switch=%s, a=%s)",
                        ccfg.id, act.switch_written, act.a_written,
                    )

    async def _read_f(self, ha: Any, entity: str | None, default: float | None = None) -> float | None:
        if not entity:
            return default
        v = _f(await ha.get_state_value(entity))
        return v if v is not None else default

    async def _read_power_with_ts(
        self, ha: Any, entity: str | None
    ) -> tuple[float | None, float | None, float | None]:
        """Read a power sensor plus TWO clocks (either None if unknown).

        They are different questions and the code depends on the difference:
        - ``power_ts`` (last_updated) — when the VALUE last changed. Proof the world
          moved. The self-start adoption above keys on this and must keep doing so.
        - ``report_ts`` (last_reported) — when the integration last SPOKE, whether or
          not the value moved. Proof the feed is alive. A polled sensor publishing a
          steady value advances only this one.

        Both fall back to the older field, so a client that supplies neither degrades to
        exactly the previous behaviour and report_ts is always >= power_ts.
        """
        if not entity:
            return None, None, None
        state = cast("dict[str, Any] | None", await ha.get_reported_state(entity))
        if not state:
            return None, None, None
        value = _f(state.get("state"))

        def _epoch(raw: Any) -> float | None:
            if not isinstance(raw, str):
                return None
            try:
                return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
            except ValueError:
                return None

        raw_ts = state.get("last_updated") or state.get("last_changed")
        raw_rep = state.get("last_reported") or raw_ts
        return value, _epoch(raw_ts), _epoch(raw_rep)

    async def _read_limit_with_ts(
        self, ha: Any, entity: str | None
    ) -> tuple[float | None, float | None]:
        """Read a charger's current-limit register plus its VALUE-CHANGE epoch.

        (None, None) for an absent entity, an unreadable state, or unknown/unavailable.
        None means NO INFORMATION and must never be coerced to 0.0 — a 0 would be read
        as "the device is at zero amps", which is the one value that can flip
        commanded_on and manufacture a stop.

        Uses last_updated, deliberately, not last_reported: the question here is "did the
        value move AFTER our write", which is what proves a readback reflects the world
        rather than our own pending command. (last_reported answers a different question
        — "is the feed alive" — and is what the substitution bound in _read_charger uses
        for diagnosis.)
        """
        if not entity:
            return None, None
        state = cast("dict[str, Any] | None", await ha.get_state(entity))
        if not state:
            return None, None
        raw_state = state.get("state")
        if isinstance(raw_state, str) and raw_state.lower() in ("unknown", "unavailable"):
            return None, None
        value = _f(raw_state)
        if value is None:
            return None, None
        raw_ts = state.get("last_updated") or state.get("last_changed")
        ts: float | None = None
        if isinstance(raw_ts, str):
            try:
                ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).timestamp()
            except ValueError:
                ts = None
        return value, ts

    async def _read_attr_f(
        self, ha: Any, entity: str | None, attr: str, default: float | None = None
    ) -> float | None:
        """Read a numeric attribute (e.g. an input_datetime's epoch 'timestamp')."""
        if not entity:
            return default
        state = cast("dict[str, Any] | None", await ha.get_state(entity))
        if not state:
            return default
        attrs = cast("dict[str, Any]", state.get("attributes") or {})
        v = _f(attrs.get(attr))
        return v if v is not None else default

    async def _read_on(
        self,
        ha: Any,
        entity: str | None,
        states: tuple[str, ...],
        default: bool,
        unreadable_default: bool | None = None,
    ) -> bool:
        """``default`` applies when NO entity is configured (intentional, e.g. a
        sensorless "assume plugged" setup). ``unreadable_default`` applies when a
        CONFIGURED entity cannot be read at all (integration deleted + HA restart
        returns None) — the phantom-car fix passes False there so a vanished
        charger never looks plugged-in/home. None => same as ``default``."""
        if not entity:
            return default
        v = await ha.get_state_value(entity)
        if v is None:
            resolved = default if unreadable_default is None else unreadable_default
            if resolved != default:
                logger.warning("EV surplus: %s configured but unreadable -> %s", entity, resolved)
            return resolved
        return str(v).lower() in {s.lower() for s in states}

    async def _press_wake(self, ha: Any, c: EVSurplusChargerCfg) -> None:
        """Press the car's wake button, then make the integration read the car at once.

        2026-11-16: a press at 21:29 woke the Tesla (the call returned after 15 s), but
        the car was asleep again when Tesla Fleet polled at 21:38, so Darkstar went on
        seeing the stale snapshot. A press followed by homeassistant.update_entity at
        21:40 read it awake, home, plugged in, at 11 %. A wake that nobody reads in the
        few minutes the car stays up is wasted — that is why the overnight presses of
        2026-11-15/16 never corrected the "away, 23 %" picture.

        One press, no retries, with a deadline long enough for the wake to finish.
        Raises if the press fails, so callers keep their own logging. The refresh is
        best effort: it targets one of the car's polled entities, which refreshes the
        whole vehicle coordinator.
        """
        await ha.call_service(
            "button", "press", c.wake_entity,
            max_retries=0, timeout=_WAKE_PRESS_TIMEOUT_S,
        )
        refresh = c.online_entity or c.soc_entity or c.home_entity
        if refresh is None:
            return
        try:
            await ha.call_service(
                "homeassistant", "update_entity", refresh, max_retries=0
            )
        except Exception as exc:
            logger.info(
                "EV surplus: refresh of %s after waking %s failed: %s", refresh, c.id, exc
            )

    async def _wake_frozen_cars(
        self, ha: Any, states: list[ChargerState], now_ts: float, shadow: bool
    ) -> None:
        """Wake a sleeping car whose last snapshot says away/unplugged before a deadline.

        2026-10-14: the Tesla's last poll was at 19:37, 2.8 km from home at 85 km/h. It
        parked, was plugged in, and slept at 19:47 before Tesla Fleet polled again. The
        integration then republished that snapshot every ten minutes — "away, no cable,
        21 %" — so the servo kept it out of the plan all night while the car stood in
        its cable at 19 % with a 07:30 deadline. The blind wake never fired: the SoC was
        readable, and it requires the car to look plugged in and at home.

        Rule: the online sensor has read offline for half an hour, the snapshot says
        away or unplugged, a deadline is inside twelve hours and the last known SoC is
        below its guarantee floor. Press wake, at most every two hours. A car that
        really is elsewhere wakes, reports where it is, and sleeps again — a few
        presses a night is the price of never missing the one night it is home.
        """
        by_id = {c.id: c for c in self.cfg.chargers}
        for st in states:
            c = by_id.get(st.id)
            if c is None or c.online_entity is None:
                continue
            if self._online.get(st.id) is not False:
                self._offline_since.pop(st.id, None)
                continue
            since = self._offline_since.setdefault(st.id, now_ts)
            if c.wake_entity is None or shadow or c.shadow:
                continue
            if st.plugged and st.at_home:
                continue  # the normal path starts it, and a failed start wakes it
            hours = st.deadline_hours
            if hours is None or hours <= 0.0 or hours > _BLIND_WAKE_WINDOW_H:
                continue
            soc, floor = st.soc_percent, st.floor_soc_percent
            if soc is None or floor is None or soc >= floor:
                continue
            if (now_ts - since) < _FROZEN_WAKE_AFTER_S:
                continue
            last = self._last_frozen_wake_ts.get(st.id, float("-inf"))
            if (now_ts - last) < _FROZEN_WAKE_COOLDOWN_S:
                continue
            if (now_ts - self._last_wake_ts.get(st.id, float("-inf"))) < 300.0:
                continue
            self._last_frozen_wake_ts[st.id] = now_ts
            self._last_wake_ts[st.id] = now_ts
            try:
                await self._press_wake(ha, c)
                logger.warning(
                    "EV surplus: %s asleep for %.0f min, last snapshot %s at %.0f %% "
                    "(floor %.0f %%) with a deadline in %.1f h — pressed %s to check",
                    st.id, (now_ts - since) / 60.0,
                    "away" if not st.at_home else "unplugged",
                    soc, floor, hours, c.wake_entity,
                )
            except Exception as e:
                logger.warning("EV surplus: wake press for sleeping %s failed: %s", st.id, e)

    async def _wake_blind_cars(
        self, ha: Any, states: list[ChargerState], now_ts: float, shadow: bool
    ) -> None:
        """Press the wake button of a car we cannot see, when a deadline is coming.

        2026-09-28: Home Assistant restarted at 21:04 with the Tesla asleep and at
        13 %, departure 07:30. Every entity read `unknown` and stayed that way; the
        only thing that would ever have woken the car was a start command failing at
        02:00. One wake press an hour into the blackout fills the entities in again,
        and everything downstream — the plan, the SoC gates, the holds on disk —
        works from a real reading instead of a remembered one.

        Deliberately narrow: a wake button must be configured, the car must be
        (held as) plugged in and at home, its SoC unreadable for an hour, and a
        deadline inside twelve. Vacation clears the deadline and so the wake too.
        """
        by_id = {c.id: c for c in self.cfg.chargers}
        for st in states:
            c = by_id.get(st.id)
            if c is None or c.soc_entity is None:
                continue
            # A remembered SoC keeps the floors armed but is still blindness: the
            # wake is what turns it back into a reading.
            if st.soc_percent is not None and st.id not in self._soc_held:
                self._blind_since.pop(st.id, None)
                continue
            since = self._blind_since.setdefault(st.id, now_ts)
            if c.wake_entity is None or shadow or c.shadow:
                continue
            if not st.plugged or not st.at_home:
                continue
            hours = st.deadline_hours
            if hours is None or hours <= 0.0 or hours > _BLIND_WAKE_WINDOW_H:
                continue
            if (now_ts - since) < _BLIND_WAKE_AFTER_S:
                continue
            last = self._last_blind_wake_ts.get(st.id, float("-inf"))
            if (now_ts - last) < _BLIND_WAKE_COOLDOWN_S:
                continue
            # Share the failed-start path's cooldown so the two never double-press.
            if (now_ts - self._last_wake_ts.get(st.id, float("-inf"))) < 300.0:
                continue
            self._last_blind_wake_ts[st.id] = now_ts
            self._last_wake_ts[st.id] = now_ts
            try:
                await self._press_wake(ha, c)
                logger.warning(
                    "EV surplus: %s has been unreadable for %.0f min with a deadline in "
                    "%.1f h — pressed %s to get a real reading",
                    st.id, (now_ts - since) / 60.0, hours, c.wake_entity,
                )
            except Exception as e:
                logger.warning(
                    "EV surplus: wake press for unreadable %s failed: %s", st.id, e
                )

    def _missed_departure_grace(
        self,
        cid: str,
        dep_ts: float,
        now_ts: float,
        present: bool,
        soc: float | None,
        trip_floor: float | None,
        presence_fresh: bool = True,
    ) -> bool:
        """True while a PAST one-off departure should still be charged for.

        Up to _MISSED_DEPARTURE_GRACE_S after the departure, only while the car has
        stayed plugged in at home since it passed (one unplugged/away tick ends it
        for good — the trip happened), and only while the SoC is known and below
        the trip floor (an unknown SoC pauses it). Reaching the floor — or coming
        within ``missed_departure_tolerance_percent`` of it — ends it too; a NEW
        departure timestamp starts fresh.

        ``presence_fresh`` is False when nobody observed the car this tick: the
        plug/home answer is a HELD last-good value (entity unreadable), or a long
        blackout just ended and there is no fresh SoC yet to judge it by (see
        ``_note_presence``). A held "plugged at home" is not an observation. An
        active grace rides through _MISSED_DEPARTURE_STALE_HOLD_S of that (a
        flapping sensor must not start/stop the charger); beyond it the grace is
        PAUSED — full power is not commanded at a car that may have left — but
        never ended by the blackout alone.

        The car must have been OBSERVED plugged in at home at the departure and
        continuously since (``_present_run``): a car that left at or after the
        departure and came back unseen (restart, stalled loop) did make its trip —
        arming then would force full power into the morning peak for nothing. The
        ended-marker is persisted, so a restart does not re-arm an ended grace.
        """
        missed_s = now_ts - dep_ts
        if missed_s < 0.0 or missed_s > _MISSED_DEPARTURE_GRACE_S:
            self._missed_dep_active.discard(cid)
            self._missed_dep_paused.discard(cid)
            if self._missed_dep_done.pop(cid, None) is not None:
                self._persist_holds(now_ts)
            return False
        if self._missed_dep_done.get(cid) == dep_ts:
            return False
        run = self._present_run.get(cid)
        if present and (
            run is None or run[0] > dep_ts + _MISSED_DEPARTURE_PRESENCE_SLACK_S
        ):
            # Plugged at home now, but not seen so since the departure: not missed.
            present = False
        if soc is None:
            # Unknown SoC: cannot tell met from unmet, and the floors are off anyway.
            # Not terminal — a returning reading resumes the (still bounded) grace.
            return False
        tolerance = max(0.0, self.cfg.missed_departure_tolerance_percent)
        met = trip_floor is None or soc >= trip_floor - tolerance
        if not presence_fresh and not met:
            # Nobody has seen the car this tick. Never terminal on its own: what
            # the blackout hid is judged by the first fresh reading after it.
            if (
                cid in self._missed_dep_active
                and cid not in self._missed_dep_paused
                and run is not None
                and 0.0 <= now_ts - run[1] <= _MISSED_DEPARTURE_STALE_HOLD_S
            ):
                return True
            if cid in self._missed_dep_active and cid not in self._missed_dep_paused:
                self._missed_dep_paused.add(cid)
                logger.info(
                    "EV surplus: %s missed-departure grace paused — plug/home not "
                    "observed for over %.0f s (a held reading is not an observation)",
                    cid, _MISSED_DEPARTURE_STALE_HOLD_S,
                )
            return False
        if not present or met:
            self._missed_dep_done[cid] = dep_ts
            self._persist_holds(now_ts)
            self._missed_dep_paused.discard(cid)
            if cid in self._missed_dep_active:
                self._missed_dep_active.discard(cid)
                logger.info("EV surplus: %s missed-departure grace ended", cid)
            return False
        if cid in self._missed_dep_paused:
            self._missed_dep_paused.discard(cid)
            logger.info("EV surplus: %s missed-departure grace resumed", cid)
        if cid not in self._missed_dep_active:
            # Once per grace episode (a pause/resume is the same episode).
            self._missed_dep_active.add(cid)
            logger.warning(
                "EV surplus: %s missed its one-off departure %.0f min ago at %.0f %% "
                "(< %.0f %%) and is still plugged in — charging for it as urgent for "
                "up to %.0f h after the departure",
                cid, missed_s / 60.0, soc, trip_floor, _MISSED_DEPARTURE_GRACE_S / 3600.0,
            )
        return True

    def _note_presence(
        self,
        cid: str,
        present: bool,
        now_ts: float,
        fresh: bool = True,
        soc: float | None = None,
        soc_fresh: bool = False,
    ) -> bool:
        """Track the continuous plugged-at-home run the missed-departure grace needs.

        Returns True when this tick is an OBSERVATION of the car the grace may act
        on. Only fresh readings count: a held last-good value (``fresh`` False)
        neither extends the run nor ends it.

        A gap longer than _PRESENCE_GAP_S normally restarts the run (restart,
        stalled loop: the car may have left and come back unseen). A gap the servo
        sat through with held readings — a blackout — is bridged instead when the
        first fresh reading after it is plugged + home and a FRESH SoC is not more
        than _PRESENCE_SOC_DROP_PCT below the SoC before it: a car that drove comes
        back lower. Until a fresh SoC is there to judge by, the tick stays
        unobserved (False) and the run is left alone.
        """
        run = self._present_run.get(cid)
        if not fresh:
            dark = self._presence_dark.get(cid)
            if dark is None or not 0.0 <= now_ts - dark[1] <= _PRESENCE_GAP_S:
                self._presence_dark[cid] = (now_ts, now_ts)
            else:
                self._presence_dark[cid] = (dark[0], now_ts)
            return False
        if not present:
            self._presence_dark.pop(cid, None)
            self._present_soc.pop(cid, None)
            if self._present_run.pop(cid, None) is not None:
                self._persist_holds(now_ts)
            return True
        if run is None or now_ts < run[1]:
            self._present_run[cid] = (now_ts, now_ts)
        elif now_ts - run[1] <= _PRESENCE_GAP_S:
            self._present_run[cid] = (run[0], now_ts)
        else:
            dark = self._presence_dark.get(cid)
            blackout = (
                dark is not None
                and dark[0] - run[1] <= _PRESENCE_GAP_S
                and 0.0 <= now_ts - dark[1] <= _PRESENCE_GAP_S
            )
            if blackout and dark is not None and not soc_fresh:
                # Back in sight, but no fresh SoC yet to tell "sat here" from
                # "drove and returned". Keep waiting; the grace stays paused.
                self._presence_dark[cid] = (dark[0], now_ts)
                return False
            before = self._present_soc.get(cid)
            if (
                blackout
                and before is not None
                and soc is not None
                and soc >= before - _PRESENCE_SOC_DROP_PCT
            ):
                logger.info(
                    "EV surplus: %s plug/home readable again after %.0f min — still "
                    "plugged in at home and SoC %.0f %% (was %.0f %%): presence "
                    "bridged across the blackout",
                    cid, (now_ts - run[1]) / 60.0, soc, before,
                )
                self._present_run[cid] = (run[0], now_ts)
            else:
                # Unobserved gap, or the SoC dropped: the car may have left and
                # come back.
                self._present_run[cid] = (now_ts, now_ts)
        self._presence_dark.pop(cid, None)
        if soc is not None:
            self._present_soc[cid] = soc
        else:
            self._present_soc.pop(cid, None)
        self._persist_holds(now_ts)
        return True

    def _clear_held_soc_roll(self, cid: str) -> None:
        self._held_soc_kwh.pop(cid, None)
        self._held_soc_draw_s.pop(cid, None)
        self._held_soc_tick_ts.pop(cid, None)
        self._hold_warned.discard(f"{cid}:soc_stale")

    def _roll_held_soc(
        self, c: EVSurplusChargerCfg, held: float, power_w: float, now_ts: float
    ) -> float | None:
        """Roll a HELD SoC forward by the energy delivered since the hold began.

        The hold exists because a parked car's SoC does not fall — but one that is
        CHARGING does rise, and a frozen value blinds both the deadline floor (keeps
        forcing toward a floor already met) and the target cap (never stops). Same
        integration as the FMB dead-reckoning: plug kWh x efficiency / usable
        capacity. Without a capacity there is nothing to integrate against, so the
        hold is trusted for at most _HELD_SOC_BLIND_DRAW_S of drawing, then dropped
        (None: no floor, no cap — the same as no SoC at all). A fresh reading always
        wins; this runs only while the reading is missing.
        """
        prev_ts = self._held_soc_tick_ts.get(c.id)
        self._held_soc_tick_ts[c.id] = now_ts
        if prev_ts is not None and power_w > _HELD_SOC_DRAW_MIN_W:
            # A gap longer than a few ticks (restart, stalled loop) is not credited:
            # under-counting keeps the deadline floor armed, over-counting would not.
            dt = min(max(0.0, now_ts - prev_ts), _HELD_SOC_MAX_DT_S)
            self._held_soc_kwh[c.id] = self._held_soc_kwh.get(c.id, 0.0) + power_w * dt / 3.6e6
            self._held_soc_draw_s[c.id] = self._held_soc_draw_s.get(c.id, 0.0) + dt
        kwh = self._held_soc_kwh.get(c.id, 0.0)
        if c.capacity_kwh > 0.0:
            gain = kwh * max(0.05, c.charge_efficiency) / c.capacity_kwh * 100.0
            return min(100.0, held + gain)
        if self._held_soc_draw_s.get(c.id, 0.0) > _HELD_SOC_BLIND_DRAW_S:
            if f"{c.id}:soc_stale" not in self._hold_warned:
                self._hold_warned.add(f"{c.id}:soc_stale")
                logger.warning(
                    "EV surplus: %s held SoC %.0f %% is stale — the car has been "
                    "charging on it for %.0f min with no capacity_kwh to roll it "
                    "forward; treating SoC as unknown",
                    c.id, held, self._held_soc_draw_s[c.id] / 60.0,
                )
            return None
        return held

    def _restore_holds(self) -> None:
        """Refill the plug/home holds from disk (a no-op while the store is off)."""
        from backend.core import ev_hold_store

        persisted = ev_hold_store.load(_HOLD_NAMESPACE)
        restored = 0
        for kind, memory in (("plug", self._last_good_plug), ("home", self._last_good_home)):
            for key, (value, ts) in persisted.get(kind, {}).items():
                if isinstance(value, bool):
                    memory[key] = (value, ts)
                    restored += 1
        for key, (value, ts) in persisted.get("soc", {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                self._last_good_soc[key] = (float(value), ts)
                restored += 1
        # Missed-departure state: the ended-grace marker (value = departure ts) and
        # the plugged-at-home run (value = since, ts = last seen).
        for key, (value, _ts) in persisted.get("missed_dep_done", {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                self._missed_dep_done[key] = float(value)
        for key, (value, ts) in persisted.get("present_run", {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                self._present_run[key] = (float(value), ts)
        if restored:
            logger.info(
                "EV surplus: restored %d last-good plug/home/SoC reading(s) from disk", restored
            )

    def _persist_holds(self, now_ts: float) -> None:
        from backend.core import ev_hold_store

        if not ev_hold_store.is_enabled():
            return
        ev_hold_store.save(
            _HOLD_NAMESPACE,
            {
                "plug": cast("dict[str, tuple[Any, float]]", dict(self._last_good_plug)),
                "home": cast("dict[str, tuple[Any, float]]", dict(self._last_good_home)),
                "soc": cast("dict[str, tuple[Any, float]]", dict(self._last_good_soc)),
                "missed_dep_done": {
                    k: (dep, now_ts) for k, dep in self._missed_dep_done.items()
                },
                "present_run": {
                    k: (since, seen) for k, (since, seen) in self._present_run.items()
                },
            },
            now_ts,
        )

    async def _read_on_held(
        self,
        ha: Any,
        entity: str | None,
        states: tuple[str, ...],
        default: bool,
        *,
        key: str,
        memory: dict[str, tuple[bool, float]],
        now_ts: float,
        what: str,
    ) -> bool:
        """``_read_on`` with a last-good hold for an UNREADABLE configured entity.

        Unreadable means the entity is missing or reports unknown/unavailable. The
        last readable answer is held for _EV_READ_HOLD_S — whichever it was, so a car
        last seen unplugged/away is not invented into the fleet either. With nothing
        to hold, False (the phantom-car direction), loudly.
        """
        if not entity:
            return default
        v = await ha.get_state_value(entity)
        if v is not None and str(v).strip().lower() not in _UNREADABLE:
            val = str(v).lower() in {x.lower() for x in states}
            memory[key] = (val, now_ts)
            self._hold_warned.discard(f"{key}:{what}")
            self._persist_holds(now_ts)
            return val
        held = memory.get(key)
        age = None if held is None else now_ts - held[1]
        if held is not None and age is not None and age <= _EV_READ_HOLD_S:
            if f"{key}:{what}" not in self._hold_warned:
                self._hold_warned.add(f"{key}:{what}")
                logger.warning(
                    "EV surplus: %s %s unreadable (%r) — holding last good %s "
                    "(%.0f min old, hold expires at %.0f min)",
                    key, entity, v, held[0], age / 60.0, _EV_READ_HOLD_S / 60.0,
                )
            return held[0]
        logger.warning(
            "EV surplus: %s %s unreadable (%r) and nothing to hold (%s) -> False",
            key, entity, v, "never read" if age is None else f"{age / 60.0:.0f} min old",
        )
        return False

    async def _read_override(self, ha: Any, c: EVSurplusChargerCfg, now_ts: float) -> str:
        """This charger's manual override, with auto-expiry.

        Same semantics as engine._heater_override: the clock starts when the
        selection is first SEEN, not when the helper changed — the executor may
        have been down. Anything unreadable or unrecognised degrades to auto,
        never to a stuck force. timeout 0 = never expires (explicit choice).
        """
        if not c.override_entity:
            return "auto"
        v = await ha.get_state_value(c.override_entity)
        val = str(v).lower() if v else "auto"
        if val not in ("auto", "force_on", "force_off"):
            val = "auto"

        timeout_min = float(c.override_timeout_minutes or 0.0)
        if val == "auto":
            self._override_since.pop(c.id, None)
            return "auto"
        if timeout_min <= 0:
            return val

        since, seen = self._override_since.get(c.id, (now_ts, val))
        if seen != val:
            since = now_ts
        self._override_since[c.id] = (since, val)
        if (now_ts - since) >= timeout_min * 60.0:
            await self._release_expired_override(
                ha, c.override_entity, c.id, val, timeout_min, now_ts,
                shadow=self._shadow_tick or c.shadow,
            )
            return "auto"
        return val

    async def _release_expired_override(
        self,
        ha: Any,
        entity: str,
        load_id: str,
        val: str,
        timeout_min: float,
        now_ts: float,
        *,
        shadow: bool,
    ) -> None:
        """Write the selector back to auto when its override has expired.

        The expiry itself has always worked — it just never reached the HELPER. Darkstar
        returned "auto" internally and left input_select showing force_on, so the UI said
        one thing and the system did another, with nothing to tell them apart but a log
        line repeating every 60 s forever. Live on 2026-09-05: easee_fmb had read
        force_on since 2026-09-04 03:33 and logged "expired after 180 min" on every tick.

        Worse than cosmetic, because the clock is in-memory and starts when the value is
        first SEEN: every add-on restart restarts it. Restart more often than the timeout
        and a forgotten force_on never expires at all — while the log insists it is
        counting.

        Retried on a slow cadence rather than sent once. A write that silently failed
        would otherwise leave the override latched for good, which is the failure this
        exists to prevent. Success needs no bookkeeping: the next read sees "auto" and
        clears the clock through the ordinary path.
        """
        last = self._override_reset_ts.get(load_id, 0.0)
        if now_ts - last < _OVERRIDE_RESET_RETRY_S:
            return
        self._override_reset_ts[load_id] = now_ts
        logger.info(
            "EV override %s: %s expired after %.0f min — releasing %s back to auto",
            load_id, val, timeout_min, entity,
        )
        if shadow:
            return
        try:
            await ha.set_select_option(entity, "auto")
        except Exception as exc:
            logger.warning(
                "EV override %s: could not release %s to auto (%s) — will retry",
                load_id, entity, exc,
            )

    async def _read_priority_order(self, ha: Any) -> list[str] | None:
        """Resolve the manual priority selector to a charger ordering, else None.

        None (no entity, unreadable, or an option without a priority_orders mapping —
        including "auto") => configured per-charger priorities. Unknown options degrade
        safely the same way, so a renamed/removed helper can never strand the fleet.
        """
        if not self.cfg.priority_entity or not self.cfg.priority_orders:
            return None
        v = await ha.get_state_value(self.cfg.priority_entity)
        if not v:
            return None
        return self.cfg.priority_orders.get(str(v).lower())

    async def _read_charger(
        self, ha: Any, c: EVSurplusChargerCfg, now_ts: float, vacation: bool
    ) -> ChargerState:
        """Read one charger's live state (its entity reads run concurrently)."""
        # gather over mixed return types collapses to a union list; narrow each back explicitly.
        res = await asyncio.gather(
            self._read_power_with_ts(ha, c.power_entity),
            self._read_on_held(
                ha, c.plug_entity, ("on", "true", "plugged", "connected"), True,
                key=c.id, memory=self._last_good_plug, now_ts=now_ts, what="plug",
            ),
            self._read_on_held(
                ha, c.home_entity, c.home_states, True,
                key=c.id, memory=self._last_good_home, now_ts=now_ts, what="home",
            ),
            self._read_override(ha, c, now_ts),
            self._read_f(ha, c.soc_entity, None),
            self._read_f(ha, c.target_soc_entity, None),
            self._read_attr_f(ha, c.departure_entity, "timestamp", None),
            self._read_f(ha, c.departure_target_entity, None),
            # Appended LAST so every existing res[N] index keeps its meaning.
            self._read_limit_with_ts(ha, c.readback_entity),
            self._read_f(ha, c.floor_soc_entity, None),
            self._read_on(ha, c.online_entity, ("on", "online", "true"), True),
        )
        power, power_ts, report_ts = cast(
            "tuple[float | None, float | None, float | None]", res[0]
        )
        dev_a, dev_ts = cast("tuple[float | None, float | None]", res[8])
        self._power_report_ts[c.id] = report_ts
        self.last_power_report_age_s[c.id] = None if report_ts is None else now_ts - report_ts
        if power is None:
            power = 0.0
        plugged = bool(res[1])
        at_home = bool(res[2])
        if not plugged or not at_home:
            # A car that left takes its failure history with it. The backoff ledger
            # is about THIS car's API right now; carried across a departure it met
            # the returning car with "fail #3, 480 s" (2026-08-23 17:29) for two
            # failures from a visit three hours earlier — eight idle minutes with
            # sun to spare. Same for the wake cooldown.
            if c.id in self._act_fail or c.id in self._last_wake_ts:
                logger.debug("EV surplus: %s away — clearing failure backoff", c.id)
            self._act_fail.pop(c.id, None)
            self._last_wake_ts.pop(c.id, None)
            # A departure also ends any substitution episode — the returning car must
            # not inherit a ttl that started before it left.
            self._subst_since.pop(c.id, None)
            self._subst_warned.discard(c.id)
            # ...and any foreign-clamp yield, with the authorship record that feeds its
            # discriminator. The clamp is a fact about this session at this charge
            # point; a car that left and came back gets a clean slate. Keeping a stale
            # written value re-latched the clamp on the very next read.
            self._clamp_a.pop(c.id, None)
            self._written_a.pop(c.id, None)
            self._clamp_since.pop(c.id, None)
            self._clamp_notified.discard(c.id)
            self._suc_notified.discard(c.id)
        override = str(res[3])
        soc = cast("float | None", res[4])
        if c.soc_entity is not None:
            if soc is not None:
                # Whole percent: the store rewrites the file on every value change.
                stored = float(round(soc))
                if self._last_good_soc.get(c.id, (None, 0.0))[0] != stored:
                    self._last_good_soc[c.id] = (stored, now_ts)
                    self._persist_holds(now_ts)
                else:
                    self._last_good_soc[c.id] = (stored, now_ts)
                if c.id in self._soc_held:
                    self._soc_held.discard(c.id)
                    logger.info("EV surplus: %s SoC readable again (%.0f %%)", c.id, soc)
                self._clear_held_soc_roll(c.id)
            else:
                held_soc = self._last_good_soc.get(c.id)
                if held_soc is not None and (now_ts - held_soc[1]) <= _EV_READ_HOLD_S:
                    soc = held_soc[0]
                    if c.id not in self._soc_held:
                        self._soc_held.add(c.id)
                        logger.warning(
                            "EV surplus: %s SoC unreadable — using the last reading "
                            "(%.0f %%, %.0f min old) so its charge floors stay armed",
                            c.id, soc, (now_ts - held_soc[1]) / 60.0,
                        )
                    soc = self._roll_held_soc(c, soc, power, now_ts)
                else:
                    self._clear_held_soc_roll(c.id)
        target = cast("float | None", res[5])
        if target is None:
            target = c.target_soc  # config-constant cap when no entity is wired/readable
        dep_ts = cast("float | None", res[6])
        dep_target = cast("float | None", res[7])
        # Effective deadline = earliest of the one-off departure entity (if in the future)
        # and the recurring weekday deadline. The entity is a per-trip override that can rot
        # (a past date is simply inert); the recurrence never does.
        candidates: list[float] = []
        if dep_ts is not None and dep_ts > now_ts:
            candidates.append(dep_ts)
        rec_ts = next_recurring_deadline_ts(
            c.recurring_deadline_days, c.recurring_deadline_time, now_ts, self.cfg.timezone
        )
        if rec_ts is not None:
            candidates.append(rec_ts)
        # Two guarantee candidates can coexist: the weekday recurrence toward the
        # low floor_soc, and a user-set ONE-OFF departure toward its trip target
        # ("charged for the trip" — live 2026-08-27: departure 07:25 set at 22:53,
        # car stopped at 41% because the floor was 40). The binding one is whichever
        # DEMANDS MORE POWER from now (gap/hours) — not whichever comes first: a
        # departure five minutes AFTER the recurrence, or on Friday with daily
        # recurrences in between, must still be charged for, and review round one
        # proved a min-race silently reproduced the incident in exactly those
        # shapes. The recurrence never charges toward the trip target (that
        # distinction is the old charge-to-90-every-night bugfix, preserved).
        self._online[c.id] = None if c.online_entity is None else bool(res[10])
        base_floor = live_floor_soc(c.floor_soc, cast("float | None", res[9]))
        self._live_floor_soc[c.id] = base_floor
        floor_soc = base_floor
        deadline_hours: float | None = None
        pairs: list[tuple[float, float | None]] = []  # (hours, floor_for_that_deadline)
        if rec_ts is not None:
            pairs.append(((rec_ts - now_ts) / 3600.0, base_floor))
        dep_future = dep_ts is not None and dep_ts > now_ts
        # Trip target precedence: explicit departure_target_entity if wired,
        # else the CAR'S OWN charge limit (target_soc_entity — owner decision
        # 2026-08-27: "we already have number.my_tesla_charge_limit"),
        # else the low floor.
        trip_target = dep_target if dep_target is not None and dep_target > 0.0 else target
        one_off_floor = (
            trip_target
            if trip_target is not None
            and trip_target > 0.0
            and (base_floor is None or trip_target > base_floor)
            else base_floor
        )
        # Fresh = both configured presence entities answered THIS tick (a hold stamps
        # its memory only on a readable answer). An unconfigured entity has nothing
        # to be stale about.
        presence_fresh = all(
            not ent or mem.get(c.id, (False, -1.0))[1] == now_ts
            for ent, mem in (
                (c.plug_entity, self._last_good_plug),
                (c.home_entity, self._last_good_home),
            )
        )
        presence_fresh = self._note_presence(
            c.id, plugged and at_home, now_ts, presence_fresh,
            soc, soc is not None and c.id not in self._soc_held,
        )
        if dep_future and dep_ts is not None:
            pairs.append(((dep_ts - now_ts) / 3600.0, one_off_floor))
        elif dep_ts is not None and self._missed_departure_grace(
            c.id, dep_ts, now_ts, plugged and at_home, soc, one_off_floor, presence_fresh
        ):
            # MISSED one-off departure (charger/cloud outage): the car was seen
            # plugged in at home when the departure passed, is still here and still
            # short of its trip target, so the trip has not happened yet. Keep pursuing it as URGENT for a
            # bounded grace window instead of silently dropping it the minute the
            # timestamp passes (upstream 5440027b, the 2026-09-24 go-e incident).
            # Recurring deadlines are untouched: they roll to the next occurrence.
            pairs.append((_MISSED_DEPARTURE_URGENT_H, one_off_floor))
        if pairs:
            if soc is not None and len(pairs) > 1:
                # Binding = largest required charge rate (SoC-points per hour).
                def _rate(p: tuple[float, float | None]) -> float:
                    hours, fl = p
                    if fl is None or hours <= 0.0:
                        return 0.0
                    return max(0.0, fl - soc) / hours

                deadline_hours, floor_soc = max(pairs, key=_rate)
            else:
                # Unknown SoC or a single candidate: earliest deadline, its floor.
                deadline_hours, floor_soc = min(pairs, key=lambda p: p[0])
        # Vacation = solar-only for EVERY charger: clear any deadline unconditionally so no
        # car is grid-forced while the household is away (a weekday recurrence would otherwise
        # keep force-charging the commuter car all vacation). The target override additionally
        # applies only where a vacation_target_soc is configured (e.g. FMB -> 15%);
        # ``soc`` / ``target`` of None disable the cap and deadline floor entirely.
        if vacation:
            deadline_hours = None
            if c.vacation_target_soc is not None:
                target = c.vacation_target_soc
        # --- Device readback: reconcile DOWNWARD, and detect a foreign clamp. ---
        #
        # Darkstar writes the current limit but has never read it back, so _last_a has
        # been what it INTENDED, not what the device holds. Two gates make the readback
        # safe to believe, and both are load-bearing:
        #
        # FRESHNESS. Only a reading whose value moved AFTER our last write proves the
        # world responded rather than echoing our pending command; the Easee answers its
        # own write within ~2 s, so an ungated readback would race it.
        #
        # KEY. Never create the _last_a key from a readback. This entity is a LIMIT
        # REGISTER, not a charging indicator: number.my_tesla_charge_current reads 16
        # right now with the cable unplugged and the switch off. Creating the key would
        # hand commanded_on below a definite value on a process that has never actuated,
        # and _last_switch would still be absent — and the stop gate treats an absent
        # key as "changed" (None != False), so that is the one path by which a readback
        # could fire a real turn_off.
        #
        # DIRECTION. Sync only downward, and never write a value <= 0. commanded_on is
        # exactly `_last_a > 0.0`, so a zero readback is the single value that could flip
        # it and manufacture a stop. Raising _last_a from a readback is refused too: it
        # feeds the fuse clamp as ChargerState.commanded_current_a, where T3 established
        # that the own-draw term must never OVER-state. Downward-only keeps that
        # invariant by construction.
        dev_fresh = (
            dev_a is not None
            and dev_ts is not None
            and dev_ts > self._last_cmd_ts.get(c.id, float("-inf"))
        )
        if dev_fresh and dev_a is not None and c.id in self._last_a:
            # The discriminator compares against what we WROTE, never against _last_a.
            # _last_a is intent-plus-reconciliation, and two of its writers manufacture
            # values we never commanded: the downward readback sync, and the
            # reality-adoption path below, which divides a power reading by
            # phases*voltage. On 2026-09-12 that second one read 4000 W off a Tesla that
            # had started itself and produced a 5.8 A comparand against a 5 A floor —
            # a value no command could ever hold, since 5 A IS the floor. It cleared
            # the `> min_current_a` term by 0.8 A and latched the clamp onto
            # Darkstar's own leftover 5 A from the previous afternoon. Absent from
            # _written_a (never actuated this process) means no proof, no detection.
            written_a = self._written_a.get(c.id)
            # A foreign clamp: the device sits at or below this charger's floor without
            # Darkstar having put it there. The `written_a > c.min_current_a` term is the
            # discriminating half and cannot be dropped — Darkstar commands its own
            # min_current_a routinely (42 times on 2026-08-31 for the Tesla, whose floor
            # IS 5 A), so the value alone cannot tell the two apart. `<=` cannot be
            # weakened to `<` either, or the rule misses its actual adversary, which
            # writes exactly the floor.
            #
            # Reading it off _written_a also makes the ECHO case impossible by
            # construction, with no second guard to keep in sync: if the device holds
            # exactly what we wrote, then `dev_a <= floor` forces `written_a <= floor`,
            # and the first term fails. That matters because a freshness stamp is NOT
            # proof the world moved — an `unavailable -> 5` bounce at 02:39 (the Tesla
            # integration reconnecting) republishes a day-old value with a brand-new
            # last_updated, which is how the 2026-09-12 episode got past the gate.
            if written_a is not None and written_a > c.min_current_a >= dev_a:
                if c.id not in self._clamp_a:
                    self._clamp_since[c.id] = now_ts
                self._clamp_a[c.id] = dev_a
            elif dev_a > c.min_current_a:
                # The clamp lifted. Resume normal control.
                if self._clamp_a.pop(c.id, None) is not None:
                    self._clamp_since.pop(c.id, None)
                    self._clamp_notified.discard(c.id)
                    logger.info(
                        "EV surplus: %s foreign clamp released — device now at %.1f A",
                        c.id, dev_a,
                    )
            # Downward reconciliation stays anchored on _last_a: its job is to pull
            # INTENT down to what the device holds, which is a different question from
            # who authored that value.
            if 0.0 < dev_a < self._last_a[c.id]:
                self._last_a[c.id] = dev_a

        # STALE-CLAMP EXPIRY (see _CLAMP_STALE_AFTER_S). Deliberately outside the
        # dev_fresh gate: the stuck case IS a register that never moves again, so its
        # last_updated stays frozen and no fresh reading ever arrives to release it.
        clamped_since = self._clamp_since.get(c.id)
        if (
            clamped_since is not None
            and c.id in self._clamp_a
            and (now_ts - clamped_since) > _CLAMP_STALE_AFTER_S
        ):
            expired_a = self._clamp_a.pop(c.id)
            self._clamp_since.pop(c.id, None)
            self._clamp_notified.discard(c.id)
            logger.warning(
                "EV surplus: %s foreign clamp at %.1f A expired after %.0f min — "
                "resuming normal control; a clamp that is still live will re-latch on "
                "its next write",
                c.id, expired_a, (now_ts - clamped_since) / 60.0,
            )

        # Commanded state: _last_a is authoritative for controllable chargers (every
        # actuated stop zeroes it — see _actuate), the switch memory for binary ones.
        # None (never actuated this process) => the pure layer infers from power.
        commanded_on: bool | None = None
        if c.id in self._last_a:
            commanded_on = self._last_a[c.id] > 0.0
        elif c.id in self._last_switch:
            commanded_on = self._last_switch[c.id]
        # REALITY OVER MEMORY (2026-08-23). A Tesla plugged in at 13:46 and started
        # ITSELF at 11 kW. The servo's memory said OFF (it had switched the car off at
        # 11:46), and _is_on prefers the commanded state — so the pure layer modelled
        # an 11 kW load as "off", decided to START it, and switch.turn_on on an
        # already-charging car failed with HTTP 500, four times, into backoff. In its
        # model there was never a running car to REDUCE, so the reduce headroom (-6 kW)
        # demanded was never sent: 42 minutes of 7 kW out of the home battery and
        # 4 kW of import straight into the car. A clear measured draw against a
        # remembered OFF means the world moved without us: adopt it, and sync the
        # amp memory so the next command is a reduction from what it draws, not a
        # start. The opposite lag (we commanded ON, the sensor still reads 0) is the
        # trust_commanded_draw case below and stays as it is.
        # Only on a reading PROVABLY newer than our last command: a sensor still
        # showing the old draw from before our stop is lag (the trust_commanded_draw
        # case), not a car that started itself. No timestamp = no proof = no
        # adoption; the live client always supplies last_updated, the bare test
        # fakes deliberately do not.
        _cmd_ts = self._last_cmd_ts.get(c.id)
        _reading_fresh = power_ts is not None and (_cmd_ts is None or power_ts > _cmd_ts)
        if (
            commanded_on is False
            and _reading_fresh
            and power is not None
            and power > max(500.0, 0.5 * c.min_current_a * c.phases * c.voltage_v)
        ):
            logger.info(
                "EV surplus: %s is drawing %.0f W while remembered OFF — adopting "
                "reality (it started itself)",
                c.id, power,
            )
            commanded_on = True
            if c.id in self._last_a:
                self._last_a[c.id] = power / (c.phases * c.voltage_v)
            self._last_switch[c.id] = True
        # Close the loop on our own actuation. The control law is
        # "target = measured draw + headroom", so a car that has just eaten the export
        # while its power sensor still reads 0 is indistinguishable from a cloud — and
        # the servo switches off the very load it created (observed live 2026-08-15:
        # commanded 8 A at 12:07:04, grid went -5.4 kW -> -0.15 kW, charger power stayed
        # 0.0, switched off at 12:08:05, then locked out by min_off_s for 15 min).
        # Substitute the commanded draw ONLY while the reading provably predates our
        # write — AND for at most commanded_draw_ttl_s.
        #
        # The bound is not belt-and-braces; without it the substitution can never end.
        # These sensors poll and write on CHANGE, so when the car declines the value
        # does not move, last_updated never advances past our write, and the fiction
        # stands forever. Verified on sensor.my_tesla_charger_power: 0.0 held with a
        # frozen last_updated for 3.6 h while the integration reported every 600 s.
        #
        # Report freshness is deliberately NOT the exit condition. A report proves the
        # integration spoke; it does not prove the car answered our command. A refresh
        # requested right after our write can carry a sample taken before the car
        # ramped, and cancelling on that would re-open 2026-08-15 systematically rather
        # than occasionally. So the wall clock bounds it, and last_reported is used only
        # to DIAGNOSE the expiry in the log below.
        if c.trust_commanded_draw and c.id in self._last_a:
            cmd_ts = self._last_cmd_ts.get(c.id)
            if cmd_ts is not None and power_ts is not None and power_ts >= cmd_ts:
                # The sensor caught up: measurement wins, and the episode is over.
                self._subst_since.pop(c.id, None)
                self._subst_warned.discard(c.id)
            elif cmd_ts is not None and power_ts is not None and power_ts < cmd_ts:
                since = self._subst_since.setdefault(c.id, now_ts)
                elapsed = now_ts - since
                if elapsed <= c.commanded_draw_ttl_s:
                    power = self._last_a[c.id] * c.phases * c.voltage_v
                elif c.id not in self._subst_warned:
                    self._subst_warned.add(c.id)
                    _rep_age = None if report_ts is None else now_ts - report_ts
                    logger.warning(
                        "EV surplus: %s commanded-draw substitution EXPIRED after "
                        "%.0fs (ttl %.0fs) — commanded %.1f A, sensor still reads "
                        "%.0f W (value age %.0fs, report age %s). %s",
                        c.id, elapsed, c.commanded_draw_ttl_s, self._last_a[c.id],
                        power, now_ts - power_ts,
                        "unknown" if _rep_age is None else f"{_rep_age:.0f}s",
                        "Feed looks alive, so the car declined the command"
                        if _rep_age is not None and _rep_age <= c.commanded_draw_ttl_s
                        else "Feed looks DEAD — the integration has stopped reporting",
                    )

        # The supercharger alert is gated on THIS (owner directive: check only
        # the one-off departure entity; a historical timestamp disables the
        # alert entirely — routine weekday-recurrence forcing must never alert).
        if dep_future:
            self._dep_future.add(c.id)
        else:
            self._dep_future.discard(c.id)

        start_inhibited = (
            now_ts - self._last_stop_ts.get(c.id, float("-inf"))
        ) < c.min_off_s
        return ChargerState(
            id=c.id, plugged=plugged, at_home=at_home, enabled=True,
            current_power_w=power or 0.0, max_current_a=c.max_current_a,
            min_current_a=c.min_current_a, phases=c.phases, voltage_v=c.voltage_v,
            controllable=c.controllable, priority=c.priority, override=override,
            soc_percent=soc, target_soc_percent=target, floor_soc_percent=floor_soc,
            comfort_soc_percent=c.comfort_soc, phase_map=c.phase_map,
            capacity_kwh=c.capacity_kwh,
            deadline_hours=deadline_hours, charge_efficiency=c.charge_efficiency,
            commanded_on=commanded_on, start_inhibited=start_inhibited,
            # Lever position, for the fuse guard's LOWER-bound own-draw estimate only
            # (_fuse_own_draw_a takes a min with it). No shadow gate is needed while it
            # can only ever make the guard MORE restrictive; one becomes mandatory if a
            # hold-floor is ever built on it, since _last_a is written even in shadow.
            commanded_current_a=self._last_a.get(c.id),
        )

    async def run(
        self,
        ha: Any,
        now_ts: float,
        shadow: bool = False,
        plan_kw: dict[str, float] | None = None,
        plan_battery_charge_kw: float = 0.0,
        internal_spot_price_sek: float | None = None,
        current_import_price_sek: float | None = None,
        forward_prices: tuple[tuple[float, float, float], ...] | None = None,
    ) -> dict[str, Any]:
        """One control cycle. Returns a summary (for logging / UI).

        ``plan_kw`` is the executor's current-slot per-charger plan
        (SlotPlan.ev_charger_plans, kW) — the S3 bridge. Only chargers with
        plan_floor: true consume it, after the soc-gate and continuity hold.
        """
        cfg = self.cfg
        # Stash for the read helpers below — _read_charger does not carry the flag, and
        # releasing an expired override writes to a user-facing helper.
        self._shadow_tick = bool(shadow)
        if not cfg.enabled or not cfg.chargers:
            self.last_ev_priority_cap_w = None
            return {"enabled": False}

        # Read all sources AND all chargers concurrently. Serial awaits here meant ~14 HA
        # REST round-trips per tick (~5 s), which loaded the HA API and starved the in-process
        # web server (slow dashboard). asyncio.gather collapses that to ~one round-trip latency.
        src = await asyncio.gather(
            self._read_f(ha, cfg.pv_power_entity, 0.0),
            self._read_f(ha, cfg.grid_power_entity, None),
            self._read_f(ha, cfg.battery_power_entity, None),
            self._read_f(ha, cfg.battery_soc_entity, 0.0),
            self._read_f(ha, cfg.price_entity, None),
            self._read_f(ha, cfg.remaining_solar_entity, 0.0),
            self._read_on(ha, cfg.vacation_entity, ("on", "true"), False),
            self._read_priority_order(ha),
        )
        # The grid + battery meters ARE the control signal — computing with a fake 0
        # for either would command the cars blind (e.g. full-throttle into an outage).
        # Hold last commands and skip the tick instead. With the fuse guard armed the
        # hold is only allowed briefly: the grid meter and the phase sensors share one
        # Modbus integration and die TOGETHER, so a prolonged skip means the guard is
        # blind while the cars hold their last (up to 16 A) commands — after
        # stale_after_s of consecutive skips, stop the cars (fail safe).
        if src[1] is None or src[2] is None:
            logger.warning(
                "EV surplus: core sensors unreadable (grid=%s battery=%s) — skipping tick",
                src[1],
                src[2],
            )
            if self.cfg.fuse_guard_enabled:
                if self._core_skip_since is None:
                    self._core_skip_since = now_ts
                elif (now_ts - self._core_skip_since) > self.cfg.fuse_stale_after_s:
                    await self._failsafe_stop_all(ha, now_ts, "core sensors dark", shadow)
                    self.last_ev_priority_cap_w = None
                    return {"enabled": True, "fuse_failsafe": "core sensors dark"}
            self.last_ev_priority_cap_w = None
            return {"enabled": True, "skipped": "core sensors unreadable"}
        self._core_skip_since = None
        pv_w = cast("float | None", src[0]) or 0.0
        grid_w = cast("float", src[1])
        battery_w = cast("float", src[2])
        # Unknown home-battery SoC must DISABLE battery assist (0), never enable it (100).
        soc = cast("float", src[3]) if src[3] is not None else 0.0
        # Price source: Darkstar's own spot series first (direct Nordpool fetch with
        # cache + D+1 forecast fallback), price_entity only as a last resort. The HA
        # sensor chain served a stuck literal 0 during the 2026-08-24 outage — a value
        # the tiers cannot reject, since genuinely zero/negative spot is what
        # battery_assist exists FOR. 999.0 (fail-expensive) closes the paid tiers.
        if internal_spot_price_sek is not None:
            price = internal_spot_price_sek
            price_source = "internal"
            self._price_fallback_warn_ts = None
        else:
            # Fallback sensor values are only trusted when STRICTLY positive: the
            # dead-template signature (float(0) on 'unavailable') is indistinguishable
            # from genuine zero/negative spot, and internal-source loss correlates with
            # sensor-chain loss (both feed from Nordpool — the 2026-08-24 outage killed
            # both, and the stuck 0 would have opened cheap_grid at peak prices). Only
            # the internal series may authorize the negative-price tiers.
            sensor_price = cast("float | None", src[4])
            if sensor_price is not None and sensor_price > 0.0:
                price = sensor_price
                price_source = "entity"
            else:
                price = 999.0
                price_source = "default"
            # Warn on internal-source loss even with no fallback configured — a
            # silently closed paid tier (999) is itself worth surfacing.
            if (
                self._price_fallback_warn_ts is None
                or (now_ts - self._price_fallback_warn_ts) > 3600.0
            ):
                self._price_fallback_warn_ts = now_ts
                if price_source == "entity":
                    logger.warning(
                        "EV surplus: internal spot price unavailable — falling back to "
                        "price_entity %s (%.2f SEK/kWh). Sensor values cannot be "
                        "validity-checked; paid tiers trust this number.",
                        cfg.price_entity,
                        price,
                    )
                else:
                    logger.warning(
                        "EV surplus: internal spot price unavailable and no usable "
                        "price_entity fallback (%s) — paid tiers closed (999.0), "
                        "solar-only until a price source recovers.",
                        "unreadable or <= 0" if cfg.price_entity else "not configured",
                    )
        remaining_solar = cast("float | None", src[5]) or 0.0
        vacation = bool(src[6])
        priority_order = cast("list[str] | None", src[7])
        # Fuse guard: fresh per-phase currents, or the fail-safe. The readings also
        # feed the engine's battery-charge cap via last_phase_currents_a.
        phase_currents: dict[str, float] = {}
        if self.cfg.fuse_guard_enabled:
            read = await self._read_phase_currents(ha, now_ts)
            if read is None:
                if (
                    self.last_phase_ok_ts is None
                    or (now_ts - self.last_phase_ok_ts) > self.cfg.fuse_stale_after_s
                ):
                    await self._failsafe_stop_all(ha, now_ts, "phase sensors stale", shadow)
                    self.last_ev_priority_cap_w = None
                    return {"enabled": True, "fuse_failsafe": "phase sensors stale"}
                # Briefly stale: proceed with NO increases (pure clamp holds/reduces).
                phase_currents = {}
            else:
                phase_currents = read
                self.last_phase_currents_a = read
                self.last_phase_ok_ts = now_ts
        self.last_battery_w = battery_w
        self.last_grid_w = grid_w
        states: list[ChargerState] = list(
            await asyncio.gather(
                *(self._read_charger(ha, c, now_ts, vacation) for c in cfg.chargers)
            )
        )
        await self._wake_blind_cars(ha, states, now_ts, shadow)
        await self._wake_frozen_cars(ha, states, now_ts, shadow)
        # S3 plan floors: gate + continuity hold, then attach to the states.
        # Vacation gates the WHOLE attach (mirroring the unconditional deadline
        # clear): plan slots computed pre-vacation must not grid-force an away
        # household even for the ~15 min until the vacation-stripped replan.
        cfg_by_id_pre = {c.id: c for c in cfg.chargers}
        self.last_plan_note = {}
        for st in states:
            ccfg = cfg_by_id_pre.get(st.id)
            if ccfg is None or not ccfg.plan_floor:
                continue
            if vacation:
                self._plan_hold.pop(st.id, None)
                self.last_plan_note[st.id] = "vacation"
                continue
            raw_w = max(0.0, float((plan_kw or {}).get(st.id, 0.0)) * 1000.0)
            min_on_w = max(ccfg.min_current_a, cfg.policy.min_charge_current_a) \
                * ccfg.voltage_v * ccfg.phases
            # The gate follows the owner's minimum-level helper by the same rule the
            # planner moves its first band with, so both sides agree on the band.
            gate_soc = track_floor_band(
                ccfg.plan_gate_soc, ccfg.floor_soc, self._live_floor_soc.get(st.id)
            )
            gated = (
                gate_soc is None
                or st.soc_percent is None
                or st.soc_percent >= gate_soc
            )
            plan_w = 0.0 if (gated or raw_w < min_on_w) else raw_w
            if plan_w > 0.0:
                # Hold horizon = ONE replan period (~16 min): bridges kepler's
                # 15-min checkerboard flips, but bounds the tail after a GENUINE
                # block end to <= one slot (a rolling 30-min hold fired at every
                # nightly block end, buying energy kepler priced as not-worth-it
                # — review-caught, with the battery-discharge lockout on top).
                self._plan_hold[st.id] = (plan_w, now_ts + 960.0)
                self.last_plan_note[st.id] = "active"
            else:
                held = self._plan_hold.get(st.id)
                if held is not None and now_ts < held[1] and not gated:
                    plan_w = held[0]  # replan flip — hold the started floor
                    logger.info(
                        "EV surplus: plan-floor hold for %s (%.0f W, %.0f s left)",
                        st.id, plan_w, held[1] - now_ts,
                    )
                    self.last_plan_note[st.id] = "active"
                else:
                    if held is not None and now_ts >= held[1]:
                        del self._plan_hold[st.id]
                    # "gated" tells the engine the servo is skipping the slot ON
                    # PURPOSE and mutes the charge-failure alarm. Not knowing the
                    # SoC is not a purpose.
                    if gated and ccfg.plan_gate_soc is not None and st.soc_percent is None:
                        self.last_plan_note[st.id] = "soc_unknown"
                    else:
                        self.last_plan_note[st.id] = "gated" if gated else "idle"
            st.plan_floor_w = plan_w

        # Manual fleet priority: remap ChargerState.priority from the selected ordering.
        # Floors are untouched by design — in the pure sort, floor class + deadline urgency
        # rank BEFORE priority, so the selector only redistributes the surplus class.
        # Unlisted chargers keep their configured priority pushed behind every listed one.
        # An explicit order also DISABLES comfort-demotion: the owner's literal choice
        # beats the soft "yield above comfort" rule (auto keeps the smart ordering).
        if priority_order:
            rank = {cid: i for i, cid in enumerate(priority_order)}
            n = len(priority_order)
            for s in states:
                # max(0, ...) keeps the "unlisted goes behind every listed" invariant even
                # for a (legal) negative configured priority.
                s.priority = rank.get(s.id, n + max(0, s.priority))
                s.comfort_soc_percent = None

        inputs = EVSurplusInputs(
            pv_w=pv_w, grid_w=grid_w, battery_w=battery_w, battery_soc_percent=soc,
            import_price_sek=price, remaining_solar_kwh=remaining_solar,
            battery_tier_active_prev=self._battery_tier_prev,
            battery_reserve_active_prev=self._battery_reserve_prev,
            plan_battery_charge_w=max(0.0, plan_battery_charge_kw) * 1000.0,
            phase_currents_a=phase_currents, chargers=states,
            now_ts=now_ts, forward_prices=tuple(forward_prices or ()),
            manual_order=bool(priority_order),
        )
        tick = EVSurplusTick()
        commands = compute_ev_surplus(inputs, cfg.policy, tick_out=tick)

        # Supercharger-price alert (owner directive 2026-08-27): a deadline floor
        # grid-forcing a car AT HOME at an all-in import price above the pump
        # price means home charging is the expensive option — say so, once per
        # plug-in session, while it is still actionable. Review round one found
        # three holes, all closed here: (1) the comparison uses the FULL import
        # price (spot + VAT/fees), the same denomination as a supercharger's
        # posted price — raw spot under-alerted by the ~1.3-1.9 SEK/kWh the grid
        # adds; (2) an away car (plugged at a public charger — its plug sensor is
        # car-side) is skipped: it is not charging at home, and its dedup entry
        # is cleared every tick, which re-buzzed every cycle; (3) the alert
        # Foreign-clamp alarm — once per episode, and never in shadow (an observe-only
        # executor writes nothing, so a divergence there is expected, not news).
        if not shadow and cfg.notify_service:
            for _ccfg in cfg.chargers:
                _clamp = self._clamp_a.get(_ccfg.id)
                if _clamp is None or _ccfg.id in self._clamp_notified:
                    continue
                self._clamp_notified.add(_ccfg.id)
                logger.warning(
                    "EV surplus: %s FOREIGN CLAMP at %.1f A (floor %.1f) — yielding "
                    "raises; Darkstar keeps the switch and may still reduce",
                    _ccfg.id, _clamp, _ccfg.min_current_a,
                )
                try:
                    await ha.send_notification(
                        cfg.notify_service,
                        "Laddström klämd utifrån",
                        (
                            f"{_ccfg.id}: laddströmmen står på {_clamp:.0f} A, satt av "
                            f"något annat än Darkstar. Darkstar slåss inte emot — den "
                            f"höjer inte över {_clamp:.0f} A, men behåller strömbrytaren "
                            f"och kan fortfarande sänka om säkringen kräver det. "
                            f"Släpper automatiskt när gränsen höjs igen, vid urkoppling "
                            f"eller när laddningen stoppas."
                        ),
                        data={"tag": f"darkstar_evclamp_{_ccfg.id}"},
                    )
                except Exception as exc:
                    logger.warning("EV surplus: clamp notify failed: %s", exc)

        # requires the car to be COMMANDED ON this tick, so a force_off override
        # or a surplus-covered floor can no longer claim "grid-laddas nu".
        if (
            not shadow
            and cfg.supercharger_price_sek_per_kwh is not None
            and cfg.notify_service
            and current_import_price_sek is not None
            and current_import_price_sek > cfg.supercharger_price_sek_per_kwh
        ):
            _on_ids = {cmd.id for cmd in commands if cmd.switch_on}
            for st in states:
                if (
                    st.id in self._suc_notified
                    or st.id not in self._dep_future
                    or not st.plugged
                    or not st.at_home
                    or st.id not in _on_ids
                ):
                    continue
                if _deadline_required_w(st, cfg.policy, now_ts, inputs.forward_prices) <= 0.0:
                    continue
                self._suc_notified.add(st.id)
                try:
                    await ha.send_notification(
                        cfg.notify_service,
                        "Dyr hemmaladdning",
                        (
                            f"{st.id} grid-laddas hemma till "
                            f"{current_import_price_sek:.2f} kr/kWh (inkl. avgifter) "
                            f"för att hinna till avresan — över supercharger-nivån "
                            f"({cfg.supercharger_price_sek_per_kwh:.2f} kr/kWh). "
                            "Överväg att snabbladda på vägen i stället."
                        ),
                        data={"tag": f"darkstar_suc_{st.id}"},
                    )
                    logger.info(
                        "EV surplus: supercharger-price alert for %s at %.2f SEK/kWh",
                        st.id, current_import_price_sek,
                    )
                except Exception:
                    logger.exception("supercharger-price notification failed")
        self._update_ev_priority_cap(
            ev_priority_battery_cap_w(
                inputs, cfg.policy, tick, max(0.0, plan_battery_charge_kw) * 1000.0
            )
        )
        if cfg.fuse_guard_enabled:
            # Consume the planner's own ledger rather than re-deriving one from the
            # returned commands. This used to be a second, independent implementation
            # that recomputed granted = max(0, amps - current_power_w/(V*phases)) with
            # the RAW sensor, while the clamp inside compute_ev_surplus used its own
            # estimate. Fixing the estimate in only one of them would leave the EV clamp
            # and the battery cap disagreeing about how much of a single meter snapshot
            # had been spent — the exact double-spend the subtraction exists to prevent.
            self.last_ev_alloc_a = dict(tick.fuse_alloc_a)
        # Track the tier through the SAME helper the pure layer uses (hysteresis memory).
        self._battery_tier_prev = battery_tier_active(inputs, cfg.policy)
        reserve = battery_reserve_active(inputs, cfg.policy)
        if reserve != self._battery_reserve_prev:
            slack = battery_fill_slack_kwh(inputs, cfg.policy)
            logger.info(
                "EV surplus: battery fill-reserve %s (slack %s kWh, soc %.0f%%, "
                "remaining solar %.1f kWh)",
                "ENGAGED — battery claims its inflow" if reserve else "released — cars first",
                "n/a" if slack is None else f"{slack:.1f}",
                inputs.battery_soc_percent, inputs.remaining_solar_kwh,
            )
        self._battery_reserve_prev = reserve
        cfg_by_id = {c.id: c for c in cfg.chargers}

        applied: list[dict[str, Any]] = []
        for cmd in commands:
            ccfg = cfg_by_id.get(cmd.id)
            if ccfg is None:
                continue
            fail = self._act_fail.get(cmd.id)
            # Is this command PROTECTIVE — a stop, or a reduction below what the car
            # draws or was last told? Reducing is the safe direction, and the cost of
            # NOT reducing is real and immediate (the home battery or the grid feeds
            # the car meanwhile). Protective commands retry every tick; only starts
            # and increases earn the escalating backoff that spares a sleeping car.
            last_a = self._last_a.get(cmd.id)
            drawing_w = next((st.current_power_w for st in states if st.id == cmd.id), 0.0)
            protective = (not cmd.switch_on) or (
                cmd.set_current_a is not None
                and last_a is not None
                and cmd.set_current_a < last_a
            )
            # A charger with a wake button recovers on the NEXT tick after a wake
            # press (a Tesla wakes in ~20 s), so its first retry comes after one
            # tick instead of two. Chargers without one keep the 120 s base.
            start_backoff_base = 60.0 if ccfg.wake_entity is not None else 120.0
            if fail is not None:
                backoff_s = (
                    60.0 if protective
                    else min(900.0, start_backoff_base * (2.0 ** (fail[1] - 1)))
                )
                if (now_ts - fail[0]) < backoff_s:
                    continue  # in failure backoff — spare the (Tesla) API
            try:
                act = await self._actuate(ha, ccfg, cmd, now_ts, shadow, drawing_w=drawing_w)
            except Exception:
                # A rejected START may mean "already charging" (the vehicle API
                # answers 500 to charge_start on a charging car) rather than "asleep".
                # One fresh read tells them apart; a drawing car is adopted and the
                # failure is not counted, so no backoff and no false failure alarm.
                if cmd.switch_on and drawing_w < 100.0 and ccfg.power_entity:
                    fresh = await self._verify_drawing(ha, ccfg)
                    if fresh is not None and fresh >= 100.0:
                        self._adopt_on(ccfg, fresh, "HA rejected the start but the car is charging")
                        self._act_fail.pop(cmd.id, None)
                        continue
                # One charger's dead entity must not starve the others' actuation,
                # and a sleeping Tesla must not be hammered every tick.
                n = (fail[1] + 1) if fail is not None else 1
                self._act_fail[cmd.id] = (now_ts, n)
                # A sleeping car is the dominant failure cause (switch.turn_on ->
                # HTTP 500). Press its wake button once per WAKE_COOLDOWN_S so the
                # retry finds it awake. Wake when the command would CHANGE what the
                # car does: a start on a car not drawing, or a stop/reduce on a car
                # that IS drawing. The old rule skipped the wake on every failed
                # stop ("the car isn't drawing anyway") — false for a car that
                # started itself, which is exactly when a stop matters most.
                wants_change = (cmd.switch_on and drawing_w < 100.0) or (
                    protective and drawing_w >= 100.0
                )
                woke_car = False
                if ccfg.wake_entity and wants_change and not (shadow or ccfg.shadow):
                    last_wake = self._last_wake_ts.get(cmd.id, float("-inf"))
                    if (now_ts - last_wake) >= 300.0:
                        self._last_wake_ts[cmd.id] = now_ts
                        try:
                            await self._press_wake(ha, ccfg)
                            woke_car = True
                            logger.info(
                                "EV surplus: pressed wake button %s for %s",
                                ccfg.wake_entity, cmd.id,
                            )
                        except Exception:
                            logger.warning(
                                "EV surplus: wake press failed for %s", cmd.id
                            )
                # The reason is logged HERE because a failed command never reaches
                # the applied list — until now the servo's intent for a failing car
                # was invisible, which is what made this outage take an hour to read.
                next_backoff = (
                    60.0 if protective
                    else min(900.0, start_backoff_base * (2.0 ** (n - 1)))
                )
                if woke_car and n == 1:
                    # First failure on a wake-able car is the EXPECTED sleeping-car
                    # state, already remedied by the wake press — a single WARNING,
                    # not an ERROR with a traceback, three times a day.
                    logger.warning(
                        "EV surplus: %s likely asleep — woke it, retrying in %.0fs "
                        "(wanted on=%s a=%s, drawing %.0f W: %s)",
                        cmd.id, next_backoff,
                        cmd.switch_on, cmd.set_current_a, drawing_w, cmd.reason,
                    )
                else:
                    logger.exception(
                        "EV surplus: actuation failed for %s (fail #%d, backoff %.0fs, "
                        "wanted on=%s a=%s, drawing %.0f W: %s) — continuing",
                        cmd.id, n, next_backoff,
                        cmd.switch_on, cmd.set_current_a, drawing_w, cmd.reason,
                    )
                continue
            self._act_fail.pop(cmd.id, None)
            # "a" stays the INTENT for backward compatibility; "a_written" is what
            # actually left the process, and "suppressed" says why it did not.
            applied.append({
                "id": cmd.id, "on": cmd.switch_on, "a": cmd.set_current_a,
                "a_written": act.a_written, "suppressed": act.suppressed,
                "switch_written": act.switch_written, "why": cmd.reason,
            })

        # Render a_want -> a_written so a suppressed write can never again read as a
        # delivered one. "16.0->-" means the servo wanted 16 A and sent nothing.
        logger.info("EV surplus: grid=%.0fW batt=%.0fW soc=%.0f%% price=%.2f(%s) vac=%s -> %s",
                    grid_w, battery_w, soc, price, price_source, vacation,
                    [(a["id"], a["on"],
                      f'{a["a"]}->{"-" if a["a_written"] is None else a["a_written"]}'
                      + (f' ({a["suppressed"]})' if a["suppressed"] else ""))
                     for a in applied])

        # Fuse-clamp forensics. Without this a successful "off: fuse" is invisible:
        # cmd.reason is only printed on the actuation-FAILURE path below, and the
        # summary above carries only (id, on, a). Eight days of box logs contained zero
        # fuse lines for exactly that reason, so a clamp change had nothing to be
        # verified against. Emitted only when the clamp actually bound.
        _capped = [c for c in commands if getattr(c, "fuse_limited", False)]
        if _capped:
            _st_by_id = {s.id: s for s in states}
            for _c in _capped:
                _s = _st_by_id.get(_c.id)
                if _s is None:
                    continue
                _raw_a = _s.current_power_w / (_s.voltage_v * _s.phases)
                _own_a = _fuse_own_draw_a(_s)
                _src = "raw"
                if _s.commanded_current_a is not None and _own_a < _raw_a - 1e-9:
                    _src = "clamped-to-command"
                if _own_a >= _s.max_current_a - 1e-9 < _raw_a:
                    _src = "clamped-to-rating"
                logger.info(
                    "EV fuse clamp: %s on=%s reason=%r own=%.2fA (%s, raw %.2fA) "
                    "phases=%s alloc=%s",
                    _c.id, _c.switch_on, _c.reason, _own_a, _src, _raw_a,
                    {k: round(v, 2) for k, v in phase_currents.items()},
                    {k: round(v, 2) for k, v in tick.fuse_alloc_a.items()},
                )
        return {"enabled": True, "applied": applied, "price_sek": price, "price_source": price_source}

    async def _verify_drawing(self, ha: Any, ccfg: EVSurplusChargerCfg) -> float | None:
        """Ask the integration for a FRESH power reading and return it (W), or None.

        homeassistant.update_entity makes a polled sensor poll now. The Tesla Fleet
        integration does not wake a sleeping car for it, so this is safe to call before
        every start; it only costs one request. A car that started itself is then seen
        within seconds instead of at the next 10-minute poll — the gap that produced
        three rejected turn_on calls, a backoff to 480 s and a false "EV charge
        failure" on 2026-09-13 and again on 2026-09-14.
        """
        if not ccfg.power_entity:
            return None
        try:
            await ha.call_service(
                "homeassistant", "update_entity", ccfg.power_entity, max_retries=0
            )
        except Exception as exc:
            logger.debug("EV surplus: update_entity %s failed: %s", ccfg.power_entity, exc)
        try:
            power, _ts, _rep = await self._read_power_with_ts(ha, ccfg.power_entity)
        except Exception as exc:
            logger.debug("EV surplus: re-read %s failed: %s", ccfg.power_entity, exc)
            return None
        return power

    async def _reconcile_switch(
        self, ha: Any, ccfg: EVSurplusChargerCfg, now_ts: float | None = None
    ) -> None:
        """Believe the switch entity when it CHANGED after our last command.

        _last_switch is what Darkstar last asked for, and the switch is only
        written when that changes. A car that stopped on its own (app, charge
        limit, a start that did not take) therefore stayed "on" in memory and was
        never started again — three sunny hours exporting 8 kW; one that started
        on its own stayed "off" and could not be stopped. An entity state newer
        than our last command and opposite to it is evidence the world moved.
        Older-than-command states are ignored: they may simply not have caught up.

        A disagreement that PERSISTS for _SWITCH_DISAGREE_ADOPT_S is believed anyway
        (needs ``now_ts``). Live 2026-10-14: a stale 3 kW reading made the servo adopt
        ON one minute after its own turn_off; every later amp write moved the command
        clock past the switch's off-time, so the off was "older than our command" for
        six hours — no turn_on was ever sent and the Tesla left at 29 %, floor 40.
        """
        if ccfg.switch_entity is None:
            return
        remembered = self._last_switch.get(ccfg.id)
        if remembered is None:
            self._switch_disagree_since.pop(ccfg.id, None)
            return
        cmd_ts = self._last_cmd_ts.get(ccfg.id)
        try:
            state = cast("dict[str, Any] | None", await ha.get_state(ccfg.switch_entity))
        except Exception:
            return
        if not state:
            return
        raw = str(state.get("state")).strip().lower()
        if raw not in ("on", "off"):
            return
        if (raw == "on") == remembered:
            self._switch_disagree_since.pop(ccfg.id, None)
            return
        if now_ts is not None:
            since = self._switch_disagree_since.setdefault(ccfg.id, now_ts)
            persisted = (now_ts - since) >= _SWITCH_DISAGREE_ADOPT_S
        else:
            persisted = False
        newer = False
        changed_ts: float | None = None
        changed = state.get("last_changed") or state.get("last_updated")
        if isinstance(changed, str):
            try:
                changed_ts = datetime.fromisoformat(changed.replace("Z", "+00:00")).timestamp()
            except ValueError:
                changed_ts = None
        if changed_ts is not None and cmd_ts is not None:
            newer = changed_ts > cmd_ts + _SWITCH_RECONCILE_MARGIN_S
        if not (newer or persisted):
            return
        actual = raw == "on"
        if newer:
            logger.warning(
                "EV surplus: %s switch is %s since %.0f s after our last command, memory "
                "said %s — adopting the device's state",
                ccfg.id, raw, cast("float", changed_ts) - cast("float", cmd_ts),
                "on" if remembered else "off",
            )
        else:
            logger.warning(
                "EV surplus: %s switch has read %s for %.0f min while memory said %s — "
                "adopting the device's state",
                ccfg.id, raw, (cast("float", now_ts) - since) / 60.0,
                "on" if remembered else "off",
            )
        self._switch_disagree_since.pop(ccfg.id, None)
        self._last_switch[ccfg.id] = actual
        if not actual:
            # Same bookkeeping as a stop we issued: commanded_on derives from _last_a.
            self._last_a[ccfg.id] = 0.0
            self._subst_since.pop(ccfg.id, None)
            self._subst_warned.discard(ccfg.id)

    def _adopt_on(self, ccfg: EVSurplusChargerCfg, power_w: float, why: str) -> None:
        """The car is drawing: remember it as ON and sync the amp memory to reality."""
        logger.info(
            "EV surplus: %s is drawing %.0f W — %s, adopting ON", ccfg.id, power_w, why
        )
        self._last_switch[ccfg.id] = True
        if ccfg.id in self._last_a:
            self._last_a[ccfg.id] = power_w / (ccfg.phases * ccfg.voltage_v)

    async def _actuate(
        self,
        ha: Any,
        ccfg: EVSurplusChargerCfg,
        cmd: Any,
        now_ts: float,
        shadow: bool,
        drawing_w: float = 0.0,
    ) -> ActuationResult:
        # Per-charger shadow (rollout gate): suppress service calls but keep the full
        # decision path + guard state, so shadow logs show realistic write rates.
        shadow = shadow or ccfg.shadow
        # Per-charger write pacing wins over the global guard.
        guard = ccfg.write_guard or self.cfg.guard

        # A measurable draw IS an on relay: never send turn_on to a car that is
        # already charging. Owner directive 2026-08-27 — live that day the Tesla
        # pulled 11 kW under a force_on override while the servo sent turn_on
        # every tick, each one rejected by the vehicle API (fail #1..#4, backoff
        # to 480 s). The write raised BEFORE _last_switch was updated below, so
        # the servo never learned the car was on and retried forever. Adopting
        # the measurement here closes that loop. A STOP still actuates normally,
        # because a car that must stop is exactly the one that IS drawing.
        if (
            cmd.switch_on
            and ccfg.switch_entity is not None
            and drawing_w >= 100.0
            and self._last_switch.get(ccfg.id) is not True
        ):
            logger.info(
                "EV surplus: %s already drawing %.0f W — skipping redundant "
                "switch.turn_on, adopting ON",
                ccfg.id, drawing_w,
            )
            self._last_switch[ccfg.id] = True
        elif (
            cmd.switch_on
            and ccfg.switch_entity is not None
            and self._last_switch.get(ccfg.id) is not True
            and not shadow
        ):
            # VERIFY BEFORE COMMAND. A zero from a sensor that has not reported for
            # _START_VERIFY_STALE_S is not evidence the car is off: the Tesla Fleet
            # integration polls every ~10 min, so a car that started itself minutes
            # ago still reads 0.0 here. Re-fetch once; a drawing car is adopted and
            # never sent a turn_on it would reject.
            rep_ts = self._power_report_ts.get(ccfg.id)
            rep_age = None if rep_ts is None else now_ts - rep_ts
            if rep_age is None or rep_age > _START_VERIFY_STALE_S:
                fresh = await self._verify_drawing(ha, ccfg)
                if fresh is not None and fresh >= 100.0:
                    self._adopt_on(
                        ccfg, fresh,
                        "found charging on a fresh read before turn_on "
                        f"(sensor was {'unread' if rep_age is None else f'{rep_age:.0f} s old'})",
                    )

        # A stop that memory says is unnecessary, for a reason that cannot wait
        # (fuse guard, owner's force_off): make sure the car really is off. It may
        # have started itself since our last command, and its power sensor only
        # polls every ~10 min — 37 A on one phase for nine ticks with no call sent.
        if (
            not cmd.switch_on
            and ccfg.switch_entity is not None
            and self._last_switch.get(ccfg.id) is False
            and (cmd.fuse_limited or str(cmd.reason).startswith("override: force_off"))
            and (now_ts - self._last_stop_verify_ts.get(ccfg.id, float("-inf")))
            >= _STOP_VERIFY_INTERVAL_S
        ):
            rep_ts = self._power_report_ts.get(ccfg.id)
            if rep_ts is None or (now_ts - rep_ts) > _START_VERIFY_STALE_S:
                self._last_stop_verify_ts[ccfg.id] = now_ts
                fresh = await self._verify_drawing(ha, ccfg)
                if fresh is not None and fresh >= 100.0:
                    self._adopt_on(ccfg, fresh, "found charging on a fresh read before a stop")

        await self._reconcile_switch(ha, ccfg, now_ts)

        # Switch: only toggle on change. `sw` carries what actually went to the
        # device (None = no switch write happened this tick).
        sw: bool | None = None
        # FIRST STOP AFTER A RESTART. _last_switch is empty in a fresh process, so
        # an ordinary "stay off" decision reads as a change (None != False) and
        # sends turn_off to a switch that is already off. For a Tesla that write
        # wakes a sleeping car and outlasts the 5 s call timeout (live 2026-11-16
        # 17:02, one HACallError per add-on restart). If the entity itself says
        # "off" and nothing is drawing, adopt OFF without a call. Fuse-guard and
        # force_off stops still write: those must not trust a possibly stale state.
        skip_write = False
        if (
            not cmd.switch_on
            and ccfg.switch_entity is not None
            and ccfg.id not in self._last_switch
            and drawing_w < 100.0
            and not cmd.fuse_limited
            and not str(cmd.reason).startswith("override: force_off")
        ):
            try:
                st = await ha.get_state(ccfg.switch_entity)
            except Exception:
                st = None
            if isinstance(st, dict) and str(cast("dict[str, Any]", st).get("state")).strip().lower() == "off":
                skip_write = True
                logger.info(
                    "EV surplus: %s switch already off at startup — adopting OFF "
                    "without a turn_off call", ccfg.id,
                )
        if ccfg.switch_entity is not None and self._last_switch.get(ccfg.id) != cmd.switch_on:
            if not shadow and not skip_write:
                svc = "turn_on" if cmd.switch_on else "turn_off"
                # A car with a wake button answers HTTP 500 while asleep, and
                # in-place retries never help it — the client's default 4-attempt
                # backoff just hammered the vehicle API for ~7 s per tick before
                # the wake logic even ran. Fail fast; the run-loop wakes the car
                # and retries next tick.
                if ccfg.wake_entity is not None:
                    await ha.call_service("switch", svc, ccfg.switch_entity, max_retries=0)
                else:
                    await ha.call_service("switch", svc, ccfg.switch_entity)
            if not cmd.switch_on:
                # A stop must ZERO the commanded-amps memory: commanded_on derives
                # from _last_a, and without this the start kick / min-OFF dwell /
                # start hysteresis all read the charger as still ON after its first
                # switch-path stop — permanently, since nothing else resets it.
                if self._last_switch.get(ccfg.id) is True:
                    self._last_stop_ts[ccfg.id] = now_ts
                self._last_a[ccfg.id] = 0.0
                # ...and end any substitution episode. Without this the anchor never
                # clears: a stop zeroes the commanded amps while the sensor's value is
                # ALREADY 0.0, so last_updated never advances past our write and the
                # NEXT start would begin already expired, with no protection at all —
                # the 2026-08-15 incident restored by the fix meant to prevent it.
                self._subst_since.pop(ccfg.id, None)
                self._subst_warned.discard(ccfg.id)
                # A stop ends the foreign-clamp yield too: the next session starts clean
                # rather than inheriting a cap from the one before it — authorship
                # included, since no live write survives to compare a readback against.
                self._clamp_a.pop(ccfg.id, None)
                self._written_a.pop(ccfg.id, None)
                self._clamp_since.pop(ccfg.id, None)
                self._clamp_notified.discard(ccfg.id)
            self._last_switch[ccfg.id] = cmd.switch_on
            sw = cmd.switch_on if not (shadow or skip_write) else None
            self._switch_disagree_since.pop(ccfg.id, None)
            # Any write invalidates a power reading older than it (trust_commanded_draw).
            if not skip_write:
                self._last_cmd_ts[ccfg.id] = now_ts

        # Pause a switchless Easee: with no on/off switch, dynamic limit 0 IS the stop. Without
        # this an "off" command (SoC cap / force_off) on a switchless Easee would leave it
        # charging at its last dynamic limit. The write-guard always allows a stop immediately.
        if not cmd.switch_on and ccfg.switch_entity is None and ccfg.easee_device_id:
            prev_a = self._last_a.get(ccfg.id)
            wrote_zero = should_write_current(
                prev_a, self._last_ts.get(ccfg.id), 0.0, now_ts, guard
            )
            if wrote_zero:
                if not shadow:
                    await ha.call_service(
                        "easee", "set_charger_dynamic_limit", None,
                        {"device_id": ccfg.easee_device_id, "current": 0, "time_to_live": 0},
                    )
                if prev_a is not None and prev_a > 0.0:
                    self._last_stop_ts[ccfg.id] = now_ts
                self._last_a[ccfg.id] = 0.0
                # ...and end any substitution episode. Without this the anchor never
                # clears: a stop zeroes the commanded amps while the sensor's value is
                # ALREADY 0.0, so last_updated never advances past our write and the
                # NEXT start would begin already expired, with no protection at all —
                # the 2026-08-15 incident restored by the fix meant to prevent it.
                self._subst_since.pop(ccfg.id, None)
                self._subst_warned.discard(ccfg.id)
                # A stop ends the foreign-clamp yield too: the next session starts clean
                # rather than inheriting a cap from the one before it — authorship
                # included, since no live write survives to compare a readback against.
                self._clamp_a.pop(ccfg.id, None)
                self._written_a.pop(ccfg.id, None)
                self._clamp_since.pop(ccfg.id, None)
                self._clamp_notified.discard(ccfg.id)
                self._last_ts[ccfg.id] = now_ts
                self._last_cmd_ts[ccfg.id] = now_ts
            return ActuationResult(
                a_written=(0.0 if wrote_zero else None),
                switch_written=sw,
                suppressed=(None if wrote_zero else "guard"),
                shadow=shadow,
            )

        # Pause a switchless current-entity charger (e.g. a Tesla wired without its
        # switch): write 0 A — otherwise an "off" command silently no-ops and the
        # car keeps charging at its last current (fail-safe included).
        if (
            not cmd.switch_on
            and ccfg.switch_entity is None
            and ccfg.easee_device_id is None
            and ccfg.current_entity
        ):
            prev_a = self._last_a.get(ccfg.id)
            wrote_zero = should_write_current(
                prev_a, self._last_ts.get(ccfg.id), 0.0, now_ts, guard
            )
            if wrote_zero:
                if not shadow:
                    await ha.call_service(
                        "number", "set_value", ccfg.current_entity, {"value": 0}
                    )
                if prev_a is not None and prev_a > 0.0:
                    self._last_stop_ts[ccfg.id] = now_ts
                self._last_a[ccfg.id] = 0.0
                # ...and end any substitution episode. Without this the anchor never
                # clears: a stop zeroes the commanded amps while the sensor's value is
                # ALREADY 0.0, so last_updated never advances past our write and the
                # NEXT start would begin already expired, with no protection at all —
                # the 2026-08-15 incident restored by the fix meant to prevent it.
                self._subst_since.pop(ccfg.id, None)
                self._subst_warned.discard(ccfg.id)
                # A stop ends the foreign-clamp yield too: the next session starts clean
                # rather than inheriting a cap from the one before it — authorship
                # included, since no live write survives to compare a readback against.
                self._clamp_a.pop(ccfg.id, None)
                self._written_a.pop(ccfg.id, None)
                self._clamp_since.pop(ccfg.id, None)
                self._clamp_notified.discard(ccfg.id)
                self._last_ts[ccfg.id] = now_ts
                self._last_cmd_ts[ccfg.id] = now_ts
            return ActuationResult(
                a_written=(0.0 if wrote_zero else None),
                switch_written=sw,
                suppressed=(None if wrote_zero else "guard"),
                shadow=shadow,
            )

        # Current: only when on, controllable, and the write-guard allows it.
        if not (cmd.switch_on and ccfg.controllable and cmd.set_current_a is not None):
            return ActuationResult(
                switch_written=sw, suppressed="no_current_write", shadow=shadow
            )
        new_a = float(cmd.set_current_a)
        last_a = self._last_a.get(ccfg.id)
        # A fuse-guard reduction is overload relief — it must never be Schmitt-
        # suppressed or paced (same safety class as a stop).
        fuse_relief = bool(getattr(cmd, "fuse_limited", False)) and (
            last_a is None or new_a < last_a
        )
        # Foreign-clamp yield. Something outside Darkstar has pinned this charger's
        # limit at or below its floor — on this site a dead-add-on fuse watchdog writes
        # exactly 5 A (Tesla) and 6 A (Easee). Darkstar does NOT fight it: two
        # controllers alternately rewriting the same register over a physical 25 A fuse
        # is worse than charging slowly.
        #
        # It yields the RAISE, not the load. Stops have already returned above, and a
        # fuse-guard reduction is explicitly exempt: yielding the DOWNWARD direction
        # would turn a courtesy into a safety regression. Darkstar keeps the switch and
        # keeps its right to reduce.
        clamp_a = self._clamp_a.get(ccfg.id)
        if clamp_a is not None and not fuse_relief and new_a > clamp_a:
            return ActuationResult(
                switch_written=sw, suppressed="foreign_clamp", shadow=shadow
            )
        # Schmitt quantizer: a +/-1-step move is only real once the RAW (unsnapped)
        # target has cleared schmitt_fraction of a step away from the written value.
        # Kills midpoint dither and the config-vs-real-voltage churn that a 1 A grid
        # would otherwise unmask. Stops and starts are exempt (handled above/guard).
        raw = getattr(cmd, "raw_amps", None)
        if (
            not fuse_relief
            and last_a is not None
            and last_a > 0.0
            and new_a > 0.0
            and new_a != last_a
            and raw is not None
            and abs(float(raw) - last_a)
            < self.cfg.policy.schmitt_fraction * max(0.0, self.cfg.policy.current_step_a)
        ):
            return ActuationResult(switch_written=sw, suppressed="schmitt", shadow=shadow)
        if not should_write_current(
            last_a, self._last_ts.get(ccfg.id), new_a, now_ts, guard, fuse_relief=fuse_relief
        ):
            return ActuationResult(switch_written=sw, suppressed="guard", shadow=shadow)
        # Easee hard floor (owner-confirmed: the FMB stops charging below 6 A) —
        # final backstop after the pure-layer clamp and the parse-time config clamp.
        if ccfg.easee_device_id and 0 < round(new_a) < 6:
            logger.error(
                "EV surplus: refusing %.1f A write to Easee %s (below the 6 A floor)",
                new_a,
                ccfg.id,
            )
            return ActuationResult(switch_written=sw, suppressed="easee_floor", shadow=shadow)
        if not shadow:
            if ccfg.current_entity:
                await ha.call_service("number", "set_value", ccfg.current_entity, {"value": new_a})
            elif ccfg.easee_device_id:
                # FLASH-SAFE dynamic limit only (volatile/RAM). Never the max/circuit limits.
                await ha.call_service(
                    "easee", "set_charger_dynamic_limit", None,
                    {"device_id": ccfg.easee_device_id, "current": round(new_a), "time_to_live": 0},
                )
        self._last_a[ccfg.id] = new_a
        # The register's author of record — the only value the clamp discriminator may
        # compare against. Set on the shadow path too, so an observe-only executor keeps
        # reporting the same intent it would have written.
        self._written_a[ccfg.id] = new_a
        self._last_cmd_ts[ccfg.id] = now_ts
        self._last_ts[ccfg.id] = now_ts
        return ActuationResult(
            a_written=(None if shadow else new_a), switch_written=sw, shadow=shadow
        )
