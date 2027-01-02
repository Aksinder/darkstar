"""
Executor Engine

The main executor loop that orchestrates:
1. Reading the current slot from schedule.json
2. Gathering system state from Home Assistant (async)
3. Evaluating overrides
4. Making controller decisions
5. Executing actions (async)
6. Logging execution history

Async Architecture:
- All HA communication is async using aiohttp (non-blocking)
- Executor continues processing even when HA is slow/unresponsive
- 5-second timeout prevents indefinite hangs
- Automatic retry with exponential backoff for transient errors
"""

import asyncio
import collections
import contextlib
import json
import logging
import math
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytz

# import yaml
# Import existing HA config loader
from backend.core.load_windows import MODE_WINDOW
from backend.core.secrets import load_home_assistant_config
from backend.loads.service import LoadDisaggregator
from planner.vacation_rules import (
    excluded_from_vacation,
    resolve_vacation_enabled,
    room_heaters_off,
)

from .actions import ActionDispatcher, ActionResult, HAClient
from .config import LoadGroupConfig, load_executor_config, load_yaml
from .controller import (
    ControllerDecision,
    MinSocFloorLatch,
    apply_hold_fuse_relief,
    make_decision,
)
from .cyclic_run import anyone_home, should_run_opportunistically
from .fuse_shed import should_shed_for_fuse
from .history import ExecutionHistory, ExecutionRecord
from .load_balancer import LoadBalancer, LoadBalancerStatus
from .load_balancer_actuator import LoadBalancerActuator
from .load_balancer_bridge import (
    battery_entry,
    ev_entries,
    ordered_entries,
    read_phase_samples,
    shed_entries,
    status_payload,
    would_summary,
)
from .override import (
    OverrideResult,
    SlotPlan,
    SystemState,
    evaluate_overrides,
)
from .spa_bathing import (
    RULE_CATCH_UP,
    RULE_ECO_FLOOR,
    RULE_IN_WINDOW,
    BathingStep,
    SpaBathingRuntime,
    decide_bathing_rules,
    window_active,
)
from .water_hold import (
    NO_SURPLUS_REASON,
    battery_charge_w,
    detect_appliance_drift,
    price_percentile,
    should_boost_on_surplus,
    should_hold_off_write,
)
from .window_load import (
    PAUSE_CLEAR,
    PAUSE_HOLD,
    PAUSE_PAUSED,
    STATE_FUSE_SHED,
    STATE_OVERRIDE_OFF,
    STATE_OVERRIDE_ON,
    STATE_PAUSE_UNKNOWN,
    STATE_PAUSED,
    WindowLoadRuntime,
)
from .write_verify import VerifySignal, VerifyState, note_attempt

logger = logging.getLogger(__name__)

# Published after every tick that reached the inverter dispatch; the HA dead-man
# automations watch its age.
HEARTBEAT_ENTITY = "sensor.darkstar_executor_heartbeat"
# Consecutive failed ticks of one command type before ONE notification (upstream
# b7cddc26 idea). Command rejections are deterministic, so lower than the EV
# zero-power threshold (5). Reset when that command type next succeeds.
ACTION_FAILURE_NOTIFY_STREAK = 3
# Hold-slot fuse relief stays on this long after the last over-budget reading, so
# the EMS mode does not flap idle <-> self_consumption at the threshold.
HOLD_FUSE_RELIEF_HOLD_S = 300.0
# Manual-mode fuse relief treats a charger as drawing above this many amps/phase.
MANUAL_RELIEF_DRAW_A = 1.0
# An unreadable manual-override entity holds its last ON state at most this long.
MANUAL_UNREADABLE_MAX_S = 3600.0
# Balancer states that mean the FUSE drove the target (not the plan).
_FUSE_DRIVEN_LB_STATES = frozenset({"throttling", "paused", "stale_fallback"})
# Rate limit for the "sensor reads non-numeric" warning in _sensor_kw (per entity).
BAD_SENSOR_WARN_INTERVAL_S = 600

# How long a dropped SoC read may be bridged with the previous reading. Five
# ticks: long enough for a Modbus hiccup, far too short for the battery to cross
# the export floor unnoticed.
SOC_HOLD_SECONDS = 300.0

# The planner renews schedule.json every ~15 minutes. Two hours without a new one
# is eight missed replans: report it.
PLAN_STALE_SECONDS = 2 * 3600.0


def isolate_slot_for_ev(slot: SlotPlan) -> SlotPlan:
    """The slot the controller sees while a car is actually drawing power.

    replace(), not a hand-copied constructor: the old rebuild listed nine fields
    and silently dropped the rest — ev_charger_plans, water_heater_plans,
    water_heating_boost, sinks — so for as long as a car charged, every water
    heater read as "planned off" and was commanded off. ev_isolation=True is the
    part that blocks the battery (see Controller._follow_plan); discharge_kw=0.0
    stays for the execution record and the A-profile discharge paths.
    """
    return replace(slot, discharge_kw=0.0, ev_isolation=True)


def _bathing_enabled(device: Any) -> bool:
    """True when this heater carries an enabled spa ``bathing`` block."""
    cfg = getattr(device, "bathing", None)
    return bool(cfg is not None and getattr(cfg, "enabled", False))

# The EV charge-failure notifier ignores zero-power ticks while the freshest EV power
# report is older than this (see _ev_power_reading_stale). Matches the Tesla Fleet
# poll cadence with margin.
_EV_POWER_STALE_S = 600.0

# Retry cadence for releasing an expired override selector back to "auto". The happy
# path needs one write — the next read sees "auto" and clears the clock — so this only
# governs retries after a failed write, and bounds the log to one line per interval
# instead of one per tick forever. Mirrors ev_surplus_runtime's constant of the same name.
_OVERRIDE_RESET_RETRY_S = 600.0

# How often to REPEAT the "this device is control-paused" line while it stays paused.
# The line used to fire once per episode, which is fine for a pause measured in hours and
# useless for one measured in days: by the time anyone asks why a tank is cold, the only
# evidence has scrolled away. Hourly is quiet enough to ignore and frequent enough to find.
_CONTROL_PAUSE_RELOG_S = 3600.0

EXECUTOR_VERSION = "1.0.0"


def _parse_optional_price(raw: Any) -> float | None:
    """A price field that may be absent: None stays None (unknown), never 0.0."""
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


@dataclass
class EVChargerState:
    """Per-device EV charger runtime state."""

    charging_active: bool = False
    charging_started_at: datetime | None = None
    charging_slot_end: datetime | None = None


@dataclass
class ExecutorStatus:
    """Current runtime state of the executor."""

    enabled: bool = False
    shadow_mode: bool = False
    is_paused: bool = False
    last_run_at: datetime | None = None
    last_run_status: str = "pending"  # "pending", "success", "error", "skipped"
    last_error: str | None = None
    last_skip_reason: str | None = None  # NEW: Explain why we skipped
    next_run_at: datetime | None = None
    ha_client_initialized: bool = False
    current_slot: str | None = None
    last_action: str | None = None
    override_active: bool = False
    override_type: str | None = None
    profile_name: str | None = None
    profile_error: str | None = None


class ExecutorEngine:
    """
    Main executor engine that runs the execution loop.

    Replaces the n8n Helios Executor with a native Python implementation.
    """

    def __init__(
        self,
        config_path: str = "config.yaml",
        secrets_path: str = "secrets.yaml",
    ):
        self.config_path = config_path
        self.secrets_path = secrets_path
        self.config = load_executor_config(config_path)

        # Load main config for input_sensors section
        self._full_config = load_yaml(config_path)

        # Real-time EV surplus controller (variable charge current; default OFF). Construct
        # when the executor.ev_surplus block exists; run() no-ops unless enabled. Enabling a
        # freshly-added block is picked up on the next executor (re)start.
        from .ev_surplus_runtime import EVSurplusController, parse_ev_surplus_config

        _ev_surplus_cfg = parse_ev_surplus_config(
            self._full_config.get("executor", {}) or {},
            timezone=self.config.timezone,
            planner_ev_chargers=cast(
                "list[dict[str, Any]]", self._full_config.get("ev_chargers", []) or []
            ),
        )
        self._ev_surplus = EVSurplusController(_ev_surplus_cfg) if _ev_surplus_cfg else None

        # FMB SoC estimator (dead-reckons the FMB's unknown SoC; default OFF). Publishes
        # sensor.darkstar_fmb_soc_estimate which the planner reads as the FMB soc_sensor.
        from .fmb_soc_runtime import FmbSocEstimator, parse_fmb_soc_config

        _fmb_soc_cfg = parse_fmb_soc_config(self._full_config.get("executor", {}) or {})
        self._fmb_soc = FmbSocEstimator(_fmb_soc_cfg) if _fmb_soc_cfg else None

        # Deferrable smart-appliance controller (dishwasher/washing machine; default OFF,
        # observe-only by default). Turnkey from a power_sensor: auto-arm -> cheapest forecast
        # window -> done; publishes sensor.<prefix><id>_state. Reads top-level deferrable_loads[].
        from .deferrable_runtime import (
            DeferrableApplianceController,
            parse_deferrable_runtime_config,
        )

        _deferrable_cfg = parse_deferrable_runtime_config(self._full_config)
        self._deferrable = (
            DeferrableApplianceController(_deferrable_cfg) if _deferrable_cfg else None
        )

        # Status tracking - MUST be initialized BEFORE profile loading (REV IP3 Phase 6 fix)
        self.status = ExecutorStatus(
            enabled=self.config.enabled,
            shadow_mode=self.config.shadow_mode,
        )

        # Load inverter profile (REV ARC13 Phase 1)
        from .profiles import get_profile_from_config

        try:
            self.inverter_profile = get_profile_from_config(self._full_config)
            self.status.profile_name = self.inverter_profile.metadata.name
            logger.info(
                "Loaded inverter profile: %s v%s (%s)",
                self.inverter_profile.metadata.name,
                self.inverter_profile.metadata.version,
                ", ".join(self.inverter_profile.metadata.supported_brands),
            )

            # Check for missing required entities (REV ARC13 Phase 3)
            missing = self.inverter_profile.get_missing_entities(self._full_config)
            if missing:
                error_msg = f"Profile incomplete. Missing sensors: {', '.join(missing)}"
                self.status.profile_error = error_msg
                logger.warning(
                    "⚠️ Inverter profile '%s' configuration incomplete. Missing required entities: %s",
                    self.inverter_profile.metadata.name,
                    ", ".join(missing),
                )
        except Exception as e:
            logger.error("Failed to load inverter profile: %s", e)
            self.status.profile_error = str(e)
            self.status.profile_name = "generic"  # Fallback
            # Set profile to None - executor will use existing hardcoded behavior
            self.inverter_profile = None

        # Validate export power entity is configured when export is enabled
        export_config = self._full_config.get("export", {})
        if export_config.get("enable_export", True):
            inv_config = self._full_config.get("executor", {}).get("inverter", {})
            export_power_entity = inv_config.get("grid_max_export_power") or inv_config.get(
                "grid_max_export_power_entity"
            )
            if not export_power_entity:
                logger.warning(
                    "⚠️ Export enabled but no export power entity configured. "
                    "Grid export will not work properly. "
                    "Configure 'grid_max_export_power' in executor.inverter section."
                )

        # Initialize components
        self.history = ExecutionHistory(
            db_path=self._get_db_path(),
            timezone=self.config.timezone,
        )

        self.ha_client: HAClient | None = None
        self.dispatcher: ActionDispatcher | None = None

        # Threading
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        # Last moment the loop was deliberately idle (just started, disabled or
        # paused). The health check counts staleness from here, so a loop resumed
        # after a long pause is not "stale" before its first tick.
        self.last_inactive_at: datetime | None = None
        self._lock = threading.Lock()
        # Held for the whole of a tick; see _tick.
        self._tick_lock = threading.Lock()

        # Quick action storage (user-initiated time-limited overrides)
        self._quick_action: dict[str, Any] | None = None  # {type, expires_at, reason}

        # Pause state (idle mode with reminder)
        self._paused_at: datetime | None = None
        self._pause_reminder_sent: bool = False

        # Water boost state
        self._water_boost_until: datetime | None = None
        self._last_boost_state: dict[str, Any] | None = None  # Track changes for WebSocket
        self._last_boost_broadcast: float = 0.0  # Timestamp of last periodic broadcast

        # Control-pause (rent-out hands-off): keys of devices/sinks whose pause we
        # have already logged this episode, so the INFO line fires ONCE per pause
        # (not every tick). Cleared per key when the device becomes unpaused again.
        # log_key -> when we last SAID this device is paused. Not a one-shot set: a
        # pause can outlive the memory of it. The villavagn tank sat control-paused for
        # three days on 2026-09-09 having logged exactly once, so a cold tank read as a
        # planner mystery instead of "somebody paused it". Repeats hourly while paused.
        self._control_pause_logged: dict[str, float] = {}

        # Override notification deduplication (Issue 3 fix)
        self._last_override_type: str | None = None
        # Manual override (executor.manual_override_entity "on"): last seen state, so
        # the enter/leave notification fires once per transition; and the last
        # "would have done" summary, so the INFO line fires only when it changes.
        self._manual_override_seen: bool = False
        # Command-failure streaks per action type -> consecutive failed ticks, and
        # the types already notified this streak (see _track_command_failures).
        self._action_fail_counts: dict[str, int] = {}
        self._action_fail_notified: set[str] = set()
        self._manual_would_have: str | None = None
        # Manual-override bookkeeping: when it started and when we last reminded
        # (rate-limited reminder, executor.pause_reminder_minutes); the last READABLE
        # state of the manual entity (held through unavailable/unknown blips); and the
        # amps the manual-mode fuse relief has written per charger (only ever lowered).
        self._manual_override_since: float | None = None
        self._manual_reminder_last: float | None = None
        self._manual_last_known: bool | None = None
        self._manual_unreadable_since: float | None = None
        self._manual_dropped_unreadable: bool = False
        self._manual_fuse_cap_a: dict[str, float] = {}
        # Hold-slot fuse relief: epoch until which an idle Hold slot may run as
        # self_consumption because a phase sat at/over the fuse guard's budget.
        self._hold_fuse_relief_until: float = 0.0

        # Cached system state for get_status() mode_intent computation
        self._last_system_state: SystemState | None = None

        # System profile toggles (Rev O1)
        system_cfg = self._full_config.get("system", {})
        self._has_solar = system_cfg.get("has_solar", True)
        self._has_battery = system_cfg.get("has_battery", True)
        self._has_water_heater = system_cfg.get("has_water_heater", True)
        self._has_ev_charger = system_cfg.get("has_ev_charger", False)

        # Idle-hold: (hour iso, import price) memo — recomputed once per hour.
        self._import_price_cache: tuple[str, float] | None = None
        self._spot_price_cache: tuple[str, float] | None = None
        self._forward_price_cache: tuple[str, tuple[tuple[float, float, float], ...]] | None = None
        self._price_window_cache: tuple[tuple[str, str, float], list[float]] | None = None

        # Idle-hold log de-dup: heater id -> last (hold, reason) logged.
        self._water_hold_state: dict[str, tuple[bool, str]] = {}
        self._water_boost_state: dict[str, tuple[bool, str]] = {}
        # Monotonic deadline until which a started surplus boost is held ON
        # despite momentary loss of surplus (surplus_boost_min_minutes).
        self._water_boost_hold_until: dict[str, float] = {}
        # heater id -> (epoch when this override was first seen, which one)
        self._override_since: dict[str, tuple[float, str]] = {}
        # heater id -> epoch of the last attempt to release its selector back to auto,
        # so a failed write retries slowly instead of latching the override for good.
        self._override_reset_ts: dict[str, float] = {}
        # When a load-group member first looked SATURATED — relay closed, drawing
        # nothing. Absent means "not saturated"; the gate reads it, the tick fills it.
        self._group_idle_since: dict[str, float] = {}
        self._override_state: dict[str, str] = {}
        # Escalation memory: did our correction actually reach the appliance?
        self._verify_state: dict[str, VerifyState] = {}
        # Opportunistic pump runtime: load id -> (local day, hours spent) and the
        # tick timestamp the hours are accumulated from.
        self._cyclic_extra: dict[str, tuple[str, float]] = {}
        self._cyclic_extra_ts: dict[str, float] = {}
        self._cyclic_extra_reason: dict[str, str] = {}
        self._cyclic_no_plan_logged: dict[str, bool] = {}
        # Per-phase fuse balancer (ported from upstream). OBSERVE-ONLY for now:
        # it computes and logs a decision every tick but actuates nothing, so its
        # verdicts can be compared against the live guard before it is trusted
        # with the contactors. Its own anti-flap state still advances, so what we
        # observe is what it would actually have done.
        self._load_balancer = LoadBalancer(
            self.config.load_balancing, interval_seconds=self.config.interval_seconds
        )
        self._balancer_actuator = LoadBalancerActuator()
        self._balancer_applied: list[str] = []
        self._last_balancer_status: LoadBalancerStatus | None = None
        self._last_logged_balancer_state: str | None = None

        # Per-device EV charging state tracking
        self._ev_charger_states: dict[str, EVChargerState] = {}

        # REV F76 Phase 5: Smart logging state tracking (Issue 4 fix)
        self._ev_detected_last_tick = False
        # Why the battery changed what it was doing — one line per change of mind,
        # next to config.yaml where it can be read from outside the house.
        from .decision_journal import DecisionJournal

        _journal_dir = str(self._full_config.get("config_dir") or "/config/darkstar")
        self._journal = DecisionJournal(Path(_journal_dir) / "decision_journal.jsonl")

        # REV F76 Phase 5: Fail-safe error tracking (Issue 1 fix)
        self._ev_power_fetch_failed = False
        self._ev_stale_logged = False

        # EV charge failure detection
        self._ev_zero_power_ticks: int = 0
        self._ev_failure_notified: bool = False

        # Recent errors tracking (Phase 3)
        self.recent_errors: collections.deque[dict[str, Any]] = collections.deque(maxlen=10)

        # Load disaggregator for EV power monitoring (REV F76)
        self._load_disaggregator = LoadDisaggregator(self._full_config)

        # Async background tasks reference (RUF006 fix)
        self._background_tasks: set[asyncio.Task[Any]] = set()

        # Config and profile mtime caching
        self._config_mtime: float | None = None
        self._config_reload_error: str | None = None
        self._plan_stale_notified = False
        # True while executor.max_plan_age_minutes has dropped the plan (PLAN_STALE
        # safe mode); drives log/notify once per transition. In memory: a restart
        # re-evaluates from the file's age on the first tick.
        self._plan_cutoff_active = False
        # Min-SoC floor hysteresis; must outlive the per-tick Controller.
        self._min_soc_latch = MinSocFloorLatch()
        # Set by _tick when the inverter dispatch actually ran; the background loop
        # turns it into the HA heartbeat. See _publish_heartbeat.
        self._dispatched_this_tick = False
        # Last SoC that was actually read, with its monotonic time.
        self._last_good_soc: tuple[float, float] | None = None
        self._profile_mtime: float | None = None

    def _get_db_path(self) -> str:
        """Get the path to the learning database."""
        # Use the same database as the learning engine
        return str(Path("data") / "planner_learning.db")

    def init_ha_client(self) -> bool:
        """Initialize the Home Assistant client."""
        # Use existing HA config loader from inputs.py
        ha_config = load_home_assistant_config()

        if not ha_config:
            logger.error("No Home Assistant configuration found in secrets.yaml")
            self.status.ha_client_initialized = False
            return False

        base_url = ha_config.get("url", "")
        token = ha_config.get("token", "")

        if not base_url or not token:
            logger.error("Missing HA URL or token in secrets")
            self.status.ha_client_initialized = False
            return False

        self.ha_client = HAClient(base_url, token)
        self.dispatcher = ActionDispatcher(
            self.ha_client,
            self.config,
            shadow_mode=self.config.shadow_mode,
            profile=self.inverter_profile,
        )
        self.status.ha_client_initialized = True
        return True

    def reload_config(self) -> None:
        """Reload configuration from config.yaml with mtime-based caching."""
        current_config_mtime = Path(self.config_path).stat().st_mtime
        if self._config_mtime is not None and current_config_mtime == self._config_mtime:
            return

        # Parse BEFORE touching live state, and refuse a file that does not parse.
        # load_executor_config() answers an unreadable file with defaults
        # (enabled=False), which silently parked the executor with the inverter in
        # whatever mode it was last given; a half-saved or duplicate-key file is a
        # reason to keep the running config, not to swap in an empty one.
        new_full_config = load_yaml(self.config_path)
        if not new_full_config and self._config_mtime is not None:
            raise ValueError(f"{self.config_path} is empty or not valid YAML")
        new_config = load_executor_config(self.config_path)

        with self._lock:
            self.config = new_config
            self._full_config = new_full_config
            self._config_mtime = current_config_mtime
            self.status.enabled = self.config.enabled
            self.status.shadow_mode = self.config.shadow_mode
            if self.dispatcher:
                # Rebind the dispatcher's config too: load_executor_config() returns a NEW
                # object, so a dispatcher constructed with the old one silently kept reading
                # stale settings (export_curtailment, inverter entities, water temps...) until
                # an add-on restart — while this reload path logged success. Rebind rather than
                # reconstruct so runtime state (dwell latches, manual-ON windows, the captured
                # C3 restore limit) survives a config save.
                self.dispatcher.config = self.config
                self.dispatcher.shadow_mode = self.config.shadow_mode

            # Rebuild the deferrable controller when ITS config changed. It parses
            # executor.schedule_path and the deferrable_loads[] at construction, so
            # without this a config save (schedule_path fix, a new appliance, an
            # observe_only flip) silently kept the old wiring until an add-on
            # restart — the same stale-until-restart trap as the dispatcher above.
            # Only on real change: a rebuild re-reads persisted state from disk,
            # which is cheap but not free, and an unrelated save must not do it.
            try:
                from .deferrable_runtime import (
                    DeferrableApplianceController,
                    parse_deferrable_runtime_config,
                )

                new_defer_cfg = parse_deferrable_runtime_config(self._full_config)
                old_defer_cfg = self._deferrable.cfg if self._deferrable else None
                if new_defer_cfg != old_defer_cfg:
                    self._deferrable = (
                        DeferrableApplianceController(new_defer_cfg)
                        if new_defer_cfg
                        else None
                    )
                    logger.info(
                        "Deferrable controller rebuilt on config reload (%s)",
                        "disabled" if new_defer_cfg is None
                        else f"{len(new_defer_cfg.appliances)} appliances, "
                             f"schedule={new_defer_cfg.schedule_path}",
                    )
            except Exception as defer_exc:
                logger.warning("Deferrable config reload failed: %s", defer_exc)

            system_cfg = self._full_config.get("system", {})
            self._has_water_heater = system_cfg.get("has_water_heater", True)
            self._has_ev_charger = system_cfg.get("has_ev_charger", False)

            # Reload inverter profile if changed (REV FIX: Profile switch now takes effect immediately)
            from .profiles import get_profile_from_config

            try:
                profile_name = self._full_config.get("system", {}).get(
                    "inverter_profile", "generic"
                )
                profile_path = Path("profiles") / f"{profile_name}.yaml"

                # Check profile mtime
                should_reload_profile = True
                if profile_path.exists():
                    current_profile_mtime = profile_path.stat().st_mtime
                    if (
                        self._profile_mtime is not None
                        and current_profile_mtime == self._profile_mtime
                    ):
                        should_reload_profile = False
                    else:
                        self._profile_mtime = current_profile_mtime

                if should_reload_profile:
                    new_profile = get_profile_from_config(self._full_config)
                    if (
                        new_profile.metadata.name != self.inverter_profile.metadata.name
                        if self.inverter_profile
                        else True
                    ):
                        self.inverter_profile = new_profile
                        self.status.profile_name = new_profile.metadata.name
                        self.status.profile_error = None
                        if self.dispatcher:
                            self.dispatcher.profile = new_profile
                        logger.info(
                            "Inverter profile reloaded: %s v%s (%s)",
                            new_profile.metadata.name,
                            new_profile.metadata.version,
                            ", ".join(new_profile.metadata.supported_brands),
                        )
            except Exception as e:
                logger.error("Failed to reload inverter profile during config reload: %s", e)
                self.status.profile_error = str(e)

            logger.info("Executor config reloaded")

    def get_status(self) -> dict[str, Any]:
        """Get current executor status as a dictionary."""
        # Get current slot plan for display
        current_slot_plan = None
        try:
            tz = pytz.timezone(self.config.timezone)
            now = datetime.now(tz)
            slot, slot_start = self._load_current_slot(now)
            if slot:
                # Compute mode_intent using cached system state
                mode_intent = None
                try:
                    if self._last_system_state is not None and self.inverter_profile is not None:
                        decision = make_decision(
                            slot,
                            self._last_system_state,
                            config=self.config.controller,
                            inverter_config=self.config.inverter,
                            water_heater_config=self.config.water_heater,
                            water_heater_devices=self.config.water_heater_devices,
                            profile=self.inverter_profile,
                        )
                        mode_intent = decision.mode_intent
                except Exception as e:
                    logger.debug("Could not compute mode_intent for status: %s", e)

                current_slot_plan = {
                    "slot_start": slot_start,
                    "charge_kw": slot.charge_kw,
                    "export_kw": slot.export_kw,
                    "water_kw": slot.water_kw,
                    "discharge_kw": slot.discharge_kw,
                    "ev_charging_kw": slot.ev_charging_kw,
                    "ev_charger_plans": slot.ev_charger_plans,
                    "water_heater_plans": slot.water_heater_plans,
                    "soc_target": slot.soc_target,
                    "soc_projected": slot.soc_projected,
                    "mode_intent": mode_intent,
                }
        except Exception as e:
            logger.debug("Could not load current slot plan: %s", e)

        # Get statuses BEFORE acquiring lock (they have their own locks)
        quick_action_status = self._get_quick_action_status()
        pause_status = self.get_pause_status()
        water_boost_status = self.get_water_boost_status()

        with self._lock:
            return {
                "enabled": self.status.enabled,
                "shadow_mode": self.status.shadow_mode,
                "last_run_at": (
                    self.status.last_run_at.isoformat() if self.status.last_run_at else None
                ),
                "last_run_status": self.status.last_run_status,
                "last_error": self.status.last_error,
                "last_skip_reason": self.status.last_skip_reason,
                "next_run_at": (
                    self.status.next_run_at.isoformat() if self.status.next_run_at else None
                ),
                "current_slot": self.status.current_slot,
                "current_slot_plan": current_slot_plan,
                "last_action": self.status.last_action,
                "override_active": self.status.override_active,
                "override_type": self.status.override_type,
                "profile_name": self.status.profile_name,
                "profile_error": self.status.profile_error,
                "quick_action": quick_action_status,
                "paused": pause_status,
                "water_boost": water_boost_status,
                "load_balancer": status_payload(
                    getattr(self, "_last_balancer_status", None),
                    actuate=self.config.load_balancing.actuate,
                    applied=getattr(self, "_balancer_applied", []),
                ),
                "recent_errors": list(self.recent_errors),
                "version": EXECUTOR_VERSION,
            }

    def get_stats(self, days: int = 7) -> dict[str, Any]:
        """Get execution statistics."""
        return self.history.get_stats(days=days)

    async def get_live_metrics(self) -> dict[str, Any]:
        """
        Get live system metrics for API.

        Returns a snapshot of current system power flows and state.
        """
        # Start with standard system state
        state = await self._gather_system_state()

        metrics = {
            "soc": state.current_soc_percent,
            "pv_kw": state.current_pv_kw,
            "load_kw": state.current_load_kw,
            "grid_import_kw": state.current_import_kw,
            "grid_export_kw": state.current_export_kw,
            "battery_kw": 0.0,
            "water_kw": 0.0,
            "timestamp": datetime.now(pytz.timezone(self.config.timezone)).isoformat(),
        }

        # Add extra sensors not in SystemState
        if self.ha_client:
            input_sensors = self._full_config.get("input_sensors", {})

            # Battery Power
            batt_pwr_entity = input_sensors.get("battery_power")
            if batt_pwr_entity:
                val = await self.ha_client.get_state_value(batt_pwr_entity)
                if val and val not in ("unknown", "unavailable"):
                    with contextlib.suppress(ValueError):
                        metrics["battery_kw"] = float(val) / 1000.0  # W to kW

            # Water Heater Power (ARC15: read from water_heaters[] array, sum across enabled)
            if self._has_water_heater:
                water_heaters_array = self._full_config.get("water_heaters", [])
                total_water_kw = 0.0
                for heater in cast("list[dict[str, Any]]", water_heaters_array):
                    sensor_entity = heater.get("sensor")
                    if heater.get("enabled", True) and sensor_entity:
                        val = await self.ha_client.get_state_value(sensor_entity)
                        if val and val not in ("unknown", "unavailable"):
                            with contextlib.suppress(ValueError):
                                total_water_kw += float(val) / 1000.0  # W to kW
                if total_water_kw > 0:
                    metrics["water_kw"] = total_water_kw

        return metrics

    def _get_quick_action_status(self) -> dict[str, Any] | None:
        """Get current quick action status with remaining time."""
        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)

        with self._lock:
            if not self._quick_action:
                return None

            expires_at = datetime.fromisoformat(self._quick_action["expires_at"])
            if now >= expires_at:
                # Expired
                self._quick_action = None
                return None

            remaining = (expires_at - now).total_seconds() / 60
            return {
                "type": self._quick_action["type"],
                "expires_at": self._quick_action["expires_at"],
                "remaining_minutes": round(remaining, 1),
                "reason": self._quick_action.get("reason", ""),
                "params": self._quick_action.get("params", {}),
            }

    def set_quick_action(
        self,
        action_type: str,
        duration_minutes: int,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Set a time-limited quick action override.

        Args:
            action_type: One of 'force_charge', 'force_export', 'force_stop'
            duration_minutes: How long the override should last (15, 30, 60)
            params: Optional parameters (e.g., {'target_soc': 80})

        Returns:
            Status dict with expires_at
        """
        valid_types = ["force_charge", "force_export", "force_stop", "force_heat"]
        if action_type not in valid_types:
            raise ValueError(f"Invalid action type: {action_type}. Must be one of {valid_types}")

        if duration_minutes not in [15, 30, 60]:
            raise ValueError(f"Invalid duration: {duration_minutes}. Must be 15, 30, or 60 minutes")

        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)
        expires_at = now + timedelta(minutes=duration_minutes)

        with self._lock:
            self._quick_action = {
                "type": action_type,
                "expires_at": expires_at.isoformat(),
                "reason": f"User activated {action_type} for {duration_minutes} minutes",
                "created_at": now.isoformat(),
                "params": params or {},
            }

        logger.info(
            "Quick action set: %s for %d minutes (expires %s)",
            action_type,
            duration_minutes,
            expires_at.isoformat(),
        )

        return {
            "success": True,
            "type": action_type,
            "duration_minutes": duration_minutes,
            "expires_at": expires_at.isoformat(),
        }

    def clear_quick_action(self) -> dict[str, Any]:
        """Clear any active quick action."""
        with self._lock:
            was_active = self._quick_action is not None
            self._quick_action = None

        if was_active:
            logger.info("Quick action cleared by user")

        return {"success": True, "was_active": was_active}

    def get_active_quick_action(self) -> dict[str, Any] | None:
        """Get the currently active quick action, if any and not expired."""
        return self._get_quick_action_status()

    # --- Pause/Resume (Idle Mode) ---

    @property
    def is_paused(self) -> bool:
        """Check if executor is currently paused."""
        with self._lock:
            return self._paused_at is not None

    def pause(self, duration_minutes: int = 60) -> dict[str, Any]:
        """
        Pause the executor - stops all automated control.

        IMPORTANT: When paused, the executor simply stops making writes to HA entities.
        The inverter REMAINS in its current state (not forced to idle mode).
        This allows the user to manually control devices via HA without interference.

        A reminder notification will be sent after the configured duration.
        """
        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)

        with self._lock:
            if self._paused_at is not None:
                return {
                    "success": False,
                    "error": "Already paused",
                    "paused_at": self._paused_at.isoformat(),
                }

            self._paused_at = now
            self._pause_reminder_sent = False
            self.status.is_paused = True

        logger.info("Executor PAUSED at %s - manual control enabled", now.isoformat())

        # NOTE: We do NOT apply idle mode or any settings when pausing.
        # The inverter stays in its current state, allowing user to manually override.
        # This was an intentional design decision (REV F21).

        return {
            "success": True,
            "paused_at": now.isoformat(),
            "message": "Executor paused - you have full manual control",
        }

    def resume(self, token: str | None = None) -> dict[str, Any]:
        """
        Resume the executor from paused state.

        Args:
            token: Optional security token for webhook-based resume (future use)
        """
        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)

        with self._lock:
            if self._paused_at is None:
                return {"success": False, "error": "Not paused"}

            paused_duration = (now - self._paused_at).total_seconds() / 60
            self._paused_at = None
            self._pause_reminder_sent = False
            self.status.is_paused = False

        logger.info("Executor RESUMED after %.1f minutes paused", paused_duration)

        # Trigger immediate tick to apply scheduled action without waiting
        try:
            # Trigger immediate tick to apply scheduled action without waiting
            try:
                # Issue 0 Fix: Use create_task for async tick execution
                loop = asyncio.get_running_loop()
                task: asyncio.Task[Any] = loop.create_task(self._tick())
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)
                logger.info("Immediate tick scheduled after resume")
            except RuntimeError:
                # If called from a sync context without a loop (unlikely in FastAPI but possible in tests)
                logger.warning("Could not schedule immediate tick: no running event loop")
        except Exception as e:
            logger.warning("Failed to run immediate tick after resume: %s", e)

        return {
            "success": True,
            "resumed_at": now.isoformat(),
            "paused_duration_minutes": round(paused_duration, 1),
            "message": "Executor resumed - action applied immediately",
        }

    def get_pause_status(self) -> dict[str, Any] | None:
        """Get pause status with duration if paused."""
        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)

        with self._lock:
            if self._paused_at is None:
                return None

            duration = (now - self._paused_at).total_seconds() / 60
            return {
                "paused_at": self._paused_at.isoformat(),
                "paused_minutes": round(duration, 1),
                "reminder_sent": self._pause_reminder_sent,
            }

    async def _check_pause_reminder(self) -> None:
        """Check if 30-minute pause reminder should be sent."""
        if not self.config.pause_reminder_minutes:
            return

        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)

        paused_at: datetime | None = None
        with self._lock:
            if self._paused_at is None or self._pause_reminder_sent:
                return

            paused_minutes = (now - self._paused_at).total_seconds() / 60
            if paused_minutes >= self.config.pause_reminder_minutes:
                self._pause_reminder_sent = True
                paused_at = self._paused_at

        # Send reminder notification (outside lock)
        if self.dispatcher and paused_at:
            await self._send_pause_reminder(paused_at)

    async def _send_pause_reminder(self, paused_at: datetime) -> None:
        """Send pause reminder notification with resume action."""
        if not self.dispatcher:
            return

        try:
            message = (
                f"⚠️ Executor has been paused for {self.config.pause_reminder_minutes} minutes. "
                f"Paused since {paused_at.strftime('%H:%M')}."
            )

            # Send via ActionDispatcher
            await self.dispatcher._send_notification(  # type: ignore[protected-access]
                message,
                title="Darkstar Executor Paused",
            )
            logger.info("Pause reminder notification sent")
        except Exception as e:
            logger.error("Failed to send pause reminder: %s", e)

    async def send_notification(
        self, title: str, message: str, data: dict[str, Any] | None = None
    ) -> bool:
        """Send a notification via the configured service."""
        if not self.dispatcher:
            return False

        try:
            await self.dispatcher._send_notification(message, title=title)  # type: ignore[protected-access]
            # If data is provided, we might need a more direct HA call
            # since _send_notification is simplified
            if data and self.ha_client:
                await self.ha_client.send_notification(
                    self.config.notifications.service, title, message, data=data
                )
            return True
        except Exception as e:
            logger.error("Failed to send notification: %s", e)
            return False

    # --- Water Boost ---

    def set_water_boost(self, duration_minutes: int) -> dict[str, Any]:
        """
        Start water heater boost (heat to 65°C for specified duration).

        Args:
            duration_minutes: Duration in minutes (30, 60, or 120)

        Returns:
            Status dict with expires_at
        """
        # Rev O1: Skip if no water heater configured
        if not self._has_water_heater:
            return {
                "success": False,
                "error": "No water heater configured in system profile",
            }

        valid_durations = [30, 60, 120]
        if duration_minutes not in valid_durations:
            raise ValueError(
                f"Invalid duration: {duration_minutes}. Must be one of {valid_durations}"
            )

        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)
        expires_at = now + timedelta(minutes=duration_minutes)

        with self._lock:
            self._water_boost_until = expires_at

        logger.info(
            "Water boost started for %d minutes (until %s)",
            duration_minutes,
            expires_at.isoformat(),
        )

        # Immediately apply the boost — per DEVICE (the legacy no-entity call resolved
        # to the empty global target_entity and silently skipped on ARC15 configs, so
        # the boost button did nothing). The tick re-asserts it for the full duration.
        if self.ha_client and self.dispatcher:
            try:
                loop = asyncio.get_running_loop()
                boost_temp = self.config.water_heater.temp_boost
                devices = self.config.water_heater_devices or []
                if devices:
                    # Per-device: a control-paused device (rent-out hands-off) is skipped
                    # so the boost button cannot turn a renter's tank ON. Per-device
                    # temp overrides win (a 20-40 C spa cannot take the tanks' 70).
                    for dev in devices:
                        dev_boost = (
                            dev.temp_boost if dev.temp_boost is not None else boost_temp
                        )
                        task: asyncio.Task[Any] = loop.create_task(
                            self._apply_water_temp_gated(
                                dev_boost, dev, log_key=f"boost:{dev.id}"
                            )
                        )
                        self._background_tasks.add(task)
                        task.add_done_callback(self._background_tasks.discard)
                else:
                    # Legacy single-heater fallback (no per-device pause).
                    task = loop.create_task(
                        self.dispatcher.set_water_temp(boost_temp, None, bypass_dwell=True)
                    )
                    self._background_tasks.add(task)
                    task.add_done_callback(self._background_tasks.discard)
            except RuntimeError:
                logger.warning("Could not apply water boost: no running event loop")
            except Exception as e:
                logger.error("Failed to apply water boost: %s", e)

        # Emit WebSocket event
        self._emit_water_boost_status(force=True)

        return {
            "success": True,
            "expires_at": expires_at.isoformat(),
            "duration_minutes": duration_minutes,
            "temp_target": self.config.water_heater.temp_boost,
        }

    def clear_water_boost(self) -> dict[str, Any]:
        """Cancel active water boost."""
        with self._lock:
            was_active = self._water_boost_until is not None
            self._water_boost_until = None

        if was_active:
            logger.info("Water boost cancelled by user")
            # Set water temp back to normal — per device (the global target_entity is
            # empty on multi-tank configs, so a single untargeted call is a silent no-op
            # and the cancelled boost would keep heating). Mirror the boost-apply loop.
            if self.dispatcher:
                try:
                    # Schedule async water temp setting
                    loop = asyncio.get_running_loop()
                    off_temp = self.config.water_heater.temp_off
                    devices = self.config.water_heater_devices or []
                    if devices:
                        # Per-device: a control-paused device (rent-out hands-off) is
                        # skipped so a boost-cancel cannot turn a renter's tank OFF.
                        # Per-device temp overrides win (the spa's OFF is 20, not 40).
                        for dev in devices:
                            dev_off = (
                                dev.temp_off if dev.temp_off is not None else off_temp
                            )
                            task: asyncio.Task[Any] = loop.create_task(
                                self._apply_water_temp_gated(
                                    dev_off, dev, log_key=f"clearboost:{dev.id}"
                                )
                            )
                            self._background_tasks.add(task)
                            task.add_done_callback(self._background_tasks.discard)
                    else:
                        # Legacy single-heater fallback (no per-device pause).
                        task = loop.create_task(
                            self.dispatcher.set_water_temp(off_temp, None, bypass_dwell=True)
                        )
                        self._background_tasks.add(task)
                        task.add_done_callback(self._background_tasks.discard)
                except RuntimeError:
                    logger.warning("Could not reset water temp: no running event loop")
                except Exception as e:
                    logger.error("Failed to reset water temp: %s", e)

            # Emit WebSocket event
            self._emit_water_boost_status(force=True)

        return {"success": True, "was_active": was_active}

    def _water_boost_active(self) -> bool:
        """Whether a manual water boost is currently in force (expiry-aware)."""
        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)
        with self._lock:
            if self._water_boost_until is None:
                return False
            if now >= self._water_boost_until:
                self._water_boost_until = None
                return False
            return True

    def get_water_boost_status(self) -> dict[str, Any] | None:
        """Get water boost status with remaining time."""
        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)

        with self._lock:
            if self._water_boost_until is None:
                return None

            if now >= self._water_boost_until:
                # Expired
                self._water_boost_until = None
                return None

            remaining_seconds = int((self._water_boost_until - now).total_seconds())
            return {
                "expires_at": self._water_boost_until.isoformat(),
                "remaining_seconds": remaining_seconds,
                "temp_target": self.config.water_heater.temp_boost,
            }

    def _emit_water_boost_status(self, force: bool = False) -> None:
        """Emit water boost status via WebSocket if changed or forced."""
        from backend.core.websockets import ws_manager

        current_status = self.get_water_boost_status()

        # Build event payload
        if current_status:
            payload = {
                "active": True,
                "expires_at": current_status["expires_at"],
                "remaining_seconds": current_status["remaining_seconds"],
            }
        else:
            payload = {"active": False, "expires_at": None, "remaining_seconds": 0}

        # Check if status changed or periodic broadcast needed
        status_changed = self._last_boost_state != payload
        now = time.time()
        periodic_broadcast_due = (now - self._last_boost_broadcast) >= 30.0

        if status_changed or force or periodic_broadcast_due:
            try:
                ws_manager.emit_sync("water_boost_updated", payload)
                self._last_boost_state = payload.copy()
                self._last_boost_broadcast = now
                logger.debug(f"Water boost status emitted: {payload}")
            except Exception as e:
                logger.warning(f"Failed to emit water boost status: {e}")

    def start(self) -> None:
        """Start the executor loop in a background thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("Executor already running")
            return

        self._stop_event.clear()
        self.last_inactive_at = datetime.now(pytz.UTC)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Executor started (interval: %ds)", self.config.interval_seconds)

    def stop(self) -> None:
        """Stop the executor loop."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
            logger.info("Executor stopped")

    async def run_once(self) -> dict[str, Any]:
        """
        Run a single execution tick synchronously.

        Returns the execution result.
        """
        if not self.ha_client and not self.init_ha_client():
            return {"success": False, "error": "Failed to initialize HA client"}

        return await self._tick()

    def _run_loop(self) -> None:
        """Main execution loop running in background thread."""
        try:
            asyncio.run(self._async_run_loop_with_shared_ha_client())
        except Exception as e:
            logger.exception("Fatal error in executor background loop: %s", e)

    async def _async_run_loop_with_shared_ha_client(self) -> None:
        """Run the loop with a shared HA httpx client, closed when the loop stops."""
        from backend.core.ha_client import close_ha_http_client, enable_shared_ha_http_client

        enable_shared_ha_http_client()
        try:
            await self._async_run_loop()
        finally:
            try:
                await close_ha_http_client()
            except Exception as e:
                logger.warning("Failed to close executor's shared HA HTTP client: %s", e)

    async def _publish_heartbeat(self, tick_start: datetime) -> None:
        """Tell HA that this tick reached the inverter dispatch.

        The HA dead-man used to key on sensor.darkstar_savings_today, which the
        cycle publisher writes from the web server's event loop — it stays fresh
        with this thread dead, paused, disabled or failing every tick. This sensor
        is written only from here and only after dispatcher.execute() returned, so
        its age is the age of the last tick that actually commanded the inverter.
        The state is the tick time, so it changes (and last_updated moves) each tick.

        Manual override also publishes it (attribute manual: true): the executor is
        alive and its fuse relief is running, and the two HA watchdogs keyed on this
        sensor would otherwise fire on a deliberate manual session — the R2 dead-man
        (automation.darkstar_dead_man_ems_aterstallning, > 20 min) would flip the
        human's "Forced mode" back to self-consumption, and the EV watchdog
        (automation.darkstar_ev_laddvakt_vid_dod_add_on_sakring, > 10 min) would clamp
        Easee 6 A / Tesla 5 A.
        """
        if not self._dispatched_this_tick or not self.ha_client:
            return
        try:
            await self.ha_client.set_state(
                HEARTBEAT_ENTITY,
                tick_start.isoformat(timespec="seconds"),
                {
                    "friendly_name": "Darkstar executor heartbeat",
                    "device_class": "timestamp",
                    "icon": "mdi:heart-pulse",
                    "shadow_mode": bool(self.config.shadow_mode),
                    # On manual override the tick ran only the downward-only safety
                    # layers (fuse relief); the inverter was NOT commanded.
                    "manual": bool(self._manual_override_seen),
                },
            )
        except Exception:
            logger.debug("Heartbeat publish failed", exc_info=True)

    async def _reload_config_or_keep(self) -> None:
        """Reload config; on ANY failure keep running on the previous one.

        This call sits at the top of the background loop. An exception here used to
        end the loop for good — one blank numeric field saved from Settings, or the
        file being momentarily absent during an SMB save, and the executor thread
        was gone until the add-on restarted, with nothing but one log line. The
        error is reported once per distinct message and again when it clears.
        """
        try:
            self.reload_config()
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if msg != self._config_reload_error:
                self._config_reload_error = msg
                logger.error(
                    "Config reload failed — keeping the previous configuration: %s", msg
                )
                if self.dispatcher:
                    try:
                        await self.dispatcher.notify_error(
                            "Config kunde inte läsas in; Darkstar kör vidare på den "
                            f"förra konfigurationen. {msg}"
                        )
                    except Exception:
                        logger.debug("Config-reload notification failed", exc_info=True)
            return
        if self._config_reload_error is not None:
            logger.info("Config reload recovered (was: %s)", self._config_reload_error)
            self._config_reload_error = None

    async def _async_run_loop(self) -> None:
        """Async implementation of the background loop."""
        tz = pytz.timezone(self.config.timezone)
        logger.info("Executor background loop started (async)")

        # Initialize HA client inside the async loop (not in main thread)
        if not self.ha_client and not self.init_ha_client():
            logger.error("Failed to initialize HA client, executor shutting down")
            return

        try:
            while not self._stop_event.is_set():
                # Reload config to get latest settings
                await self._reload_config_or_keep()

                # Check if enabled
                if not self.config.enabled:
                    logger.debug("Executor disabled in config, sleeping")
                    self.status.last_skip_reason = "disabled_in_config"
                    self.last_inactive_at = datetime.now(pytz.UTC)
                    await asyncio.sleep(10)  # Check every 10s
                    continue

                # Check if paused
                if self.is_paused:
                    logger.debug("Executor paused, sleeping")
                    self.status.last_skip_reason = "paused_by_user"
                    self.last_inactive_at = datetime.now(pytz.UTC)
                    await asyncio.sleep(10)
                    continue

                # Calculate next run time
                now = datetime.now(tz)
                next_run = self._compute_next_run(now)
                self.status.next_run_at = next_run

                # Wait until next run time
                wait_seconds = (next_run - now).total_seconds()
                if wait_seconds > 1:  # Only wait if more than 1s
                    logger.debug(
                        "Waiting %.1fs until next run at %s",
                        wait_seconds,
                        next_run.isoformat(),
                    )
                    # Async wait with check for stop event
                    # We can't easily "wait on event" in async without an async event
                    # So we sleep in chunks or just sleep.
                    # Since _stop_event is threading.Event, we can't await it directly.
                    # We'll just sleep. If stop event is set, loop checks at top.
                    # To be more responsive, we could sleep in small increments, but
                    # strictly sticking to asyncio.sleep is fine for now.

                    # Correction: We should check stop_event periodically if wait is long
                    # But since we are inside asyncio.run(), the threading event set from outside
                    # is the signaling mechanism.

                    # Let's use a small loop for responsiveness
                    end_wait = time.time() + wait_seconds
                    while time.time() < end_wait:
                        if self._stop_event.is_set():
                            return
                        sleep_time = min(1.0, end_wait - time.time())
                        await asyncio.sleep(sleep_time)

                    # Re-check current time after waiting
                    now = datetime.now(tz)

                # Prevent double execution - check if we ran recently
                if self.status.last_run_at:
                    try:
                        last_run = self.status.last_run_at
                        # Skip if we ran within the last interval minus a buffer
                        min_interval = self.config.interval_seconds - 30  # 30s buffer
                        seconds_since_last = (now - last_run).total_seconds()
                        if seconds_since_last < min_interval:
                            logger.debug(
                                "Skipping - already ran %.0fs ago (min interval: %ds)",
                                seconds_since_last,
                                min_interval,
                            )
                            self.status.last_run_status = "skipped"
                            self.status.last_skip_reason = "already_ran_recently"
                            # Don't tight-loop - wait until next boundary
                            continue  # Will recalculate next_run on next iteration
                    except Exception as e:
                        logger.debug("Could not parse last_run_at: %s", e)

                # Execute tick
                try:
                    tick_start = datetime.now(tz)
                    logger.info("Executing scheduled tick at %s", tick_start.isoformat())
                    client = getattr(self, "ha_client", None)
                    if client is not None and hasattr(client, "http_stats_reset"):
                        client.http_stats_reset()

                    # The Core Fix: await the async tick
                    self._dispatched_this_tick = False
                    await self._tick()
                    await self._publish_heartbeat(tick_start)

                    tick_duration = (datetime.now(tz) - tick_start).total_seconds()

                    # Rev PERF2: Performance Logging — now with ATTRIBUTION. A bare
                    # duration told us ticks were slow but not why, which is how we spent
                    # 8 days unable to say whether the cost was HA round-trips or our own
                    # compute. Every tick reports the split; only genuinely slow ones warn.
                    calls, http_s = (0, 0.0)
                    client = getattr(self, "ha_client", None)
                    if client is not None and hasattr(client, "http_stats"):
                        calls, http_s = client.http_stats()
                    detail = (
                        f"{tick_duration:.2f}s ({calls} HA calls, {http_s:.2f}s in HTTP, "
                        f"{max(0.0, tick_duration - http_s):.2f}s compute)"
                    )
                    threshold = float(getattr(self.config, "slow_tick_threshold_s", 20.0))
                    if tick_duration > threshold:
                        logger.warning(
                            "\u26a0\ufe0f SLOW TICK: %s (threshold %.0fs)", detail, threshold
                        )
                    else:
                        logger.info("Tick completed in %s", detail)
                except Exception as e:
                    logger.exception("Executor tick failed: %s", e)
                    self.status.last_run_status = "error"
                    self.status.last_error = str(e)

                # No fixed sleep - next iteration will calculate proper wait time
                # This eliminates drift and ensures alignment to interval boundaries
        finally:
            for task in list(self._background_tasks):
                task.cancel()
            if self._background_tasks:
                await asyncio.gather(*self._background_tasks, return_exceptions=True)
            if self.ha_client:
                try:
                    await self.ha_client.close()
                    logger.info("HA client session closed")
                except Exception:
                    logger.warning("Failed to close HA client session", exc_info=True)

        logger.info("Executor background loop stopped")

    def _compute_next_run(self, now: datetime) -> datetime:
        """Compute the next execution time: interval boundary PLUS a phase offset.

        The offset is the whole point. Firing on the exact boundary put every tick in a
        dead heat with everything else on this box that runs on whole minutes and whole
        hours, and the read timeouts clustered on the hour accordingly. Spacing between
        ticks is unchanged — only the phase moves — so nothing downstream that reasons
        about cadence is affected.
        """
        interval = self.config.interval_seconds
        offset = float(getattr(self.config, "tick_offset_seconds", 0.0) or 0.0)
        # An offset at or beyond one interval is just a later boundary; fold it back so a
        # mis-set value can never stall the loop or collapse the spacing.
        offset = max(0.0, offset) % interval

        # Align to interval boundaries (e.g., on the 5-minute mark)
        epoch = datetime(2000, 1, 1, tzinfo=now.tzinfo)
        elapsed = (now - epoch).total_seconds()
        intervals_passed = elapsed // interval
        next_boundary = epoch + timedelta(seconds=(intervals_passed + 1) * interval)
        next_run = next_boundary + timedelta(seconds=offset)

        # The offset can put the CURRENT boundary's slot still ahead of us; take it
        # rather than idling a whole interval.
        candidate = next_boundary - timedelta(seconds=interval) + timedelta(seconds=offset)
        if candidate > now:
            next_run = candidate

        return next_run

    async def _device_control_paused(
        self,
        entities: list[str],
        log_key: str,
        log_name: str,
        cache: dict[str, bool],
    ) -> bool:
        """Per-device control-pause gate (rent-out hands-off) with once-per-episode log.

        Returns True when the device should be LEFT ALONE — the caller must skip ALL
        actuation for it (plan, boost, and forced OFF alike), leaving whatever state a
        human set. Fail-safe: an unreadable pause entity reads as NOT paused so a glitch
        never strands a device. The INFO line fires once per pause episode; it re-arms
        when the device becomes unpaused again.
        """
        if not self.dispatcher:
            return False
        paused_via = await self.dispatcher.control_pause_entity(entities, cache)
        if paused_via is not None:
            now = time.time()
            last = self._control_pause_logged.get(log_key)
            if last is None or (now - last) >= _CONTROL_PAUSE_RELOG_S:
                self._control_pause_logged[log_key] = now
                logger.info(
                    "%s control paused via %s - leaving manual%s",
                    log_name,
                    paused_via,
                    "" if last is None else f" (still paused after {(now - last) / 3600.0:.0f} h)",
                )
            return True
        # Episode ended: allow a future pause on this device to log again immediately.
        self._control_pause_logged.pop(log_key, None)
        return False

    async def _apply_water_temp_gated(
        self, temp: int, device: Any, *, log_key: str
    ) -> None:
        """Set a water device's temp UNLESS it is control-paused (rent-out hands-off).

        Used by the manual boost apply/cancel paths (the _tick loops gate inline). A
        paused device is left exactly as the human set it — boost neither forces it ON
        nor does a cancel force it OFF.
        """
        if self.dispatcher is None:
            return
        if device.control_pause_entities and await self._device_control_paused(
            device.control_pause_entities, log_key, str(device.id), {}
        ):
            return
        await self.dispatcher.set_water_temp(temp, device.target_entity, bypass_dwell=True)

    async def _tick(self) -> dict[str, Any]:
        """Run one tick, unless one is already running.

        The background loop is not the only caller: "run now" and resume from the
        API tick from the web server's thread. Two ticks at once share the dwell
        latches, the servo state and the inverter mode write, so the second one is
        refused rather than queued — the scheduled tick is at most a minute away.
        """
        if not self._tick_lock.acquire(blocking=False):
            logger.warning("Tick skipped: another tick is still running")
            return {
                "success": False,
                "executed_at": datetime.now(pytz.timezone(self.config.timezone)).isoformat(),
                "actions": [{"type": "skip", "reason": "tick_in_progress"}],
                "error": "tick already running",
            }
        try:
            return await self._tick_inner()
        finally:
            self._tick_lock.release()

    async def _tick_inner(self) -> dict[str, Any]:
        """
        Execute one tick of the executor loop.

        This is the core logic:
        1. Check automation toggle
        2. Load current slot from schedule.json
        3. Gather system state
        4. Evaluate overrides
        5. Make controller decision
        6. Execute actions
        7. Log execution
        """
        start_time = time.time()
        tz = pytz.timezone(self.config.timezone)
        now = datetime.now(tz)
        now_iso = now.isoformat()

        logger.info("Executor tick started at %s", now_iso)
        self.status.last_run_at = now

        result: dict[str, Any] = {
            "success": True,
            "executed_at": now_iso,
            "slot_start": None,
            "actions": [],
            "override": None,
            "error": None,
        }

        try:
            # 0. Check pause state first
            if self.is_paused:
                # Rev update: Do NOT re-apply idle mode here.
                # Only apply it once when pause() is called.
                # This allows the user to manually control devices while paused.
                logger.debug("Executor is PAUSED - skipping tick")
                await self._check_pause_reminder()

                self.status.last_run_status = "skipped"
                self.status.last_skip_reason = "paused_idle_mode"
                result["success"] = True
                result["actions"] = [{"type": "skip", "reason": "paused_idle_mode"}]
                return result

            # 1. Check automation toggle (Rev O1)
            if self.config.automation_toggle_entity and self.ha_client:
                toggle_state = await self.ha_client.get_state_value(
                    self.config.automation_toggle_entity
                )
                if toggle_state and toggle_state.lower() != "on":
                    logger.warning(
                        "Executor skip: Automation toggle (%s) is %s",
                        self.config.automation_toggle_entity,
                        toggle_state,
                    )
                    self.status.last_run_status = "skipped"
                    self.status.last_skip_reason = f"automation_toggle_off ({toggle_state})"
                    return {
                        "success": True,
                        "executed_at": now_iso,
                        "actions": [
                            {
                                "type": "skip",
                                "reason": "automation_disabled",
                                "message": (
                                    f"Toggle {self.config.automation_toggle_entity} "
                                    f"is {toggle_state}"
                                ),
                            }
                        ],
                    }

            self.status.last_skip_reason = None  # Reset if we proceed

            # 2. Load current slot from schedule.json
            slot, slot_start = self._load_current_slot(now)
            plan_age_s = await self._check_plan_age(now)
            # Opt-in plan-age cutoff: a plan past executor.max_plan_age_minutes is
            # dropped for this tick (PLAN_STALE safe mode, see OverrideEvaluator).
            plan_stale_reason = await self._apply_plan_age_cutoff(plan_age_s)
            if plan_stale_reason is not None:
                slot, slot_start = None, None
            result["slot_start"] = slot_start

            if slot:
                self.status.current_slot = slot_start
            elif plan_stale_reason is None:
                logger.warning("No valid slot found for current time")

            # 3. Gather system state
            state = await self._gather_system_state()
            state.plan_stale_reason = plan_stale_reason
            state.min_soc_latched = self._min_soc_latch.update(
                state, self.config.controller.min_soc_release_margin_percent
            )
            self._last_system_state = state
            # A human on manual owns the hardware: no inverter, water, sink,
            # cyclic-load or EV-raising writes this tick; only the downward-only fuse
            # relief runs. Telemetry, the decision journal, the execution record and
            # the heartbeat continue. See _manual_override_tick for the contract.
            skip_writes = getattr(state, "manual_override_active", False) is True
            await self._note_manual_override_transition(skip_writes)

            # Emit live metrics for UI sparklines (Rev E1)
            try:
                from backend.events import emit_live_metrics

                emit_live_metrics(
                    {
                        "soc": state.current_soc_percent,
                        "pv_kw": state.current_pv_kw,
                        "load_kw": state.current_load_kw,
                        "grid_import_kw": state.current_import_kw,
                        "grid_export_kw": state.current_export_kw,
                        "work_mode": state.current_work_mode,
                        "grid_charging": state.grid_charging_enabled,
                        "timestamp": now_iso,
                    }
                )
            except Exception as e:
                logger.debug("Failed to emit live metrics: %s", e)

            # Update state with slot validity
            state.slot_exists = slot is not None
            state.slot_valid = slot is not None

            # 4. Check for active Quick Action OR Water Boost
            quick_action = self._get_quick_action_status()
            water_boost = self.get_water_boost_status()

            if quick_action:
                # Quick action takes priority
                from .override import OverrideResult, OverrideType

                action_type = quick_action["type"]
                actions = {}

                if action_type == "force_charge":
                    target_soc = quick_action.get("params", {}).get("target_soc", 100)
                    actions = {
                        "soc_target": int(target_soc),
                    }
                elif action_type == "force_export":
                    actions = {}
                elif action_type == "force_stop":
                    actions = {
                        "soc_target": 10,
                        "water_temp": self.config.water_heater.temp_off,
                    }
                elif action_type == "force_heat":
                    actions = {
                        "water_temp": self.config.water_heater.temp_boost,
                    }

                override = OverrideResult(
                    override_needed=True,
                    override_type=OverrideType(action_type),
                    priority=9.5,  # High priority, just below emergency
                    reason=quick_action.get("reason", f"User quick action: {action_type}"),
                    actions=actions,
                )
            elif water_boost:
                # A manual water boost is never cancelled or refused based on SoC:
                # the FORCE_HEAT override runs in idle (no battery discharge), so
                # the boost heats from PV or grid and a low-battery guard protected
                # nothing - it only switched the boost off.
                from .override import OverrideResult, OverrideType

                # Same idle floor hold slots write (the plan's soc_target); without
                # a plan slot, hold the current charge (never below min_soc).
                if slot is not None:
                    boost_soc_target = slot.soc_target
                else:
                    battery_cfg = self._full_config.get("battery", {})
                    min_soc = float(battery_cfg.get("min_soc_percent", 10.0))
                    boost_soc_target = max(round(state.current_soc_percent), round(min_soc))
                override = OverrideResult(
                    override_needed=True,
                    override_type=OverrideType.FORCE_HEAT,
                    priority=8.0,
                    reason=f"Water Boost active until {water_boost['expires_at']}",
                    actions={
                        "soc_target": boost_soc_target,
                        "water_temp": self.config.water_heater.temp_boost,
                    },
                )
            else:
                # Normal override evaluation
                # Read override thresholds from config (with sensible defaults)
                battery_cfg = self._full_config.get("battery", {})

                override = evaluate_overrides(
                    state,
                    slot,
                    config={
                        # min_soc_floor: triggers emergency charge when SoC drops BELOW this
                        "min_soc_floor": float(battery_cfg.get("min_soc_percent", 10.0)),
                        "water_temp_boost": self.config.water_heater.temp_boost,
                        "water_temp_max": self.config.water_heater.temp_max,
                        "water_temp_off": self.config.water_heater.temp_off,
                    },
                )

            self.status.override_active = override.override_needed
            self.status.override_type = (
                override.override_type.value if override.override_needed else None
            )

            # Issue 3 fix: Only notify on override state transitions
            current_override_type = (
                override.override_type.value if override.override_needed else None
            )

            if override.override_needed:
                logger.info(
                    "Override active: %s - %s",
                    override.override_type.value,
                    override.reason,
                )
                result["override"] = {
                    "type": override.override_type.value,
                    "reason": override.reason,
                    "priority": override.priority,
                }
                # Only send notification on state transition (not every tick).
                # Manual override has its own enter/leave notice
                # (_note_manual_override_transition) — not a second one here.
                if (
                    current_override_type != self._last_override_type
                    and self.dispatcher
                    and current_override_type != "manual_override"
                ):
                    await self.dispatcher.notify_override(
                        override.override_type.value, override.reason
                    )
                    logger.info("Override notification sent (state transition)")

            # Update state tracking
            self._last_override_type = current_override_type

            # 5. Make controller decision
            if slot is None:
                slot = SlotPlan()  # Use defaults if no slot

            # REV K25 Phase 5 + REV F76: EV Charging Logic with Actual Power Monitoring
            ev_charging_kw = slot.ev_charging_kw if slot else 0.0
            scheduled_ev_charging = ev_charging_kw > 0.1 if ev_charging_kw else False

            # REV F76 Phase 2: Get actual EV power from disaggregator
            actual_ev_power_kw: float = 0.0
            if self._has_ev_charger:
                try:
                    # Update load readings and get total EV power
                    await self._load_disaggregator.update_current_power()
                    actual_ev_power_kw = self._load_disaggregator.get_total_ev_power()
                    # REV F76 Phase 5 (Issue 1): Reset fail-safe flag on success
                    if self._ev_power_fetch_failed:
                        self._ev_power_fetch_failed = False
                        logger.info("EV power monitoring restored - fail-safe deactivated")
                except Exception as e:
                    # REV F76 Phase 5 (Issue 1): Fail-safe - block discharge on error
                    if not self._ev_power_fetch_failed:
                        logger.warning(
                            "EV power monitoring failed: %s - Fail-safe activated (blocking discharge)",
                            e,
                        )
                        self._ev_power_fetch_failed = True
                    actual_ev_power_kw = float("inf")  # Fail-safe: assume EV charging

            # Rev EVFIX: Separate switch control from source isolation
            actual_ev_charging: bool = actual_ev_power_kw > 0.1
            # Source isolation: Block discharge for both scheduled AND actual charging
            ev_should_charge_block: bool = scheduled_ev_charging or actual_ev_charging

            # Preserve original slot before EV source isolation may overwrite discharge_kw
            original_slot = slot
            ev_isolation_reason: str | None = None
            ev_charge_failed = False

            # Source Isolation: Block battery discharge when EV charging
            if ev_should_charge_block and self._has_battery:
                # Rev EVFIX: Updated logging to distinguish switch control vs source isolation
                if not self._ev_detected_last_tick:
                    # State transition: EV started charging
                    if self._ev_power_fetch_failed:
                        logger.warning(
                            "EV isolation active (fail-safe mode due to sensor failure) - Blocking battery discharge"
                        )
                    elif actual_ev_charging and not scheduled_ev_charging:
                        logger.info(
                            "EV charging detected: %.2f kW (not in schedule) - Source isolation active (blocking discharge), switch remains OFF",
                            actual_ev_power_kw,
                        )
                    else:
                        logger.info(
                            "EV charging active: %.1f kW scheduled, %.2f kW actual - Source isolation: Blocking battery discharge",
                            ev_charging_kw,
                            actual_ev_power_kw,
                        )
                    self._ev_detected_last_tick = True

                # Block battery → EV flow. ev_isolation is what actually does it
                # (Controller._follow_plan forces idle); discharge_kw=0 is kept for
                # the execution record and the A-profile paths.
                slot = isolate_slot_for_ev(slot)

                # EV charge failure detection: track ticks with zero actual power.
                # Gated on an actuation path existing: with EV value ladders configured the
                # planner produces real EV slots for chargers that nothing executes yet
                # (planner switch_entity empty by design, servo bridge not live) — those are
                # advisory plans, not failures, and would otherwise fire error notifications
                # every planned block all night (alert fatigue on the channel that guards
                # real failures).
                if (
                    scheduled_ev_charging
                    and not actual_ev_charging
                    and not skip_writes  # on manual nothing commands the charger
                    and not self._ev_power_fetch_failed
                    and self._ev_plan_actuation_possible()
                    and not self._ev_plan_intentionally_suppressed()
                    and not self._ev_power_reading_stale()
                ):
                    self._ev_zero_power_ticks += 1
                elif actual_ev_charging:
                    self._ev_zero_power_ticks = 0

                if self._ev_zero_power_ticks >= 5 and not self._ev_failure_notified:
                    error_msg = (
                        f"EV charge failure: {ev_charging_kw:.1f}kW scheduled, "
                        f"{actual_ev_power_kw:.2f}kW actual for {self._ev_zero_power_ticks} consecutive ticks"
                    )
                    logger.warning(error_msg)
                    if self.dispatcher:
                        await self.dispatcher.notify_error(error_msg)
                    self._ev_failure_notified = True
                    ev_charge_failed = True

                # Set isolation reason for execution record
                actual_for_reason = actual_ev_power_kw if not self._ev_power_fetch_failed else 0.0
                ev_isolation_reason = f"EV source isolation: {ev_charging_kw:.1f}kW scheduled, {actual_for_reason:.2f}kW actual"
            else:
                # REV F76 Phase 5 (Issue 4): Smart state-based logging
                if self._ev_detected_last_tick and not self._ev_power_fetch_failed:
                    # State transition: EV stopped charging
                    # Note: Skip if in fail-safe mode (sensor failure, not actual EV)
                    logger.info(
                        "EV charging ended - Source isolation: Resuming normal battery operation"
                    )
                self._ev_detected_last_tick = False

                # Reset EV failure detection when EV slot ends
                self._ev_zero_power_ticks = 0
                self._ev_failure_notified = False

            decision = make_decision(
                slot,
                state,
                override if override.override_needed else None,
                self.config.controller,
                self.config.inverter,
                self.config.water_heater,
                self.config.water_heater_devices,
                self.inverter_profile,
            )

            self.status.last_action = decision.reason
            self._journal_decision(decision, slot, slot_start, state, now)

            # Control EV Charger Switch (per-device)
            if self._has_ev_charger and self.config.ev_chargers and not skip_writes:
                await self._control_ev_charger(original_slot, now)

            # 6. Execute actions
            action_results: list[ActionResult] = []
            if skip_writes:
                action_results.append(await self._manual_override_tick(decision, original_slot))
                # Downward-only safety layers stay armed (fuse relief of charger
                # current; balancer EV caps). Never raises, never starts anything.
                safety_ok = True
                try:
                    safety_results = await self._manual_safety_tick(decision)
                    safety_ok = all(r.success for r in safety_results)
                    action_results.extend(safety_results)
                except Exception as safety_exc:
                    safety_ok = False
                    action_results.append(
                        self._isolated_failure(
                            "manual_safety", None, safety_exc, "Manual-mode fuse relief"
                        )
                    )
                # Alive and guarding: publish the heartbeat (manual: true) so the HA
                # dead-man watchdogs do not undo a deliberate manual session. NOT when
                # the fuse relief failed this tick: then the executor is not guarding,
                # and a run of such ticks must let the HA EV watchdog step in.
                if safety_ok:
                    self._dispatched_this_tick = True
                else:
                    logger.warning(
                        "Manual override: fuse relief failed this tick — heartbeat "
                        "withheld so the HA watchdogs can act if it persists"
                    )
                await self._check_manual_reminder()
                result["actions"] = [
                    {
                        "type": r.action_type,
                        "success": r.success,
                        "message": r.message,
                        "skipped": r.skipped,
                        "error_details": r.error_details,
                    }
                    for r in action_results
                ]
            elif self.dispatcher:
                # Per-tick control-pause cache (rent-out hands-off): each input_boolean
                # is read at most once per tick even when shared across devices — the
                # villavagn master toggle gates both the VVB and the AC sink.
                pause_cache: dict[str, bool] = {}
                # REV UI11 Phase 7: Execute async actions
                try:
                    # Bound before the water chain: the cyclic-load loop below reads
                    # it, and that loop runs whether or not any water branch was taken
                    # (a site can have pumps and no tanks) — bound INSIDE the water
                    # branch, where it used to live, the pumps-only case is a NameError.
                    water_ctx: dict[str, Any] | None = None

                    # Control Water Heater Temperature (per-device)
                    if self._has_water_heater:
                        # Manual boost outranks the plan and is RE-ASSERTED every tick
                        # for its whole duration. It used to be a one-shot apply at
                        # activation that the very next tick's plan (temp_off) undid
                        # within 60 s — an "override" that never survived a minute.
                        boost_active = self._water_boost_active()

                        if boost_active and self.config.water_heater_devices:
                            # A human asking for hot water still must not overload
                            # the main fuse or a shared sub-feed. Boost used to turn
                            # EVERY heater on at once, ahead of the fuse shed and the
                            # load groups (spa + villavagn tank: 3.4 kW in a 2.3 kW
                            # group, 14 A on a 10 A-guarded phase).
                            boost_ctx: dict[str, Any] | None = None
                            if any(
                                getattr(d, "fuse_shed", False)
                                for d in self.config.water_heater_devices
                            ):
                                try:
                                    boost_ctx = await self._water_energy_ctx(
                                        state, slot.export_price_sek_kwh if slot else None
                                    )
                                except Exception as ctx_exc:
                                    logger.warning(
                                        "Water boost: fuse context unreadable (%s)", ctx_exc
                                    )
                            group_used_kw: dict[str, float] = {}
                            for device in self.config.water_heater_devices:
                                # Exception-isolated per device, like the sink rungs:
                                # one tank's failure must not abort its siblings, the
                                # cyclic loads, or the controllers further down the
                                # block. The failed ActionResult stays loud via
                                # recent_errors + the ws broadcast.
                                try:
                                    # A control-paused device is hands-off: boost must
                                    # NOT force it ON either — leave it to the human.
                                    if await self._device_control_paused(
                                        device.control_pause_entities,
                                        f"water:{device.id}",
                                        device.id,
                                        pause_cache,
                                    ):
                                        continue
                                    # "Boost" and "off" are per device: the spa's
                                    # bridge runs 20-40, so the global 70 is out of
                                    # its range (and the global 40 is its maximum).
                                    boost_temp = (
                                        device.temp_boost
                                        if device.temp_boost is not None
                                        else self.config.water_heater.temp_boost
                                    )
                                    boost_off = (
                                        device.temp_off
                                        if device.temp_off is not None
                                        else self.config.water_heater.temp_off
                                    )
                                    blocked = self._boost_blocked(
                                        device, boost_ctx, group_used_kw
                                    )
                                    if blocked:
                                        logger.warning(
                                            "Water boost skipped for %s: %s", device.id, blocked
                                        )
                                    water_result = await self.dispatcher.set_water_temp(
                                        int(boost_off if blocked else boost_temp),
                                        device.target_entity,
                                        bypass_dwell=True,
                                    )
                                except Exception as water_exc:
                                    water_result = self._isolated_failure(
                                        f"water:{device.id}",
                                        device.target_entity,
                                        water_exc,
                                        f"Water {device.id} boost",
                                    )
                                action_results.append(water_result)
                        elif boost_active and getattr(
                            self.config.water_heater, "target_entity", None
                        ):
                            try:
                                water_result = await self.dispatcher.set_water_temp(
                                    self.config.water_heater.temp_boost,
                                    bypass_dwell=True,
                                )
                            except Exception as water_exc:
                                water_result = self._isolated_failure(
                                    "water_temp",
                                    cast(
                                        "str | None",
                                        getattr(
                                            self.config.water_heater,
                                            "target_entity",
                                            None,
                                        ),
                                    ),
                                    water_exc,
                                    "Water boost (legacy)",
                                )
                            action_results.append(water_result)
                        elif override.override_needed and self.config.water_heater_devices:
                            # An active override (safety slot-failure-fallback / force_stop)
                            # forces water OFF but leaves decision.water_temps empty, so the
                            # per-device plan branch below is skipped and the legacy branch
                            # targets the empty global entity — a silent no-op on multi-tank
                            # configs (the heaters keep running). Route the override's water
                            # decision through the per-device path so EVERY tank is actually
                            # actuated, bypassing the dwell for an immediate forced OFF.
                            for device in self.config.water_heater_devices:
                                # Exception-isolated per device (see the boost loop).
                                try:
                                    # A control-paused device is hands-off: even a
                                    # safety forced-OFF must not command it — leave
                                    # it to the human.
                                    if await self._device_control_paused(
                                        device.control_pause_entities,
                                        f"water:{device.id}",
                                        device.id,
                                        pause_cache,
                                    ):
                                        continue
                                    # The override carries ONE global off-temp, but
                                    # "off" is per-device: the tanks run 60 and rest
                                    # at 40, while the spa's bridge maps its whole
                                    # 20-40 scale onto heat — so the global 40 would
                                    # command the spa to MAXIMUM heat at 1.8 kW, at
                                    # any price, for the length of a planner outage.
                                    # A safety forced-OFF must mean off on every
                                    # appliance, so prefer the device's own temp_off.
                                    off_temp = decision.water_temp
                                    dev_off = getattr(device, "temp_off", None)
                                    if dev_off is not None:
                                        off_temp = dev_off
                                    water_result = await self.dispatcher.set_water_temp(
                                        off_temp,
                                        device.target_entity,
                                        bypass_dwell=True,
                                    )
                                except Exception as water_exc:
                                    water_result = self._isolated_failure(
                                        f"water:{device.id}",
                                        device.target_entity,
                                        water_exc,
                                        f"Water {device.id} forced-off",
                                    )
                                action_results.append(water_result)
                        elif decision.water_temps and self.config.water_heater_devices:
                            # New multi-device format: control each heater independently.
                            # Build #16: also feed the block-commit latch — the planned
                            # block length (to hold ON across a mid-block plan flip) and
                            # the measured heated_today + daily floor (over-heat guard).
                            heated_today_map = await self._heated_today_by_device()
                            min_kwh_map = {
                                str(wh.get("id", "")): float(
                                    wh.get("min_kwh_per_day", 0.0) or 0.0
                                )
                                for wh in cast(
                                    "list[dict[str, Any]]",
                                    self._full_config.get("water_heaters", []),
                                )
                            }
                            # Grid / battery / price / vacation, read once for all tanks.
                            needs_ctx = any(
                                getattr(d, "idle_hold", False)
                                or getattr(d, "surplus_boost", False)
                                or _bathing_enabled(d)
                                for d in self.config.water_heater_devices
                            )
                            try:
                                water_ctx = (
                                    await self._water_energy_ctx(
                                        state, slot.export_price_sek_kwh
                                    )
                                    if needs_ctx
                                    else None
                                )
                            except Exception as ctx_exc:
                                # Degrade, don't die: without the ctx the boost /
                                # idle-hold / fuse extras stand down for one tick,
                                # but the PLANNED temperatures below still actuate.
                                water_ctx = None
                                action_results.append(
                                    self._isolated_failure(
                                        "water:energy_ctx",
                                        None,
                                        ctx_exc,
                                        "Water energy-context read",
                                    )
                                )
                            for device in self.config.water_heater_devices:
                                # Exception-isolated per device, like the sink rungs:
                                # one tank's failure must not abort its siblings, the
                                # cyclic loads, or the controllers further down the
                                # block. The failed ActionResult stays loud via
                                # recent_errors + the ws broadcast.
                                try:
                                    # Rent-out hands-off: skip a control-paused device
                                    # entirely (do NOT command on OR off).
                                    if await self._device_control_paused(
                                        device.control_pause_entities,
                                        f"water:{device.id}",
                                        device.id,
                                        pause_cache,
                                    ):
                                        continue
                                    temp = decision.water_temps.get(
                                        device.id, self.config.water_heater.temp_off
                                    )
                                    off_temp = (
                                        device.temp_off
                                        if device.temp_off is not None
                                        else self.config.water_heater.temp_off
                                    )
                                    # Spa bathing, energy ctx missing: the in-window
                                    # no-off rule still holds (only that rule — it
                                    # never writes heat, it skips the off-write).
                                    if (
                                        water_ctx is None
                                        and _bathing_enabled(device)
                                        and await self._spa_bathing_hold_without_ctx(
                                            device, temp, off_temp, now
                                        )
                                    ):
                                        continue
                                    if water_ctx is not None:
                                        heater_w = await self._heater_power_w(device)
                                        # Update the load-group saturation view while
                                        # this device's power is already in hand.
                                        with contextlib.suppress(Exception):
                                            await self._note_group_saturation(
                                                device, heater_w, time.time()
                                            )
                                        # Fuse relief outranks everything below: the
                                        # plan, the boost and the idle-hold all assume
                                        # the main can carry the load.
                                        if getattr(device, "fuse_shed", False):
                                            shed, why = should_shed_for_fuse(
                                                phase_currents_a=water_ctx[
                                                    "phase_currents"
                                                ],
                                                budget_a=water_ctx["fuse_budget_a"],
                                                heater_phases=getattr(
                                                    device, "phase_map", ()
                                                ),
                                                grid_w=water_ctx["grid_w"] or 0.0,
                                            )
                                            if shed:
                                                logger.warning(
                                                    "Water FUSE SHED %s: %s — forcing off",
                                                    device.id, why,
                                                )
                                                action_results.append(
                                                    await self.dispatcher.set_water_temp(
                                                        int(off_temp),
                                                        device.target_entity,
                                                        bypass_dwell=True,
                                                    )
                                                )
                                                continue

                                        # Manual override. Below the fuse shed on
                                        # purpose — a human asking for hot water must
                                        # not be allowed to overload the main — but
                                        # above everything that reasons about price,
                                        # which is the whole point.
                                        ovr = await self._heater_override(device)
                                        if ovr == "force_off":
                                            temp = int(off_temp)
                                        elif ovr == "force_on":
                                            temp = (
                                                device.temp_normal
                                                if device.temp_normal is not None
                                                else self.config.water_heater.temp_normal
                                            )
                                        if ovr != "auto":
                                            prev = self._override_state.get(device.id)
                                            if prev != ovr:
                                                self._override_state[device.id] = ovr
                                                logger.info(
                                                    "Water override %s: %s -> %s C",
                                                    device.id, ovr, temp,
                                                )
                                            action_results.append(
                                                await self.dispatcher.set_water_temp(
                                                    int(temp),
                                                    device.target_entity,
                                                    bypass_dwell=True,
                                                )
                                            )
                                            continue
                                        self._override_state.pop(device.id, None)

                                        # Spa bathing times: below the fuse shed and
                                        # the human's override, above everything that
                                        # reasons about price. None = not configured,
                                        # shadow, or failed — the normal path below,
                                        # unchanged (executor/spa_bathing.py).
                                        bathing_step = await self._spa_bathing_step(
                                            device, temp, off_temp, heater_w, slot, now
                                        )
                                        if (
                                            bathing_step is not None
                                            and bathing_step.temp_c is not None
                                        ):
                                            temp = bathing_step.temp_c

                                        # Free-and-cheap: push to the boost target.
                                        # This OVERRIDES the plan, which cannot see
                                        # real-time surplus (the planner's own boost
                                        # path needs excess_pv_sink, deliberately off
                                        # since the phantom-water incident).
                                        boosted = (
                                            None
                                            if bathing_step is not None
                                            and bathing_step.skip_surplus_boost
                                            else self._water_surplus_boost(
                                                device, heater_w, water_ctx,
                                                heated_today_map.get(device.id),
                                            )
                                        )
                                        if boosted is not None:
                                            temp = boosted
                                        # Self-thermostatted heaters (spa): leave an
                                        # idle or surplus-fed appliance alone instead
                                        # of throwing away its standing warmth with an
                                        # off-write.
                                        elif not (
                                            bathing_step is not None
                                            and bathing_step.skip_idle_hold
                                        ) and self._water_idle_hold(
                                            device, temp, off_temp, heater_w, water_ctx
                                        ):
                                            continue
                                        # Reality check: the write below is gated
                                        # against OUR helper, so a device someone else
                                        # moved would never be corrected. Compare the
                                        # appliance itself and re-assert through a
                                        # nudge when they disagree.
                                        drifted, why = await self._water_appliance_drift(
                                            device, temp, off_temp, heater_w
                                        )
                                        if drifted:
                                            logger.warning(
                                                "Water %s drift: %s — re-asserting %s C",
                                                device.id, why, temp,
                                            )
                                            # Heat direction: drive the climate entity
                                            # directly when configured. The helper nudge
                                            # below only asks the bridge to relay again,
                                            # which is exactly what already failed.
                                            climate_res = await self._force_heater_heat_mode(
                                                device, int(temp), int(off_temp)
                                            )
                                            if climate_res is not None:
                                                action_results.append(climate_res)
                                            action_results.append(
                                                await self.dispatcher.set_water_temp(
                                                    self._drift_nudge_value(
                                                        device, int(temp), int(off_temp)
                                                    ),
                                                    device.target_entity,
                                                )
                                            )
                                        # Escalate only when the CORRECTION keeps
                                        # losing. A correction loop that silently
                                        # fails is worse than none: the log looks busy
                                        # while the appliance does as it pleases.
                                        await self._note_write_verified(
                                            device, ok=not drifted, detail=why
                                        )
                                    commit_minutes = self._planned_water_block_minutes(
                                        device.id, now
                                    )
                                    water_result = await self.dispatcher.set_water_temp(
                                        temp,
                                        device.target_entity,
                                        commit_minutes=commit_minutes,
                                        heated_today_kwh=heated_today_map.get(device.id),
                                        min_kwh_per_day=min_kwh_map.get(device.id),
                                    )
                                    action_results.append(water_result)
                                except Exception as water_exc:
                                    action_results.append(
                                        self._isolated_failure(
                                            f"water:{device.id}",
                                            device.target_entity,
                                            water_exc,
                                            f"Water {device.id} actuation",
                                        )
                                    )
                        elif getattr(self.config.water_heater, "target_entity", None):
                            # Legacy fallback: old-format schedule or single heater.
                            # An active override (safety slot-failure-fallback OFF or
                            # force_stop) must bypass the dwell so a forced OFF is
                            # honored immediately; normal plan calls respect the dwell.
                            try:
                                water_result = await self.dispatcher.set_water_temp(
                                    decision.water_temp,
                                    bypass_dwell=override.override_needed,
                                )
                            except Exception as water_exc:
                                water_result = self._isolated_failure(
                                    "water_temp",
                                    cast(
                                        "str | None",
                                        getattr(
                                            self.config.water_heater,
                                            "target_entity",
                                            None,
                                        ),
                                    ),
                                    water_exc,
                                    "Water actuation (legacy)",
                                )
                            action_results.append(water_result)

                    # Cyclic loads ride the same plan as the water heaters and are
                    # driven right after them, so both see one consistent slot.
                    if self.config.cyclic_loads:
                        # A site with pumps but no tanks never entered the water
                        # chain, so build the context here rather than silently
                        # losing fuse shedding — or the opportunistic gates, which
                        # need the same grid/battery/price reads — for the pumps.
                        if water_ctx is None and any(
                            c.enabled
                            and (
                                c.fuse_shed
                                or c.surplus_run
                                or c.presence_max_price_percentile is not None
                            )
                            for c in self.config.cyclic_loads
                        ):
                            try:
                                water_ctx = await self._water_energy_ctx(
                                    state, slot.export_price_sek_kwh
                                )
                            except Exception as ctx_exc:
                                # Degrade, don't die: with no ctx the fuse and
                                # opportunistic gates stand down for one tick, but
                                # the PLANNED on/off below still actuates.
                                action_results.append(
                                    self._isolated_failure(
                                        "cyclic:energy_ctx",
                                        None,
                                        ctx_exc,
                                        "Cyclic energy-context read",
                                    )
                                )
                        # Belt to the per-load braces inside: nothing raised here may
                        # reach the outer catch, where it would take the sinks and the
                        # EV servo down with it (the 2026-08-20 outage's blast path).
                        try:
                            await self._actuate_cyclic_loads(
                                slot, water_ctx, pause_cache, action_results
                            )
                        except Exception as cyc_exc:
                            action_results.append(
                                self._isolated_failure(
                                    "cyclic_loads",
                                    None,
                                    cyc_exc,
                                    "Cyclic load actuation",
                                )
                            )

                    # Control the excess-PV sink ladder (7.2-7.4). The loader
                    # synthesizes .sinks from the legacy custom_entity block, so
                    # this loop covers both schema generations. Disabled rungs are
                    # never actuated (observe-first rollout).
                    if self.config.excess_pv.sinks:
                        is_fallback = (
                            override.override_needed
                            and override.override_type.value
                            in ("slot_failure_fallback", "plan_stale")
                        )
                        for sink_cfg in self.config.excess_pv.sinks:
                            if not sink_cfg.enabled:
                                continue
                            # Rent-out hands-off: a control-paused sink (e.g. the
                            # villavagn AC via climate.villavagn) is left to the human.
                            if await self._device_control_paused(
                                sink_cfg.control_pause_entities,
                                f"sink:{sink_cfg.id}",
                                sink_cfg.id,
                                pause_cache,
                            ):
                                continue
                            sink_on = (
                                False
                                if is_fallback
                                else original_slot.sinks.get(sink_cfg.id, False)
                            )
                            # Exception-isolated per rung: one misconfigured
                            # rung must not abort sibling rungs or the inverter
                            # profile actuation below. The failed ActionResult
                            # stays loud via recent_errors + the ws broadcast.
                            try:
                                sink_result = await self.dispatcher.set_sink(sink_cfg, sink_on)
                            except Exception as sink_exc:
                                logger.error("Sink %s actuation error: %s", sink_cfg.id, sink_exc)
                                sink_result = ActionResult(
                                    action_type=f"sink:{sink_cfg.id}",
                                    success=False,
                                    message=f"Sink actuation failed: {sink_exc!s}",
                                    entity_id=sink_cfg.entity,
                                    error_details=str(sink_exc),
                                )
                            action_results.append(sink_result)

                    # Real-time EV surplus controller (variable charge current, default OFF).
                    # Isolated so a transient HA read can never break the main actuation.
                    # S3 bridge: pass ORIGINAL_slot — the plan's own view of the
                    # slot, before EV isolation zeroes discharge_kw. (The rebuild
                    # used to strip ev_charger_plans too; it no longer does, but
                    # the bridge wants the plan, not the isolated copy.)
                    if self._ev_surplus is not None and self.ha_client is not None:
                        try:
                            # Resolve the price BEFORE stamping now_ts: a slow fetch
                            # inside the argument list would hand run() a stale clock
                            # (skewing min_on/min_off holds and the phase-staleness
                            # stamp). Skip it entirely for a disabled servo.
                            _servo_spot = (
                                await self._current_spot_price()
                                if self._ev_surplus.cfg.enabled
                                else None
                            )
                            # Full import price (spot + VAT/fees/transfer) for the
                            # supercharger comparison — a pump price is all-in, so
                            # comparing raw spot against it under-alerts by the
                            # ~1.3-1.9 SEK/kWh the grid adds (review finding).
                            _servo_import = (
                                await self._current_import_price()
                                if self._ev_surplus.cfg.enabled
                                and self._ev_surplus.cfg.supercharger_price_sek_per_kwh
                                is not None
                                else None
                            )
                            # Forward curve for the deadline floor's front-loading.
                            # Same pre-now_ts ordering rationale as the spot fetch.
                            _servo_curve = (
                                await self._forward_import_prices()
                                if self._ev_surplus.cfg.enabled
                                else ()
                            )
                            await self._ev_surplus.run(
                                self.ha_client,
                                time.time(),
                                shadow=self.config.shadow_mode,
                                plan_kw=(
                                    original_slot.ev_charger_plans
                                    if original_slot is not None
                                    else None
                                ),
                                plan_battery_charge_kw=(
                                    original_slot.charge_kw
                                    if original_slot is not None
                                    else 0.0
                                ),
                                internal_spot_price_sek=_servo_spot,
                                current_import_price_sek=_servo_import,
                                forward_prices=_servo_curve,
                            )
                        except Exception as ev_exc:
                            logger.warning("EV surplus controller error: %s", ev_exc)
                            # run() clears the cap on every early RETURN but cannot on
                            # a RAISE (e.g. a renamed entity 404, which _retry_with_backoff
                            # re-raises unwrapped). _apply_fuse_battery_cap still runs
                            # below and would keep applying the last computed cap every
                            # tick — pinning the battery indefinitely on stale data.
                            with contextlib.suppress(Exception):
                                self._ev_surplus.last_ev_priority_cap_w = None

                    # Per-phase fuse balancer, observe-only. Placed after the EV
                    # surplus controller so the setpoints it reports are this
                    # tick's, not last tick's. Isolated: a guard that is not yet
                    # allowed to act must certainly not be allowed to crash a tick.
                    if self.config.load_balancing.enabled and self.ha_client is not None:
                        try:
                            await self._observe_load_balancer(decision)
                        except Exception as lb_exc:
                            logger.warning("Load balancer (observe) error: %s", lb_exc)
                    elif self._balancer_actuator.holds_anything and self.ha_client is not None:
                        # Disabled while caps/sheds were in force: release them.
                        try:
                            await self._release_load_balancer()
                        except Exception as lb_exc:
                            logger.warning("Load balancer release error: %s", lb_exc)

                    # FMB SoC estimator (publishes the dead-reckoned FMB SoC). Isolated so a
                    # transient HA read can never break the main actuation.
                    if self._fmb_soc is not None and self.ha_client is not None:
                        try:
                            await self._fmb_soc.run(
                                self.ha_client, time.time(), shadow=self.config.shadow_mode
                            )
                        except Exception as fmb_exc:
                            logger.warning("FMB SoC estimator error: %s", fmb_exc)

                    # Deferrable smart-appliance controller (observe-first; never blocks the tick).
                    if self._deferrable is not None and self.ha_client is not None:
                        try:
                            _defer_ts = time.time()
                            await self._deferrable.run(
                                self.ha_client,
                                _defer_ts,
                                datetime.fromtimestamp(
                                    _defer_ts, pytz.timezone(self.config.timezone)
                                ),
                                shadow=self.config.shadow_mode,
                            )
                        except Exception as defer_exc:
                            logger.warning("Deferrable appliance controller error: %s", defer_exc)

                    # A Hold slot idles the battery (ratchet fix) — but not while a
                    # phase is at/over the fuse budget: then the pack may cover the
                    # house for this tick (after the servo refreshed the readings).
                    self._apply_hold_fuse_relief(decision)
                    self._apply_fuse_battery_cap(decision)

                    # Fix Issue 0: Await expected coroutine properly
                    profile_results = await self.dispatcher.execute(decision)
                    action_results.extend(profile_results)
                    self._dispatched_this_tick = True
                except Exception as e:
                    logger.error("Failed to execute async actions: %s", e)
                    # Append a failed result for the log (do not replace existing results)
                    action_results.append(
                        ActionResult(
                            action_type="execution_error",
                            success=False,
                            message=f"Async Execution Failed: {e!s}",
                        )
                    )

                # Phase 3: Capture errors from action results
                for r in action_results:
                    if not r.success and not r.skipped:
                        error_data = {
                            "timestamp": now_iso,
                            "type": r.action_type,
                            "message": r.message,
                            "error_details": r.error_details,  # REV F52 Phase 5: HA API error details
                        }
                        self.recent_errors.append(error_data)
                        # Broadcast error to WebSocket clients in real-time
                        try:
                            from backend.core.websockets import ws_manager

                            ws_manager.emit_sync("executor_error", error_data)
                        except Exception:
                            pass  # Silently fail if WebSocket not available

                await self._track_command_failures(action_results)

                result["actions"] = [
                    {
                        "type": r.action_type,
                        "success": r.success,
                        "message": r.message,
                        "skipped": r.skipped,
                        "error_details": r.error_details,  # REV F52 Phase 5: HA API error details
                    }
                    for r in action_results
                ]

            # 7. Log execution to history
            duration_ms = int((time.time() - start_time) * 1000)
            record = self._create_execution_record(
                now_iso=now_iso,
                slot=original_slot,
                slot_start=slot_start,
                state=state,
                decision=decision,
                override=override,
                action_results=action_results,
                success=(
                    not ev_charge_failed
                    and (all(r.success for r in action_results) if action_results else True)
                ),
                duration_ms=duration_ms,
                ev_isolation_reason=ev_isolation_reason,
            )
            self.history.log_execution(record)

            # Update slot_observations with executed action
            if slot_start:
                self.history.update_slot_observation(
                    slot_start,
                    {
                        "mode_intent": decision.mode_intent,
                        "soc_target": decision.soc_target,
                        "water_temp": decision.water_temp,
                        "source": decision.source,
                        "override_type": (
                            override.override_type.value if override.override_needed else None
                        ),
                    },
                )

            # The per-tick battery-cost tracker used to run here. Nothing reads its
            # result (the planner prices the battery from battery_economics), its
            # arithmetic was wrong on W-unit inverters, and it opened a new DB engine
            # and fetched prices every minute. Not called any more.

            self.status.last_run_status = "success"
            logger.info("Executor tick completed in %dms", duration_ms)

            # Broadcast status update (Rev E1)
            try:
                from backend.events import emit_status_update

                emit_status_update(self.get_status())
            except Exception as e:
                logger.debug("Failed to emit status update: %s", e)

            # Broadcast water boost status (periodic + on change)
            self._emit_water_boost_status()

        except Exception as e:
            logger.exception("Executor tick failed: %s", e)
            result["success"] = False
            result["error"] = str(e)
            self.status.last_run_status = "error"
            self.status.last_error = str(e)

            if self.dispatcher:
                await self.dispatcher.notify_error(str(e))

            # Phase 3: Capture critical tick failure
            error_data = {
                "timestamp": now_iso,
                "type": "engine_tick",
                "message": str(e),
                "error_details": None,
            }
            self.recent_errors.append(error_data)
            # Broadcast error to WebSocket clients in real-time
            try:
                from backend.core.websockets import ws_manager

                ws_manager.emit_sync("executor_error", error_data)
            except Exception:
                pass  # Silently fail if WebSocket not available

        return result

    async def _note_manual_override_transition(self, active: bool) -> None:
        """One HA notice when manual override starts, one when it ends.

        Gated on notifications.on_override_activated (the flag that already covers
        overrides). The generic override notice is suppressed for manual_override so
        entering manual mode never produces two messages.
        """
        if active == self._manual_override_seen:
            return
        self._manual_override_seen = active
        self._manual_would_have = None
        dropped_unreadable = self._manual_dropped_unreadable and not active
        self._manual_dropped_unreadable = False
        self._manual_override_since = time.time() if active else None
        self._manual_reminder_last = None
        # Caps written by the manual fuse relief are forgotten on exit: the servo,
        # whose memory was kept in step, rewrites its own command from here.
        self._manual_fuse_cap_a.clear()
        entity = self.config.manual_override_entity
        if active:
            logger.warning(
                "Manual override ON (%s) — executor stops its writes (inverter, water, "
                "sinks, cyclic loads, deferrables, EV increases); only the fuse relief "
                "may LOWER charger current. Telemetry, recording and the heartbeat "
                "continue; reminder every %s min",
                entity,
                self.config.pause_reminder_minutes or "-",
            )
        else:
            logger.warning("Manual override OFF (%s) — executor resumes control", entity)
        notif = getattr(getattr(self.config, "notifications", None), "on_override_activated", True)
        if not self.dispatcher or not notif:
            return
        try:
            if active:
                await self.dispatcher._send_notification(  # type: ignore[protected-access]
                    f"{entity} är på — Darkstar styr inte växelriktare, varmvatten eller "
                    "laster och höjer/startar ingen laddning förrän det slås av. "
                    "Säkringsvakten är kvar men får bara SÄNKA laddströmmen vid "
                    "överlast; batteriets säkringsbroms och min-SoC-skyddet agerar inte. "
                    "Mätning, loggning och heartbeat fortsätter"
                    + (
                        f"; påminnelse var {self.config.pause_reminder_minutes}:e minut."
                        if self.config.pause_reminder_minutes
                        else "."
                    ),
                    title="Darkstar: manuellt läge",
                )
            elif dropped_unreadable:
                await self.dispatcher._send_notification(  # type: ignore[protected-access]
                    f"{entity} har varit oläsbar i över "
                    f"{MANUAL_UNREADABLE_MAX_S / 60.0:.0f} min — Darkstar släpper "
                    "manuellt läge och styr igen. Kontrollera entiteten.",
                    title="Darkstar: manuellt läge släppt (oläsbar)",
                )
            else:
                await self.dispatcher._send_notification(  # type: ignore[protected-access]
                    f"{entity} är av — Darkstar styr igen från nästa tick.",
                    title="Darkstar: manuellt läge avslutat",
                )
        except Exception as e:
            logger.warning("Manual override notification failed: %s", e)

    async def _manual_override_tick(
        self, decision: Any, slot: SlotPlan | None
    ) -> ActionResult:
        """The write-free tick body while executor.manual_override_entity is "on".

        Decision (owner-facing contract, override.py: "executor will not change
        settings"): a human on manual owns the hardware, so NOTHING is written —
        not the inverter profile, EV chargers/servo, water heaters, sinks, cyclic
        loads, deferrable appliances, no EV increase or start. The only writes left
        are the DOWNWARD-ONLY safety layers in _manual_safety_tick (fuse relief of
        charger current, balancer EV caps going down); the min-SoC floor and the
        battery fuse clamp do not act. What the executor WOULD have done is logged
        (INFO on change) and put on the execution record. The FMB SoC estimator
        still runs: it publishes telemetry sensors and its operator helper, never
        hardware. The heartbeat IS published (attribute manual: true).
        """
        ev_plan = {
            k: round(float(v), 2)
            for k, v in cast(
                "dict[str, Any]", getattr(slot, "ev_charger_plans", None) or {}
            ).items()
            if v
        }
        would = (
            f"mode={getattr(decision, 'mode_intent', None)} "
            f"soc_target={getattr(decision, 'soc_target', None)} "
            f"water_temp={getattr(decision, 'water_temp', None)} "
            f"water_temps={getattr(decision, 'water_temps', None) or {}} "
            f"ev={ev_plan}"
        )
        if would != self._manual_would_have:
            self._manual_would_have = would
            logger.info("Manual override: skipping writes; would have applied %s", would)
        else:
            logger.debug("Manual override: skipping writes; would have applied %s", would)

        fmb = getattr(self, "_fmb_soc", None)
        if fmb is not None and self.ha_client is not None:
            try:
                await fmb.run(self.ha_client, time.time(), shadow=self.config.shadow_mode)
            except Exception as fmb_exc:
                logger.warning("FMB SoC estimator error: %s", fmb_exc)

        return ActionResult(
            action_type="manual_override",
            success=True,
            skipped=True,
            message=f"Manual override active - no writes (would have: {would})",
            entity_id=self.config.manual_override_entity or None,
        )

    async def _manual_safety_tick(self, decision: Any) -> list[ActionResult]:
        """The safety layers that stay armed while manual override is on.

        DOWNWARD-ONLY by construction (review finding: manual used to switch the
        fuse guard off with no timeout — Easee left at 16 A, oven + VVB + spa, and
        nothing shed before the 25 A main fuse):

        * EV fuse relief (_manual_ev_fuse_relief): charger current is LOWERED (or
          the charger paused) when a phase it draws on is over the fuse guard's
          budget, through the servo's own write paths only (Easee RAM dynamic
          limit, the Tesla number/switch). Never raised, never started.
        * Load balancer, when load_balancing.actuate is on: its EV caps may only
          go DOWN (no release, no load shed/restore).

        Deliberately NOT here: the S4 battery clamp. It is not a reduction-only
        write — it rides dispatcher.execute's full profile write (EMS mode, forced
        command, setpoints), i.e. exactly the inverter writes manual hands to the
        human. A standalone max_charge_power write was considered and rejected: in
        Forced charge the Sungrow profile drives forced_charge_discharge_power too,
        so the single register is not a proven relief, and it would fight what the
        human just set. Water, sinks, cyclic loads, deferrables, inverter mode and
        any increase stay hands-off.
        """
        results: list[ActionResult] = []
        if self.ha_client is None:
            return results
        results.extend(await self._manual_ev_fuse_relief())
        if self.config.load_balancing.enabled:
            try:
                await self._observe_load_balancer(decision, manual=True)
            except Exception as lb_exc:
                logger.warning("Load balancer (manual, reduce-only) error: %s", lb_exc)
        return results

    async def _read_entity_float(self, entity: str | None) -> float | None:
        if not entity or self.ha_client is None:
            return None
        try:
            raw = await self.ha_client.get_state_value(entity)
        except Exception:
            return None
        if raw is None or str(raw) in ("unknown", "unavailable", ""):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        return val if math.isfinite(val) else None

    async def _manual_ev_fuse_relief(self) -> list[ActionResult]:
        """Reduce-only EV fuse clamp for manual override (see _manual_safety_tick).

        Same arithmetic as the servo's over-budget shed (ev_surplus.compute_ev_surplus):
        cap = own_draw - excess, own_draw a LOWER bound (power sensor, clamped to
        the rating and to every limit known to be in force), export-credited phases,
        a ledger so two chargers on one phase do not both shed the same amps. Below
        the charger's minimum it pauses: Easee dynamic limit 0, else the switch, else
        0 A. Written only when strictly below what is known to be in force, so a
        lagging power sensor can never turn a reduction into a raise. Blind phase
        sensors beyond fuse_stale_after_s trip the servo's own fail-safe stop, as
        they would outside manual mode.
        """
        srv = self._ev_surplus
        ha = self.ha_client
        out: list[ActionResult] = []
        if srv is None or ha is None:
            return out
        cfg = srv.cfg
        if not (cfg.enabled and cfg.fuse_guard_enabled and cfg.chargers):
            return out
        budget = srv.fuse_budget_a
        if budget is None:
            return out
        now_ts = time.time()
        shadow = bool(self.config.shadow_mode)
        phases = await srv.read_phase_currents(ha, now_ts)
        if phases is None:
            last_ok = getattr(srv, "last_phase_ok_ts", None)
            if last_ok is None or (now_ts - last_ok) > cfg.fuse_stale_after_s:
                await srv._failsafe_stop_all(  # type: ignore[protected-access]
                    ha, now_ts, "phase sensors stale (manual override)", shadow
                )
                out.append(
                    ActionResult(
                        action_type="manual_fuse_relief",
                        success=True,
                        message="Phase sensors stale - EV fail-safe stop (manual override)",
                    )
                )
            return out
        srv.last_phase_currents_a = phases
        srv.last_phase_ok_ts = now_ts
        grid_w = await self._read_entity_float(cfg.grid_power_entity)
        if grid_w is not None:
            srv.last_grid_w = grid_w

        for ccfg in sorted(cfg.chargers, key=lambda c: -int(getattr(c, "priority", 0))):
            volt = float(ccfg.voltage_v) or 230.0
            credit = max(0.0, -(grid_w or 0.0)) / (3.0 * volt)
            work = {p: max(0.0, a - credit) for p, a in phases.items()}
            mine = tuple(p for p in (ccfg.phase_map or ()) if p in work) or tuple(work)
            excess = max(work[p] for p in mine) - budget
            if excess <= 0.0:
                continue
            if ccfg.home_entity:
                where = None
                with contextlib.suppress(Exception):
                    where = await ha.get_state_value(ccfg.home_entity)
                # Unreadable counts as home: shedding is the safe direction.
                if where not in (None, "unknown", "unavailable") and str(where) not in (
                    ccfg.home_states
                ):
                    continue
            # Basis = what the car MEASURABLY draws, bounded by the device's own
            # readback (a fresh read of the limit in force). Remembered values —
            # the servo's pre-manual command, our own earlier cap — are never "in
            # force" against a measured draw: the human may have restarted or
            # raised the car since (servo at 0, human starts at 16 A => 16 A is
            # what must be shed from). Without a measurable draw, a positive
            # readback is the basis (a lagging Tesla sensor); with neither there is
            # nothing to shed. Measured amps keep the cut proportional: a 2 A
            # overload never becomes a full pause because of stale memory.
            power_w = await self._read_entity_float(ccfg.power_entity)
            measured_a = max(0.0, (power_w or 0.0) / (volt * max(1, int(ccfg.phases))))
            measured_a = min(measured_a, float(ccfg.max_current_a))
            readback_a = await self._read_entity_float(ccfg.readback_entity)
            if measured_a > MANUAL_RELIEF_DRAW_A:
                own_a = measured_a if readback_a is None else min(measured_a, readback_a)
            elif readback_a is not None and readback_a > 0.0:
                own_a = min(readback_a, float(ccfg.max_current_a))
            else:
                continue  # no evidence of a draw: nothing to shed
            if own_a <= 0.5:
                continue
            floor_a = max(float(ccfg.min_current_a), float(cfg.policy.min_charge_current_a))
            cap_a = float(math.floor(max(0.0, own_a - excess)))
            controllable = bool(ccfg.current_entity or ccfg.easee_device_id)
            if cap_a < floor_a or not controllable:
                cap_a = 0.0
            if cap_a >= own_a:
                continue  # never a raise; already at/below this
            tag = " (shadow, not sent)" if (shadow or ccfg.shadow) else ""
            try:
                if not (shadow or ccfg.shadow):
                    if ccfg.easee_device_id:
                        # RAM-safe dynamic limit only — never max/circuit limits.
                        await ha.call_service(
                            "easee", "set_charger_dynamic_limit", None,
                            {
                                "device_id": ccfg.easee_device_id,
                                "current": int(cap_a),
                                "time_to_live": 0,
                            },
                        )
                    elif cap_a > 0.0 and ccfg.current_entity:
                        await ha.call_service(
                            "number", "set_value", ccfg.current_entity, {"value": cap_a}
                        )
                    elif ccfg.switch_entity:
                        await ha.call_service("switch", "turn_off", ccfg.switch_entity)
                    elif ccfg.current_entity:
                        await ha.call_service(
                            "number", "set_value", ccfg.current_entity, {"value": 0}
                        )
                    else:
                        continue  # no write path at all
            except Exception as exc:
                out.append(
                    self._isolated_failure(
                        f"manual_fuse_relief:{ccfg.id}", ccfg.current_entity, exc,
                        f"Manual-mode fuse relief {ccfg.id}",
                    )
                )
                continue
            self._manual_fuse_cap_a[ccfg.id] = cap_a
            # Keep the servo's memory true to the register, so on resume it writes
            # its own command instead of dedup-skipping a stale one.
            with contextlib.suppress(Exception):
                srv._last_a[ccfg.id] = cap_a  # type: ignore[protected-access]
                srv._last_ts[ccfg.id] = now_ts  # type: ignore[protected-access]
                if cap_a == 0.0 and ccfg.switch_entity and not ccfg.easee_device_id:
                    srv._last_switch[ccfg.id] = False  # type: ignore[protected-access]
            shed = own_a - cap_a
            for p in mine:
                phases = {**phases, p: max(0.0, phases[p] - shed)}
            verb = "paused" if cap_a == 0.0 else f"lowered to {cap_a:.0f} A"
            msg = (
                f"{ccfg.id} {verb} — phase over fuse budget by {excess:.1f} A "
                f"(manual override, reduce-only){tag}"
            )
            logger.warning("Manual-mode fuse relief: %s", msg)
            out.append(
                ActionResult(
                    action_type=f"manual_fuse_relief:{ccfg.id}",
                    success=True,
                    message=msg,
                    entity_id=ccfg.current_entity or ccfg.switch_entity,
                )
            )
        return out

    async def _apply_balancer_reductions(
        self,
        status: LoadBalancerStatus,
        chargers: dict[str, Any],
        servo_a: dict[str, float | None],
    ) -> list[str]:
        """Manual override: apply only balancer EV caps BELOW what is in force."""
        done: list[str] = []
        act = self._balancer_actuator
        for out in status.ev_outputs:
            ccfg = chargers.get(out.charger_id)
            servo = servo_a.get(out.charger_id)
            if ccfg is None or servo is None or servo <= 0:
                continue
            # Only fuse-driven targets. "idle" carries PLAN targets ("Plan ended"
            # -> None, "At target" -> the plan ceiling): applying those would pause
            # or cut the human's car for a plan they switched off.
            if out.state not in _FUSE_DRIVEN_LB_STATES:
                continue
            held = act._cap_in_force(out.charger_id, servo)  # type: ignore[protected-access]
            in_force = float(held) if held is not None else float(servo)
            want = 0 if out.target_a is None else int(out.target_a)
            if want >= in_force:
                continue  # a release or a raise — not while the human is on manual
            msg = await act._apply_ev(  # type: ignore[protected-access]
                self.ha_client, ccfg, out.target_a, servo, self.config.shadow_mode
            )
            if msg:
                done.append(msg)
        return done

    async def _check_manual_reminder(self) -> None:
        """Remind that manual override is still on: after pause_reminder_minutes,
        then again every that many minutes (0 disables), like the pause reminder."""
        every_min = self.config.pause_reminder_minutes
        since = self._manual_override_since
        if not every_min or since is None or not self.dispatcher:
            return
        now = time.time()
        anchor = self._manual_reminder_last if self._manual_reminder_last is not None else since
        if (now - anchor) < every_min * 60.0:
            return
        self._manual_reminder_last = now
        on_min = (now - since) / 60.0
        entity = self.config.manual_override_entity
        try:
            await self.dispatcher._send_notification(  # type: ignore[protected-access]
                f"{entity} har varit på i {on_min:.0f} min. Darkstar styr inte "
                "växelriktare, varmvatten eller laster; bara säkringsvakten sänker "
                "laddströmmen vid överlast. Slå av för att lämna tillbaka styrningen.",
                title="Darkstar: manuellt läge fortfarande på",
            )
            logger.info("Manual override reminder sent (%.0f min on)", on_min)
        except Exception as e:
            logger.warning("Manual override reminder failed: %s", e)

    def _fuse_phase_over_budget(self, now_ts: float) -> bool:
        """Does the fuse guard see an IMPORT-side phase at/over its budget right now?

        Uses the servo's own readings (refreshed earlier this tick): fresh within
        fuse_stale_after_s, export-credited, and only while the site imports — on
        export the battery would charge, not discharge, so relief means nothing.
        """
        srv = self._ev_surplus
        if srv is None:
            return False
        cfg = getattr(srv, "cfg", None)
        if cfg is None or getattr(cfg, "fuse_guard_enabled", False) is not True:
            return False
        budget = srv.fuse_budget_a
        last_ok = getattr(srv, "last_phase_ok_ts", None)
        phases = getattr(srv, "last_phase_currents_a", None)
        grid_w = getattr(srv, "last_grid_w", None)
        if (
            not isinstance(budget, int | float)
            or not isinstance(last_ok, int | float)
            or not isinstance(phases, dict)
            or not phases
            or not isinstance(grid_w, int | float)
        ):
            return False
        if (now_ts - last_ok) > float(cfg.fuse_stale_after_s) or grid_w <= 0.0:
            return False
        return max(abs(float(a)) for a in cast("dict[Any, Any]", phases).values()) >= float(budget)

    def _apply_hold_fuse_relief(self, decision: Any) -> None:
        """Let a Hold slot's idle battery relieve the fuse.

        Hold slots always idle (ratchet fix, controller.py); the controller marks
        the ones it may release (decision.hold_fuse_relief_ok: not at the min-SoC
        floor, no EV isolation). When the fuse guard sees an importing phase at/over
        its budget, such a slot runs self_consumption so the pack covers the house
        instead of the grid. Held for HOLD_FUSE_RELIEF_HOLD_S after the last
        over-budget reading so the EMS mode does not flap at the threshold. No new
        write path: the mode change rides the normal profile dispatch.
        """
        if not getattr(decision, "hold_fuse_relief_ok", False):
            return
        if getattr(decision, "mode_intent", None) != "idle":
            return
        now_ts = time.time()
        over = self._fuse_phase_over_budget(now_ts)
        if over:
            self._hold_fuse_relief_until = now_ts + HOLD_FUSE_RELIEF_HOLD_S
        elif now_ts >= self._hold_fuse_relief_until:
            return
        apply_hold_fuse_relief(decision)
        logger.warning(
            "Hold-slot fuse relief: %s — idle -> self_consumption so the battery "
            "covers the house (phases %s, budget %s A)",
            "phase at/over the fuse budget" if over else "holding after recent overload",
            {
                k: round(float(v), 1)
                for k, v in (getattr(self._ev_surplus, "last_phase_currents_a", {}) or {}).items()
            },
            getattr(self._ev_surplus, "fuse_budget_a", None),
        )

    def _journal_decision(
        self,
        decision: Any,
        slot: SlotPlan | None,
        slot_start: str | None,
        state: Any,
        now: datetime,
    ) -> None:
        """Offer this tick's decision to the journal. Never raises, never blocks a tick."""
        journal = getattr(self, "_journal", None)
        if journal is None:
            return
        try:
            planned_at, ahead = self._plan_context(now)
            journal.observe({
                "ts": now.isoformat(timespec="seconds"),
                "mode": getattr(decision, "mode_intent", None),
                "source": getattr(decision, "source", None),
                "reason": getattr(decision, "reason", None),
                "soc": getattr(state, "current_soc_percent", None),
                "slot_start": slot_start,
                "planned_at": planned_at,
                "ev_isolation": bool(getattr(slot, "ev_isolation", False)) or None,
                "slot": None if slot is None else {
                    "charge_kw": slot.charge_kw,
                    "discharge_kw": slot.discharge_kw,
                    "export_kw": slot.export_kw,
                    "ev_kw": slot.ev_charging_kw,
                    "water_kw": slot.water_kw,
                    "pv_kw": slot.pv_kw,
                    "load_kw": slot.load_kw,
                    "soc_target": slot.soc_target,
                    "soc_projected": slot.soc_projected,
                    "export_price": slot.export_price_sek_kwh,
                },
                "ahead": ahead,
            })
        except Exception as e:
            logger.debug("Decision journal: %s", e)

    def _plan_context(
        self, now: datetime, slots_ahead: int = 8
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """(planned_at of the schedule on disk, the battery's next ``slots_ahead`` slots).

        Cached on the file's mtime and size: the schedule changes every fifteen
        minutes, a tick happens every one.
        """
        path = Path(self.config.schedule_path)
        try:
            st = path.stat()
        except OSError:
            return None, []
        key = (st.st_mtime_ns, st.st_size)
        cached = cast("tuple[Any, str | None, list[dict[str, Any]]] | None",
                      getattr(self, "_plan_context_cache", None))
        if cached is None or cached[0] != key:
            try:
                with path.open(encoding="utf-8") as f:
                    payload = cast("dict[str, Any]", json.load(f))
            except (OSError, ValueError):
                return None, []
            meta = cast("dict[str, Any]", payload.get("meta") or {})
            planned_at = meta.get("planned_at")
            schedule = cast("list[dict[str, Any]]", payload.get("schedule") or [])
            cached = (key, None if planned_at is None else str(planned_at), schedule)
            self._plan_context_cache = cached
        tz = pytz.timezone(self.config.timezone)
        ahead: list[dict[str, Any]] = []
        for slot_data in cached[2]:
            start_str = slot_data.get("start_time")
            if not start_str:
                continue
            try:
                start = datetime.fromisoformat(str(start_str).replace("Z", "+00:00"))
                start = tz.localize(start) if start.tzinfo is None else start.astimezone(tz)
            except ValueError:
                continue
            if start + timedelta(minutes=15) <= now:
                continue
            ahead.append({
                "start": start.strftime("%H:%M"),
                "charge_kw": slot_data.get("battery_charge_kw"),
                "discharge_kw": slot_data.get("battery_discharge_kw"),
                "soc_target": slot_data.get("soc_target_percent", slot_data.get("soc_target")),
                "ev_kw": slot_data.get("ev_charging_kw"),
                "import_price": slot_data.get("import_price_sek_kwh"),
            })
            if len(ahead) >= slots_ahead:
                break
        return cached[1], ahead

    def _plan_age_seconds(self, now: datetime | None = None) -> float | None:
        """Seconds since schedule.json was last written, or None if it is missing.

        Measured from the file's mtime, which is an epoch value: no timezone, no
        DST, no naive/aware mix. ``meta.planned_at`` is deliberately NOT used — the
        planner stamps it with a naive LOCAL ``datetime.now()``, ambiguous in the
        autumn DST hour and wrong by the UTC offset wherever naive is read as UTC
        (the planner retry-stall incident). ``now`` must be aware; None = wall clock.
        """
        try:
            mtime = Path(self.config.schedule_path).stat().st_mtime
        except OSError:
            return None
        if now is None:
            return time.time() - mtime
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("_plan_age_seconds needs an aware datetime")
        return now.timestamp() - mtime

    def _plan_cutoff_s(self) -> float | None:
        """executor.max_plan_age_minutes in seconds; None when the cutoff is off."""
        limit_min = self.config.max_plan_age_minutes
        if limit_min is None or limit_min <= 0:
            return None
        return float(limit_min) * 60.0

    async def _check_plan_age(self, now: datetime | None = None) -> float | None:
        """Say so, once, when the plan being followed has stopped being renewed.

        The planner rewrites schedule.json every ~15 minutes. If it fails or hangs,
        the executor keeps following the last file slot by slot — up to a day and a
        half — and the only signal used to be the "no valid slot" fallback when the
        file finally ran out. Control is unchanged HERE: an old plan is still a
        better guess than none, unless the owner opted into
        executor.max_plan_age_minutes (see _apply_plan_age_cutoff). This only makes
        the failure visible. Returns the plan age in seconds (None: no file).
        """
        age_s = self._plan_age_seconds(now)
        if age_s is None:
            return None
        if age_s >= PLAN_STALE_SECONDS:
            if not self._plan_stale_notified:
                self._plan_stale_notified = True
                cutoff_s = self._plan_cutoff_s()
                in_safe_mode = cutoff_s is not None and age_s > cutoff_s
                logger.error(
                    "Plan is %.0f min old — the planner has stopped renewing it; %s",
                    age_s / 60.0,
                    "running PLAN_STALE safe mode" if in_safe_mode else "still following it",
                )
                # Entering safe mode on this very tick: _apply_plan_age_cutoff sends
                # its own (more specific) notice right after — don't send two.
                about_to_notify = in_safe_mode and not self._plan_cutoff_active
                if self.dispatcher and not about_to_notify:
                    tail = (
                        "Darkstar kör säkert läge (egenförbrukning, ingen nätladdning, "
                        "ingen export) tills planeraren kommer igång igen"
                        if in_safe_mode
                        else "Darkstar följer den gamla planen tills planeraren "
                        "kommer igång igen"
                    )
                    try:
                        await self.dispatcher.notify_error(
                            f"Planen har inte förnyats på {age_s / 3600.0:.1f} h. "
                            f"{tail} — kontrollera loggen."
                        )
                    except Exception:
                        logger.debug("Stale-plan notification failed", exc_info=True)
        elif self._plan_stale_notified:
            self._plan_stale_notified = False
            logger.info("Plan is being renewed again (%.0f min old)", age_s / 60.0)
        return age_s

    async def _apply_plan_age_cutoff(self, age_s: float | None) -> str | None:
        """The opt-in plan-age cutoff (executor.max_plan_age_minutes).

        Returns the safe-mode reason when this tick's plan is too old to follow,
        else None. Off (None) -> always None: the historical behaviour of following
        the file however old it is. A missing file is not "stale" — there is no
        slot either, so the ordinary slot-failure fallback already applies.

        Logs and notifies once per transition; leaves safe mode by itself on the
        first tick a fresh plan is on disk.
        """
        cutoff_s = self._plan_cutoff_s()
        if cutoff_s is None or age_s is None or age_s <= cutoff_s:
            if self._plan_cutoff_active:
                self._plan_cutoff_active = False
                logger.warning(
                    "Leaving PLAN_STALE safe mode (%s) — following the plan again",
                    "cutoff off or no plan file"
                    if cutoff_s is None or age_s is None
                    else f"plan is {age_s / 60.0:.0f} min old",
                )
            return None

        limit_min = cutoff_s / 60.0
        reason = (
            f"Plan is {age_s / 60.0:.0f} min old (> max_plan_age_minutes {limit_min:g}) "
            "- PLAN_STALE safe mode: self-consumption, no grid charge, no export"
        )
        if not self._plan_cutoff_active:
            self._plan_cutoff_active = True
            logger.error("%s", reason)
            if self.dispatcher:
                try:
                    await self.dispatcher.notify_error(
                        f"Planen är {age_s / 60.0:.0f} min gammal (gräns {limit_min:g} min). "
                        "Darkstar kör säkert läge — egenförbrukning, ingen nätladdning, "
                        "ingen export, varmvatten på viloläge — tills en ny plan finns."
                    )
                except Exception:
                    logger.debug("Plan-cutoff notification failed", exc_info=True)
        return reason

    def _load_current_slot(self, now: datetime) -> tuple[SlotPlan | None, str | None]:
        """
        Load the current slot from schedule.json.

        Returns (SlotPlan, slot_start_iso) or (None, None) if not found.
        """
        schedule_path = self.config.schedule_path
        if not Path(schedule_path).exists():
            logger.warning("Schedule file not found: %s", schedule_path)
            return None, None

        try:
            with Path(schedule_path).open(encoding="utf-8") as f:
                payload = json.load(f)
            schedule = payload.get("schedule", [])
        except Exception as e:
            logger.error("Failed to load schedule: %s", e)
            return None, None

        if not schedule:
            return None, None

        tz = pytz.timezone(self.config.timezone)

        # Find the slot that contains the current time
        for slot_data in schedule:
            start_str = slot_data.get("start_time")
            # Prefer end_time_kepler (correct) over end_time (sometimes has wrong TZ offset)
            end_str = slot_data.get("end_time_kepler") or slot_data.get("end_time")
            if not start_str:
                continue

            try:
                start = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
                start = tz.localize(start) if start.tzinfo is None else start.astimezone(tz)

                if end_str:
                    end = datetime.fromisoformat(end_str.replace("Z", "+00:00"))
                    end = tz.localize(end) if end.tzinfo is None else end.astimezone(tz)
                    # Sanity check: if end <= start, use 15-min default
                    if end <= start:
                        logger.warning(
                            "Invalid end_time %s <= start_time %s, using 15min slot",
                            end,
                            start,
                        )
                        end = start + timedelta(minutes=15)
                else:
                    # Default 15-minute slot
                    end = start + timedelta(minutes=15)

                # Check if current time is within this slot
                if start <= now < end:
                    slot = self._parse_slot_plan(slot_data)
                    return slot, start.isoformat()

            except Exception as e:
                logger.warning("Failed to parse slot: %s", e)
                continue

        # No matching slot found
        return None, None

    def _planned_water_block_minutes(self, device_id: str, now: datetime) -> float | None:
        """Build #16: length (minutes) of the water block THIS device is in right now.

        Reads schedule.json, finds the slot containing ``now``, and counts the
        contiguous forward run of slots where this device's ``heating_kw`` > 0. Returns
        the run length in minutes, or None when the device is not heating now / no
        schedule (the executor then falls back to min_on for the commit length).
        """
        schedule_path = self.config.schedule_path
        if not Path(schedule_path).exists():
            return None
        try:
            with Path(schedule_path).open(encoding="utf-8") as f:
                schedule = json.load(f).get("schedule", [])
        except Exception:
            return None
        if not schedule:
            return None

        tz = pytz.timezone(self.config.timezone)

        def _dev_on(slot_data: dict[str, Any]) -> bool:
            whs = slot_data.get("water_heaters")
            if not isinstance(whs, dict):
                return False
            hd: Any = cast("dict[str, Any]", whs).get(device_id)
            if isinstance(hd, dict):
                return float(cast("dict[str, Any]", hd).get("heating_kw", 0.0) or 0.0) > 0
            if hd is not None:
                return float(hd or 0.0) > 0
            return False

        # Locate the current slot and walk the contiguous ON run forward.
        run_minutes = 0.0
        in_run = False
        for slot_data in schedule:
            start_str = slot_data.get("start_time")
            end_str = slot_data.get("end_time_kepler") or slot_data.get("end_time")
            if not start_str:
                continue
            try:
                start = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
                start = tz.localize(start) if start.tzinfo is None else start.astimezone(tz)
                if end_str:
                    end = datetime.fromisoformat(end_str.replace("Z", "+00:00"))
                    end = tz.localize(end) if end.tzinfo is None else end.astimezone(tz)
                    if end <= start:
                        end = start + timedelta(minutes=15)
                else:
                    end = start + timedelta(minutes=15)
            except Exception:
                continue

            slot_minutes = (end - start).total_seconds() / 60.0
            if not in_run:
                # Wait until we reach the slot containing 'now'.
                if start <= now < end:
                    if not _dev_on(slot_data):
                        return None  # device not heating in the current slot
                    in_run = True
                    run_minutes += slot_minutes
                continue
            # Already inside the run: extend while the device stays ON.
            if _dev_on(slot_data):
                run_minutes += slot_minutes
            else:
                break

        return run_minutes if in_run and run_minutes > 0 else None

    async def _heated_today_by_device(self) -> dict[str, float]:
        """Build #16 over-heat guard input: MEASURED per-tank kWh already delivered in
        the current day-bucket.

        Reuses the backend's cold-shower-safe accessor (store-summed, clamped to
        min_kwh). Cached for 60s so the per-tick actuation loop does not thrash the
        learning store. Best-effort: any failure returns an empty dict, which simply
        disables the guard (commits still latch — the safe direction, since the floor is
        never held OFF; the only downside of a missing guard is a marginally longer
        block)."""
        cache = getattr(self, "_heated_today_cache", None)
        cache_ts = getattr(self, "_heated_today_cache_ts", 0.0)
        if cache is not None and (time.time() - cache_ts) < 60.0:
            return cache
        result: dict[str, float] = {}
        try:
            from backend.core.ha_client import get_water_heated_today_by_tank

            result = await get_water_heated_today_by_tank(self._full_config)
        except Exception as exc:
            logger.debug("heated_today fetch failed (guard disabled this tick): %s", exc)
            result = {}
        self._heated_today_cache = result
        self._heated_today_cache_ts = time.time()
        return result

    def _parse_slot_plan(self, slot_data: dict[str, Any]) -> SlotPlan:
        """Parse a schedule slot into a SlotPlan object."""
        # Handle both kW and kWh fields
        charge_kw = float(slot_data.get("battery_charge_kw", 0.0) or 0.0)
        discharge_kw = float(slot_data.get("battery_discharge_kw", 0.0) or 0.0)
        # Prefer the planner's own kW: on a partial first slot (kepler.partial_first_slot)
        # export_kwh covers only the remaining minutes, so kWh * 4 would under-command.
        grid_export_kw = slot_data.get("grid_export_kw")
        if grid_export_kw is not None:
            export_kw = float(grid_export_kw or 0.0)
        else:
            export_kw = float(slot_data.get("export_kwh", 0.0) or 0.0) * 4  # kWh to kW
        # Load forecast: convert kWh per slot to kW (multiply by 4 for 15-min slots)
        load_kw = float(slot_data.get("load_forecast_kwh", 0.0) or 0.0) * 4
        # PV forecast: convert kWh per slot to kW (multiply by 4 for 15-min slots).
        # Used by the controller to detect PV-surplus slots where the battery should
        # stay available to cover load (self_consumption) rather than freeze (idle).
        pv_kw = float(slot_data.get("pv_kwh", slot_data.get("pv_forecast_kwh", 0.0)) or 0.0) * 4
        water_kw = float(slot_data.get("water_heating_kw", 0.0) or 0.0)
        ev_charging_kw = float(slot_data.get("ev_charging_kw", 0.0) or 0.0)
        soc_target = int(slot_data.get("soc_target_percent", slot_data.get("soc_target", 50)) or 50)
        soc_projected = int(
            slot_data.get("projected_soc_percent", slot_data.get("soc_projected", 50)) or 50
        )

        # Parse per-device EV charger plans (new multi-device format)
        raw_ev_chargers = slot_data.get("ev_chargers")
        ev_charger_plans: dict[str, float] = {}
        if isinstance(raw_ev_chargers, dict):
            typed_chargers = cast("dict[str, Any]", raw_ev_chargers)
            ev_charger_plans = {
                str(k): float(cast("float | str", v)) for k, v in typed_chargers.items()
            }
        elif not raw_ev_chargers and ev_charging_kw > 0 and self.config.ev_chargers:
            # Backward compat: old-format schedule only has aggregate ev_charging_kw;
            # map it to the first configured charger so per-device control still works.
            ev_charger_plans = {self.config.ev_chargers[0].id: ev_charging_kw}

        # Parse per-device water heater plans (new multi-device format)
        raw_water_heaters = slot_data.get("water_heaters")
        water_heater_plans: dict[str, float] = {}
        if isinstance(raw_water_heaters, dict):
            for k, v in raw_water_heaters.items():  # type: ignore[union-attr]
                if isinstance(v, dict):
                    water_heater_plans[str(k)] = float(v.get("heating_kw", 0.0))  # type: ignore[arg-type]
                else:
                    water_heater_plans[str(k)] = float(v)  # type: ignore[arg-type]

        # Parse water heating boost flags
        raw_boost = slot_data.get("water_heating_boost")
        water_heating_boost: dict[str, bool] = {}
        if isinstance(raw_boost, dict):
            for k, v in raw_boost.items():  # type: ignore[union-attr]
                water_heating_boost[str(k)] = bool(v)  # type: ignore[arg-type]

        # Spa bathing plan mode per heater ("solver" | "shadow" | "fallback").
        raw_bathing = slot_data.get("water_heater_bathing")
        water_heater_bathing: dict[str, str] = {}
        if isinstance(raw_bathing, dict):
            for k, v in raw_bathing.items():  # type: ignore[union-attr]
                if isinstance(v, str):
                    water_heater_bathing[str(k)] = v  # type: ignore[arg-type]

        # Parse custom entity active flag
        custom_entity_active = bool(slot_data.get("custom_entity_active", False))

        # Parse per-sink ladder states. Old schedule files (pre-ladder) only carry
        # custom_entity_active — map it to the legacy sink BY IDENTITY (id, then
        # entity match against the legacy custom_entity block), never by position:
        # a migrated multi-rung ladder may have a different device at index 0.
        raw_sinks = slot_data.get("sinks")
        sinks: dict[str, bool] = {}
        if isinstance(raw_sinks, dict):
            for k, v in raw_sinks.items():  # type: ignore[union-attr]
                sinks[str(k)] = bool(v)  # type: ignore[arg-type]
        elif self.config.excess_pv.sinks:
            legacy_entity = self.config.excess_pv.custom_entity.entity
            legacy_rung = next(
                (
                    s
                    for s in self.config.excess_pv.sinks
                    if s.id == "custom_entity"
                    or (legacy_entity is not None and s.entity == legacy_entity)
                ),
                None,
            )
            if legacy_rung is not None:
                sinks = {legacy_rung.id: custom_entity_active}
            elif len(self.config.excess_pv.sinks) == 1:
                # Single-rung ladder: mapping is unambiguous even without an id match.
                sinks = {self.config.excess_pv.sinks[0].id: custom_entity_active}
            else:
                # Multi-rung ladder with no identifiable legacy rung: leave all sinks
                # off for this stale pre-ladder slot (safe direction) and say so.
                logger.warning(
                    "Pre-ladder schedule slot carries custom_entity_active=%s but no "
                    "configured sink matches the legacy custom_entity rung - leaving "
                    "all sinks off until the next plan regenerates",
                    custom_entity_active,
                )

        return SlotPlan(
            charge_kw=charge_kw,
            discharge_kw=discharge_kw,
            export_kw=export_kw,
            load_kw=load_kw,
            pv_kw=pv_kw,
            water_kw=water_kw,
            ev_charging_kw=ev_charging_kw,
            soc_target=soc_target,
            soc_projected=soc_projected,
            ev_charger_plans=ev_charger_plans,
            water_heater_plans=water_heater_plans,
            water_heating_boost=water_heating_boost,
            water_heater_bathing=water_heater_bathing,
            custom_entity_active=custom_entity_active,
            sinks=sinks,
            # None (NOT 0.0) when the schedule lacks the field or the slot is stale:
            # a coerced 0.0 read as "export is worthless" defeats every fail-closed
            # price gate downstream (water surplus-boost, cyclic gates, C3).
            export_price_sek_kwh=_parse_optional_price(slot_data.get("export_price_sek_kwh")),
        )

    async def _current_import_price(self) -> float | None:
        """Import price for the current hour, or None when prices are unreadable.

        Memoized per hour: this runs on every tick for every idle-hold heater, and
        the price series it reads only changes hourly.

        NOTE: on a 15-minute feed this is NOT the current slot's price. The match
        below is ``st <= now < st + 1h`` and takes the first hit, so it returns the
        slot that began 45-60 min ago, and the per-hour memo then holds that value
        for up to another hour (45-105 min old in all). Existing callers were tuned
        against this behaviour and it is left alone; anything that needs the price
        of the slot containing ``now`` should use _slot_import_price().
        """
        try:
            import pytz

            from backend.core.prices import get_nordpool_data

            tz = pytz.timezone(self.config.timezone)
            now = datetime.now(tz)
            hour_key = now.replace(minute=0, second=0, microsecond=0).isoformat()
            cached = self._import_price_cache
            if cached is not None and cached[0] == hour_key:
                return cached[1]

            prices = await get_nordpool_data("config.yaml")
            if not prices:
                return None
            for p in prices:
                st = p.get("start_time")
                if st and st <= now < st + timedelta(hours=1):
                    raw = p.get("import_price_sek_kwh")
                    if raw is None:
                        return None
                    price = float(raw)
                    self._import_price_cache = (hour_key, price)
                    return price
        except Exception as e:
            logger.debug("Idle-hold: import price unavailable: %s", e)
        return None

    async def _slot_import_price(self) -> float | None:
        """Import price of the feed slot that contains NOW (15 min or an hour,
        whatever the feed delivers), or None when unknown.

        Same series as _current_import_price, without its lag; memoised per
        15-minute slot through _forward_import_prices.
        """
        now_ts = datetime.now(pytz.timezone(self.config.timezone)).timestamp()
        for start_ts, end_ts, price in await self._forward_import_prices():
            if start_ts <= now_ts < end_ts:
                return price
        return None

    async def _forward_import_prices(self) -> tuple[tuple[float, float, float], ...]:
        """Forward IMPORT-price curve as (start_ts, end_ts, sek_per_kwh), epoch seconds.

        Feeds the EV deadline floor's front-loading. Empty on any failure, which the
        servo treats as "no curve" and falls back to the legacy urgency ramp — so a
        Nordpool outage degrades to yesterday's behaviour rather than to a wrong plan.

        IMPORT price (spot + VAT/fees/transfer), not raw spot: the decision being made
        is "which quarter is cheapest to BUY in", and the fixed per-kWh adders shift
        every slot equally while VAT scales them — ordering by spot alone would rank a
        negative-spot hour differently from what it actually costs.

        Memoized per 15-min slot: run() calls this every tick.
        """
        try:
            import pytz

            from backend.core.prices import get_nordpool_data

            tz = pytz.timezone(self.config.timezone)
            now = datetime.now(tz)
            slot_key = now.replace(
                minute=(now.minute // 15) * 15, second=0, microsecond=0
            ).isoformat()
            cached = self._forward_price_cache
            if cached is not None and cached[0] == slot_key:
                return cached[1]

            now_ts = now.timestamp()
            curve: list[tuple[float, float, float]] = []
            for p in await get_nordpool_data("config.yaml") or []:
                start, end, price = (
                    p.get("start_time"),
                    p.get("end_time"),
                    p.get("import_price_sek_kwh"),
                )
                if start is None or end is None or price is None:
                    continue
                end_ts = end.timestamp()
                if end_ts <= now_ts:
                    continue  # already past
                curve.append((start.timestamp(), end_ts, float(price)))
            out = tuple(curve)
            self._forward_price_cache = (slot_key, out)
            return out
        except Exception as e:
            logger.debug("EV surplus: forward price curve unavailable: %s", e)
            return ()

    async def _current_spot_price(self) -> float | None:
        """Raw day-ahead spot (excl. VAT/fees) for the current 15-min slot, or None.

        Memoized per slot start. The EV servo's price tiers are written in spot terms;
        this is their primary source — the HA price_entity is only a fallback (it
        produced a stuck literal 0 during the 2026-08-24 Nordpool outage, which a
        value check cannot catch since genuinely negative/zero spot is legitimate).
        """
        try:
            import pytz

            from backend.core.prices import get_nordpool_data

            tz = pytz.timezone(self.config.timezone)
            now = datetime.now(tz)
            slot_key = now.replace(
                minute=(now.minute // 15) * 15, second=0, microsecond=0
            ).isoformat()
            cached = self._spot_price_cache
            if cached is not None and cached[0] == slot_key:
                return cached[1]

            prices = await get_nordpool_data("config.yaml")
            if not prices:
                return None
            for p in prices:
                st = p.get("start_time")
                et = p.get("end_time")
                if st and et and st <= now < et:
                    raw = p.get("spot_price_sek_kwh")
                    if raw is None:
                        return None
                    price = float(raw)
                    self._spot_price_cache = (slot_key, price)
                    return price
        except Exception as e:
            logger.debug("EV surplus: internal spot price unavailable: %s", e)
        return None

    async def _price_window(
        self, hours: float = 24.0, field: str = "import_price_sek_kwh"
    ) -> list[float]:
        """A rolling window of `hours` worth of prices, future-first.

        ``field`` selects the series. A percentile ceiling is only meaningful against
        the series the compared price comes FROM: under surplus the effective price is
        the EXPORT price, and export runs roughly a krona below import here, so an
        export price measured against an import percentile clears almost any ceiling
        and the gate quietly stops gating.

        NOT a calendar day (owner: "dynamiskt mot period och inte per dygn"), and not
        future-only either: Nordpool publishes today and tomorrow and nothing older, so
        the forward series runs out after ~12-36 h depending on the hour. Asking for a
        longer window than that can only be satisfied backwards, so whatever the future
        cannot supply is backfilled from today's already-passed hours. The hard ceiling
        is the feed itself — roughly 48 h, today 00:00 to tomorrow 23:45; beyond that
        would need the recorder.

        Memoised per hour alongside the spot price — the series only moves hourly and
        this runs every tick for every heater with a percentile ceiling.
        """
        try:
            import pytz

            from backend.core.prices import get_nordpool_data

            tz = pytz.timezone(self.config.timezone)
            now = datetime.now(tz)
            # Keyed on the ASK as well as the hour: two callers wanting different
            # spans or different series in the same hour must not share one answer.
            key = (
                now.replace(minute=0, second=0, microsecond=0).isoformat(),
                field,
                round(hours, 1),
            )
            cached = self._price_window_cache
            if cached is not None and cached[0] == key:
                return cached[1]

            prices = [
                p
                for p in (await get_nordpool_data("config.yaml") or [])
                if p.get("start_time") and p.get(field) is not None
            ]
            prices.sort(key=lambda p: p["start_time"])
            horizon = now + timedelta(hours=hours)
            forward = [
                float(p[field]) for p in prices if now <= p["start_time"] < horizon
            ]
            want = max(1, round(hours))
            window = forward
            if len(forward) < want:
                past = [
                    float(p[field]) for p in prices if p["start_time"] < now
                ]
                window = past[-(want - len(forward)) :] + forward
            logger.debug(
                "Price window (%s): %d samples for a %.0f h ask (%d forward, %d backfilled)",
                field, len(window), hours, len(forward), len(window) - len(forward),
            )
            self._price_window_cache = (key, window)
            return window
        except Exception as e:
            logger.debug("Price window unavailable: %s", e)
        return []

    async def _water_wtp_by_device(self) -> dict[str, float]:
        """Each priority-bearing heater's willingness-to-pay right now, SEK/kWh.

        Resolved through the planner's own config path (build_load_priorities) and, for a
        dynamic-percentile load, the same percentile rule (dynamic_wtp_from_prices) over
        the executor's rolling import window. The executor's window backfills already-
        passed hours when the forward series is short, so the number can differ from the
        planner's forward-only one by a few öre; it is a ceiling, not a bid.

        Empty when load_priority is off or unreadable — the boost then falls back to its
        percentile ceiling exactly as before.
        """
        full = cast("dict[str, Any]", getattr(self, "_full_config", None) or {})
        try:
            from planner.solver.adapter import (
                build_load_priorities,
                dynamic_wtp_from_prices,
            )

            enabled, prios = build_load_priorities(full)
        except Exception as exc:  # a bad block must never break the water tick
            logger.debug("Water WTP: load_priority unreadable: %s", exc)
            return {}
        if not enabled:
            return {}
        out: dict[str, float] = {}
        for dev in self.config.water_heater_devices:
            lp = prios.get(dev.id)
            if lp is None:
                continue
            wtp: float | None
            if lp.dynamic_percentile is None:
                wtp = lp.base_wtp_sek_per_kwh + lp.rank_epsilon_sek_per_kwh
            else:
                window = await self._price_window(float(lp.dynamic_window_hours or 24.0))
                wtp = dynamic_wtp_from_prices(window, lp.dynamic_percentile, len(window))
            if wtp is not None and wtp > 0.0:
                out[dev.id] = float(wtp)
        return out

    def _heater_surplus_ceiling(self, device: Any, ctx: dict[str, Any]) -> float | None:
        """The BOOST-side ceiling, measured against the series it is compared with.

        A heater with a willingness-to-pay uses THAT, and nothing else. Spare PV costs
        the export revenue foregone; the heater is worth its WTP; boost when the first is
        below the second. Live 2026-09-14 14:50 the spa was refused all afternoon
        ("price 1.77 > 1.25") while 10 kW exported: its P40-of-export ceiling sat under
        tonight's cheap hours, so no midday hour could pass, though every kWh sold at 1.77
        was worth ~2.0 to the spa. The daily absorb cap still bounds how much it takes.
        A configured surplus_boost_max_price_percentile is superseded for such heaters
        and says so once.

        should_boost_on_surplus prefers the EXPORT price — spare PV costs the revenue
        foregone, not import — but its ceiling used to come from _heater_price_ceiling,
        a percentile of the IMPORT window. Export runs about a krona below import here,
        so the ceiling cleared nearly everything: on this site's real 48 h window the
        spa's P30 import ceiling of 2.01 SEK/kWh admitted 98.1% of hours, and P40 and
        above admitted 100%. The gate could not refuse even the most expensive hour.

        Unset => fall through to the old ceiling, so a site that has not chosen a
        surplus percentile sees exactly today's behaviour.
        """
        pct = getattr(device, "surplus_boost_max_price_percentile", None)
        dev_id = getattr(device, "id", None)
        wtp = cast("dict[str, float]", ctx.get("wtp_by_device") or {}).get(str(dev_id))
        if wtp is not None:
            if pct is not None:
                logged = cast("set[str]", self.__dict__.setdefault("_surplus_wtp_logged", set()))
                if str(dev_id) not in logged:
                    logged.add(str(dev_id))
                    logger.info(
                        "Water surplus-boost %s: ceiling is the heater's WTP %.2f SEK/kWh; "
                        "surplus_boost_max_price_percentile=%s is superseded for heaters "
                        "with a load_priority entry",
                        dev_id, wtp, pct,
                    )
            return wtp
        if pct is None:
            return self._heater_price_ceiling(device, ctx)
        cap = price_percentile(ctx.get("export_price_window") or [], float(pct))
        if cap is not None:
            return cap
        # An unreadable export series must not silently REMOVE the ceiling — fall back
        # to the absolute value, which fails closed on an unknown price.
        return getattr(device, "idle_hold_max_price_sek_per_kwh", None)

    def _heater_price_ceiling(self, device: Any, ctx: dict[str, Any]) -> float | None:
        """This heater's effective price ceiling: percentile of the window, else absolute."""
        pct = getattr(device, "idle_hold_max_price_percentile", None)
        if pct is not None:
            cap = price_percentile(ctx.get("price_window") or [], float(pct))
            if cap is not None:
                return cap
            # An unreadable price series must not silently REMOVE the ceiling — fall
            # back to the absolute value, which fails closed on an unknown price.
        return getattr(device, "idle_hold_max_price_sek_per_kwh", None)

    async def _signed_power(self, entity: str | None, inverted: bool) -> float | None:
        """Read a signed power sensor in W, or None when it is unreadable."""
        if not entity or not self.ha_client:
            return None
        raw = await self.ha_client.get_state_value(entity)
        if raw in (None, "", "unknown", "unavailable"):
            return None
        try:
            value = float(raw)
        except (ValueError, TypeError):
            return None
        return -value if inverted else value

    async def _vacation_active(self) -> bool:
        """Is the house away? The SAME answer the planner gives
        (planner/vacation_rules.resolve_vacation_enabled): a wired
        input_sensors.vacation_mode boolean decides in both directions, otherwise
        the config flag the UI's vacation button sets. Reading only the entity left
        the executor at home while the planner was away whenever vacation was
        started from the UI on a site without the boolean.
        """
        cfg = self._full_config
        flag = bool(
            cast("Any", cast("Any", cfg.get("water_heating") or {}).get("vacation_mode") or {}).get(
                "enabled", False
            )
        )
        entity = str(cast("Any", cfg.get("input_sensors") or {}).get("vacation_mode") or "").strip()
        ha_on = False
        if entity and self.ha_client:
            raw = await self.ha_client.get_state_value(entity)
            ha_on = str(raw).lower() in ("on", "true", "home")
        return resolve_vacation_enabled(flag, ha_on, bool(entity))

    def _config_entry(self, section: str, entry_id: str) -> dict[str, Any] | None:
        """The raw config entry ``section[]`` with this id (None when absent)."""
        for entry in cast(
            "Any", cast("Any", getattr(self, "_full_config", None) or {}).get(section, []) or []
        ):
            if (
                isinstance(entry, dict)
                and str(cast("dict[str, Any]", entry).get("id", "")) == entry_id
            ):
                return cast("dict[str, Any]", entry)
        return None

    def _water_on_vacation(self, device: Any, ctx: dict[str, Any] | None) -> bool:
        """True => this tank follows vacation now: away, and not exclude_from_vacation
        (the planner keeps an excluded tank on normal heating, so must we)."""
        if not ctx or not ctx.get("vacation"):
            return False
        return not excluded_from_vacation(
            self._config_entry("water_heaters", str(getattr(device, "id", "")))
        )

    async def _water_energy_ctx(
        self, state: SystemState, export_price: float | None
    ) -> dict[str, Any]:
        """Grid, battery and price for the water decisions — read ONCE per tick.

        Per-heater reads would multiply the same three entity fetches by the number of
        tanks every tick for no new information.
        """
        sensors = self._full_config.get("input_sensors", {})
        # Surplus is not the same as export: on a sunny morning the meter reads ~0
        # while the battery soaks 8 kW of PV. Mind the two clashing sign conventions
        # — see battery_charge_w() in executor/water_hold.py.
        battery_w = battery_charge_w(
            servo_signed_w=await self._signed_power(
                cast("Any", self._full_config.get("executor", {}).get("ev_surplus", {}) or {}).get(
                    "battery_power_entity"
                ),
                False,
            ),
            house_signed_w=await self._signed_power(
                sensors.get("battery_power"),
                bool(sensors.get("battery_power_inverted")),
            ),
        )
        price = await self._current_import_price()
        if price is not None:
            state.current_import_price = price

        vacation = await self._vacation_active()

        needs_fuse = any(
            getattr(d, "fuse_shed", False) for d in self.config.water_heater_devices
        )
        phase_currents: dict[str, float] | None = None
        fuse_budget: float | None = None
        srv = getattr(self, "_ev_surplus", None)
        if needs_fuse and srv is not None and self.ha_client:
            fuse_budget = srv.fuse_budget_a
            if fuse_budget is not None:
                phase_currents = await srv.read_phase_currents(
                    self.ha_client, time.time()
                )

        # One window serves every percentile consumer this tick — the tanks' idle-hold
        # ceilings and the pumps' opportunistic gates alike. Take the LONGEST hours any
        # of them asked for: a percentile over a superset is still computable, a missing
        # tail is not.
        window_hours: list[float] = [
            float(getattr(d, "idle_hold_price_window_hours", 24.0))
            for d in self.config.water_heater_devices
            if getattr(d, "idle_hold_max_price_percentile", None) is not None
            or getattr(d, "surplus_boost_max_price_percentile", None) is not None
        ]
        window_hours += [
            float(c.price_window_hours)
            for c in self.config.cyclic_loads
            if c.enabled
            and (
                c.max_price_percentile is not None
                or c.presence_max_price_percentile is not None
            )
        ]
        # Gates that compare an EXPORT price under surplus need the export series to
        # take a percentile of; comparing it against import percentiles clears almost
        # any ceiling. That is true of the pumps' opportunistic gates and — since the
        # 2026-09-08 audit — of the tanks' surplus BOOST too. The tanks' idle-hold keeps
        # the import series it has always used: it commands no heat, only skips an
        # off-write, so a mis-denominated ceiling there is cheap. The boost is where the
        # energy actually gets bought.
        needs_export_window = any(
            c.enabled and c.surplus_run and c.max_price_percentile is not None
            for c in self.config.cyclic_loads
        ) or any(
            getattr(d, "surplus_boost_max_price_percentile", None) is not None
            for d in self.config.water_heater_devices
        )
        return {
            "price_window": (
                await self._price_window(max(window_hours))
                if window_hours
                else []
            ),
            "export_price_window": (
                await self._price_window(
                    max(window_hours), field="export_price_sek_kwh"
                )
                if window_hours and needs_export_window
                else []
            ),
            # Only the boost reads it; skip the work on sites that never boost.
            "wtp_by_device": (
                await self._water_wtp_by_device()
                if any(getattr(d, "surplus_boost", False) for d in self.config.water_heater_devices)
                else {}
            ),
            "phase_currents": phase_currents,
            "fuse_budget_a": fuse_budget,
            "grid_w": await self._signed_power(
                sensors.get("grid_power"), bool(sensors.get("grid_power_inverted"))
            ),
            "battery_w": battery_w,
            "import_price": price,
            "export_price": export_price,
            "vacation": vacation,
        }

    async def _heater_override(self, device: Any) -> str:
        """This heater's manual override: auto / force_on / force_off.

        Expires after override_timeout_minutes (0 = never) so a forgotten force_on
        cannot quietly buy at peak for days. The clock starts when the selection is
        first SEEN, not when the helper changed — the executor may have been down.
        Anything unreadable or unrecognised degrades to auto, never to a stuck force.
        """
        entity = getattr(device, "override_entity", None)
        if not entity or not self.ha_client:
            return "auto"
        raw = await self.ha_client.get_state_value(entity)
        val = str(raw).strip().lower() if raw is not None else "auto"
        if val not in ("auto", "force_on", "force_off"):
            val = "auto"

        timeout_min = float(getattr(device, "override_timeout_minutes", 0.0) or 0.0)
        if val == "auto":
            self._override_since.pop(device.id, None)
            return "auto"
        if timeout_min <= 0:
            return val

        now = time.time()
        since, seen = self._override_since.get(device.id, (now, val))
        if seen != val:
            since = now
        self._override_since[device.id] = (since, val)
        if (now - since) >= timeout_min * 60.0:
            # Release the SELECTOR too, not just our own view of it. The expiry has
            # always worked internally, but it never reached the helper — so the UI kept
            # showing force_on while the system ran on auto, distinguishable only by a
            # log line that repeated every tick forever. See the EV twin in
            # ev_surplus_runtime._release_expired_override for the full account; the
            # in-memory clock also restarts on every add-on restart, so a forgotten
            # force could outlive its timeout indefinitely while the log claimed to be
            # counting it down.
            last = self._override_reset_ts.get(device.id, 0.0)
            if now - last >= _OVERRIDE_RESET_RETRY_S:
                self._override_reset_ts[device.id] = now
                logger.info(
                    "Water override %s: %s expired after %.0f min — releasing %s to auto",
                    device.id, val, timeout_min, entity,
                )
                # getattr: unit tests build a bare engine with only the fields the
                # override helper touches, so `config` may not exist. An engine with no
                # config cannot be trusted to know whether it may write, so treat that
                # as shadow — the gate may only ever suppress a write, never add one.
                shadow = bool(getattr(getattr(self, "config", None), "shadow_mode", True))
                if not shadow:
                    try:
                        await self.ha_client.set_select_option(entity, "auto")
                    except Exception as exc:
                        logger.warning(
                            "Water override %s: could not release %s to auto (%s) — "
                            "will retry", device.id, entity, exc,
                        )
            return "auto"
        return val

    async def _heater_power_w(self, device: Any) -> float | None:
        """This heater's measured draw, or None when unreadable."""
        if not device.power_entity or not self.ha_client:
            return None
        raw = await self.ha_client.get_state_value(device.power_entity)
        if raw in (None, "", "unknown", "unavailable"):
            return None
        with contextlib.suppress(ValueError, TypeError):
            return float(raw)
        return None

    def _isolated_failure(
        self, action_type: str, entity_id: str | None, exc: Exception, what: str
    ) -> ActionResult:
        """One load's exception as a loud failed ActionResult instead of a dead tick.

        The isolation contract the sink rungs established: the failure reaches
        recent_errors and the ws broadcast through the normal failed-result path,
        while every load and controller after it still runs. The 2026-08-20 outage
        was one AttributeError riding the outer async-actions catch — fate-sharing,
        not the bug itself, is what silenced the EV servo for 69 minutes.
        """
        logger.error("%s error (isolated): %s", what, exc)
        return ActionResult(
            action_type=action_type,
            success=False,
            message=f"{what} failed: {exc!s}",
            entity_id=entity_id,
            error_details=str(exc),
        )

    async def _actuate_cyclic_loads(
        self,
        slot: Any,
        water_ctx: dict[str, Any] | None,
        pause_cache: dict[str, bool],
        action_results: list[Any],
    ) -> None:
        """Drive the cyclic loads from the same plan the water heaters read.

        They share the solver primitive (see cyclic_loads_as_heater_specs), so the
        plan hands them back in water_heater_plans keyed by id; only the actuation
        differs. Precedence matches the heaters exactly — pause, fuse, override,
        plan — because a pool pump and a tank should not obey different rules about
        who outranks whom.
        """
        for load in self.config.cyclic_loads:
            # Exception-isolated per load, like the sink rungs: one pump's failure
            # is loud (failed ActionResult -> recent_errors + ws broadcast) but must
            # never stop the loads after it — or, via the outer async-actions catch,
            # the sinks and the EV servo. Fate-sharing here is what turned one
            # AttributeError into the 69-minute unmanaged-EV outage of 2026-08-20.
            try:
                # Every early exit below stops the opportunistic clock. Without this a
                # fuse shed or a control pause would keep billing the day's extra
                # budget for time the pump demonstrably did not run.
                if not load.enabled:
                    self._cyclic_extra_ts.pop(load.id, None)
                    continue
                # A room heater (mode: window) is gated LIVE, not from the plan slot.
                if load.mode == MODE_WINDOW:
                    await self._actuate_window_load(
                        load, slot, water_ctx, pause_cache, action_results
                    )
                    continue
                # Rent-out hands-off: never command a paused device on OR off.
                if await self._device_control_paused(
                    load.control_pause_entities, f"cyclic:{load.id}", load.id, pause_cache
                ):
                    self._cyclic_extra_ts.pop(load.id, None)
                    continue

                plans: dict[str, float] = slot.water_heater_plans or {}
                if load.id not in plans:
                    # ABSENT is not OFF. A plan that predates this load's config, or
                    # a kept-previous plan after a solver timeout, has no opinion
                    # about it — and 2026-08-21 07:26 showed what treating that as
                    # 0 kW does: both pumps switched off on the first tick after a
                    # timeout, the filter included, for the rest of the day. Hands
                    # off, and say so once rather than every minute.
                    if not self._cyclic_no_plan_logged.get(load.id):
                        self._cyclic_no_plan_logged[load.id] = True
                        logger.info(
                            "Cyclic %s: not in the current plan — leaving it alone",
                            load.id,
                        )
                    self._cyclic_extra_ts.pop(load.id, None)
                    continue
                self._cyclic_no_plan_logged.pop(load.id, None)
                planned_kw = float(plans.get(load.id, 0.0) or 0.0)
                want_on = planned_kw > 0.0

                # Fuse relief outranks the plan and the human alike.
                if load.fuse_shed and water_ctx is not None:
                    shed, why = should_shed_for_fuse(
                        phase_currents_a=water_ctx["phase_currents"],
                        budget_a=water_ctx["fuse_budget_a"],
                        heater_phases=load.phase_map,
                        grid_w=water_ctx["grid_w"] or 0.0,
                    )
                    if shed:
                        logger.warning(
                            "Cyclic FUSE SHED %s: %s — forcing off", load.id, why
                        )
                        self._cyclic_extra_ts.pop(load.id, None)
                        action_results.append(
                            await self.dispatcher.set_cyclic_load(
                                load.switch_entity, False, name=load.name
                            )
                        )
                        continue

                ovr = await self._heater_override(load)
                if ovr == "force_on":
                    want_on = True
                elif ovr == "force_off":
                    want_on = False
                if ovr != "auto":
                    prev = self._override_state.get(load.id)
                    if prev != ovr:
                        self._override_state[load.id] = ovr
                        logger.info("Cyclic override %s: %s", load.id, ovr)
                else:
                    self._override_state.pop(load.id, None)

                # Opportunistic extras go LAST: below the pause, the fuse guard and
                # the human, and only ever adding runtime the plan did not already ask
                # for. Skipped entirely under force_off — a human saying no outranks
                # sunshine.
                extra_running = False
                if not want_on and ovr != "force_off" and water_ctx is not None:
                    run, why = should_run_opportunistically(
                        plan_wants_on=False,
                        power_w=await self._heater_power_w(load),
                        grid_w=water_ctx["grid_w"],
                        battery_w=water_ctx["battery_w"],
                        load_power_w=load.power_kw * 1000.0,
                        import_price_sek_kwh=water_ctx["import_price"],
                        export_price_sek_kwh=water_ctx["export_price"],
                        import_price_window=water_ctx["price_window"],
                        export_price_window=water_ctx["export_price_window"],
                        surplus_run=load.surplus_run,
                        max_price_percentile=load.max_price_percentile,
                        presence_home=await self._anyone_home(load.presence_entities),
                        presence_max_price_percentile=load.presence_max_price_percentile,
                        extra_hours_today=self._cyclic_extra_hours(load.id),
                        max_extra_hours_per_day=load.max_extra_hours_per_day,
                    )
                    if run:
                        want_on = True
                        extra_running = True
                        if self._cyclic_extra_reason.get(load.id) != why:
                            self._cyclic_extra_reason[load.id] = why
                            logger.info("Cyclic %s extra run: %s", load.id, why)
                    elif self._cyclic_extra_reason.pop(load.id, None) is not None:
                        logger.info("Cyclic %s extra run ended: %s", load.id, why)

                self._note_cyclic_extra(load.id, time.time(), running=extra_running)

                action_results.append(
                    await self.dispatcher.set_cyclic_load(
                        load.switch_entity, want_on, name=load.name
                    )
                )
            except Exception as load_exc:
                action_results.append(
                    self._isolated_failure(
                        f"cyclic:{load.id}",
                        load.switch_entity,
                        load_exc,
                        f"Cyclic load {load.id} actuation",
                    )
                )

    def _window_runtime(self) -> WindowLoadRuntime:
        # Lazy, like the failure counters: unit tests build bare engines.
        runtime: WindowLoadRuntime | None = self.__dict__.get("_window_loads")
        if runtime is None:
            runtime = WindowLoadRuntime()
            self.__dict__["_window_loads"] = runtime
        return runtime

    async def _actuate_window_load(
        self,
        load: Any,
        slot: Any,
        water_ctx: dict[str, Any] | None,
        pause_cache: dict[str, bool],
        action_results: list[Any],
    ) -> None:
        """Drive one ``mode: window`` cyclic load (a room heater on a plug).

        Same precedence as every other load — control pause, fuse shed, the human's
        override — and only then the automatic decision, which here is a LIVE window
        gate plus an optional room thermostat (executor/window_load.py) instead of
        the plan slot: the plan may be a kept-previous one, or older than the last
        calendar edit. The plan slot is only the fallback for a gate that has been
        unreadable for a long time. Runs inside the caller's per-load isolation.
        """
        runtime = self._window_runtime()
        now = time.time()
        tz_name = self.config.timezone
        shadow = bool(self.config.shadow_mode)

        async def _status(state: str, reason: str, **shown: float | None) -> None:
            await runtime.publish(
                self.ha_client, load, state, reason, now, tz_name, shadow=shadow, **shown
            )

        async def _write(want_on: bool, *, gate_driven: bool) -> None:
            result = await self.dispatcher.set_cyclic_load(
                load.switch_entity, want_on, name=load.name
            )
            action_results.append(result)
            runtime.note_write(load.id, want_on, result, now, gate_driven=gate_driven)
            await self._note_window_write_verified(load, want_on, result)

        # Hands-off: never command a paused device on OR off. Unlike the other
        # loads, an UNREADABLE pause helper holds too (see pause_state).
        await runtime.restore_rule_state(self.ha_client, load, now)
        paused, pause_why = await runtime.pause_state(self.ha_client, load, now)
        await self._send_window_notice(runtime.pop_notice(load.id))
        if paused != PAUSE_CLEAR and runtime.end_peak_off_for_hold(load.id, now):
            # The one write a pause (or an unreadable pause helper) still gets: the
            # plug is off because WE switched it off for a price peak, and from here
            # on nobody runs that rule's clock. Hand it over ON, then hands off.
            logger.warning(
                "Window load %s: %s during a price peak-off — switching ON before "
                "leaving the plug alone",
                load.id, "paused" if paused == PAUSE_PAUSED else pause_why,
            )
            await _write(True, gate_driven=False)
        if paused == PAUSE_PAUSED:
            # The shared helper only for its once-per-episode log line; the answer
            # is already known, so it reads nothing.
            await self._device_control_paused(
                [pause_why], f"cyclic:{load.id}", load.id, {pause_why: True}
            )
            runtime.forget(load.id)
            await _status(STATE_PAUSED, "control pause — leaving the plug alone")
            return
        self._control_pause_logged.pop(f"cyclic:{load.id}", None)
        if paused == PAUSE_HOLD:
            await _status(STATE_PAUSE_UNKNOWN, pause_why)
            return

        # Fuse relief outranks the window and the human alike.
        if load.fuse_shed and water_ctx is not None:
            shed, why = should_shed_for_fuse(
                phase_currents_a=water_ctx["phase_currents"],
                budget_a=water_ctx["fuse_budget_a"],
                heater_phases=load.phase_map,
                grid_w=water_ctx["grid_w"] or 0.0,
            )
            if shed:
                logger.warning("Cyclic FUSE SHED %s: %s — forcing off", load.id, why)
                await _write(False, gate_driven=False)
                await _status(STATE_FUSE_SHED, why)
                return

        ovr = await self._heater_override(load)
        if ovr != "auto":
            if self._override_state.get(load.id) != ovr:
                self._override_state[load.id] = ovr
                logger.info("Cyclic override %s: %s", load.id, ovr)
            await _write(ovr == "force_on", gate_driven=False)
            await _status(
                STATE_OVERRIDE_ON if ovr == "force_on" else STATE_OVERRIDE_OFF,
                f"{load.override_entity} is {ovr}",
            )
            return
        self._override_state.pop(load.id, None)

        # Price rules (cheap early start, peak off) read the executor's own price
        # source; an unknown price disables the rules for the tick, not the heater.
        price: float | None = None
        price_window: list[float] = []
        if load.price_rules.enabled:
            price, price_window = await runtime.price_inputs(
                load, now, self._slot_import_price, self._price_window
            )
        # Vacation (opt-in, vacation.room_heaters_off): the room is held outside its
        # windows — off, or at its setback floor — however the calendar reads.
        # Below the pause, the fuse and the human: a force_on still heats a room.
        away = room_heaters_off(
            self._full_config.get("vacation"),
            await self._vacation_active(),
            self._config_entry("cyclic_loads", load.id),
        )
        decision = await runtime.decide(
            self.ha_client, load, slot.water_heater_plans or {}, now, tz_name,
            price=price, price_window=price_window, away=away,
        )
        prev_state = self.__dict__.setdefault("_window_state_logged", {})
        if prev_state.get(load.id) != decision.state:
            prev_state[load.id] = decision.state
            logger.info("Window load %s: %s (%s)", load.id, decision.state, decision.reason)
        await self._send_window_notice(decision.notice)
        if decision.want_on is not None:
            await _write(decision.want_on, gate_driven=True)
        await _status(
            decision.state, decision.reason,
            room_temp=decision.room_temp, target_temp=decision.target_temp,
            price_now=decision.price_now, early_threshold=decision.early_threshold,
            peak_threshold=decision.peak_threshold,
        )

    async def _send_window_notice(self, notice: tuple[str, str] | None) -> None:
        """One-time notice about a window-mode load (unknown gate, unreadable pause
        helper, and their recovery). Gated on notifications.on_error."""
        if notice is None or not self.config.notifications.on_error:
            return
        kind, text = notice
        await self.dispatcher._send_notification(  # type: ignore[protected-access]
            text,
            title=(
                "⚠️ Darkstar: element behöver tillsyn"
                if kind == "alert"
                else "Darkstar: element styrs normalt igen"
            ),
        )

    async def _note_window_write_verified(
        self, load: Any, want_on: bool, result: Any
    ) -> None:
        """Escalate a plug that keeps ignoring us (same ladder as the tanks).

        A service call that FAILS is already loud (failed ActionResult ->
        recent_errors, ws broadcast, _track_command_failures). What that path cannot
        see is the call that succeeds while the plug never changes — a plug that
        dropped off the network — so the read-back is counted here: three ticks in
        a row without the switch reading what we asked for notifies once, and once
        more when it follows again.
        """
        if not result.success:
            return
        ok = True if result.skipped else result.verification_success is True
        key = f"cyclic:{load.id}"
        new, signal = note_attempt(self._verify_state.get(key, VerifyState()), ok=ok)
        self._verify_state[key] = new
        wanted = "on" if want_on else "off"
        if signal is VerifySignal.ALERT:
            logger.error(
                "Window load %s: %s still reads %r after %d commands to turn %s",
                load.id, load.switch_entity, result.verified_value, new.streak, wanted,
            )
            await self.dispatcher.notify_unverified(
                load.name or load.id,
                f"{load.switch_entity} läser {result.verified_value!r} efter "
                f"{new.streak} kommandon ({wanted}).",
            )
        elif signal is VerifySignal.RECOVERED:
            logger.info("Window load %s: the plug follows commands again", load.id)
            await self.dispatcher.notify_unverified(
                load.name or load.id, "uttaget följer kommandon igen.", recovered=True
            )

    async def _release_load_balancer(self) -> list[str]:
        """Write back every cap/shed the balancer still holds, then forget them."""
        if not self._balancer_actuator.holds_anything:
            return []
        srv = self._ev_surplus
        chargers = list(getattr(srv.cfg, "chargers", []) or []) if srv is not None else []
        servo_a = {c.id: srv.commanded_current_a(c.id) for c in chargers} if srv else {}
        released = await self._balancer_actuator.release_all(
            self.ha_client,
            chargers={c.id: c for c in chargers},
            servo_a=servo_a,
            loads={ld.device_id: ld for ld in self.config.load_balancing.loads},
            shadow=self.config.shadow_mode,
        )
        for line in released:
            logger.warning("Load balancer RELEASED: %s", line)
        return released

    async def _observe_load_balancer(self, decision: Any, *, manual: bool = False) -> None:
        """Run one balancer tick: log/expose what it decides, act only if allowed.

        ``manual`` (executor.manual_override_entity on): only charger-current
        REDUCTIONS below what is in force are applied (Easee dynamic limit, or a
        switch pause — the actuator's own paths). No release, no restore, no shed of
        loads: the human owns everything else, and a cap held at manual entry stays
        until manual ends.

        Observe-only unless load_balancing.actuate is true: the live guard (S4
        fuse_guard clamp + HA automation) decides the same question, and two
        guards acting at once is worse than either alone. Its anti-flap, ledger
        and fuse-heat state advance normally, so what is logged is genuinely what
        it would have done. Wiring is in load_balancer_bridge (pure, tested);
        writes are confined to load_balancer_actuator.
        """
        srv = self._ev_surplus
        if srv is None:
            return
        lb_cfg = self.config.load_balancing
        if self._load_balancer.config is not lb_cfg:  # hot config reload
            self._load_balancer.configure(lb_cfg, self.config.interval_seconds)

        phase_current, updated_at = await read_phase_samples(
            self.ha_client, dict(getattr(srv.cfg, "fuse_phase_entities", {}) or {})
        )
        now = datetime.now(pytz.timezone(self.config.timezone))

        chargers = list(getattr(srv.cfg, "chargers", []) or [])
        servo_a = {c.id: srv.commanded_current_a(c.id) for c in chargers}
        evs = ev_entries(
            chargers,
            setpoints_a={
                cid: self._balancer_actuator.applied_setpoint_a(cid, a)
                for cid, a in servo_a.items()
            },
            targets_a=servo_a,
        )
        sheds = shed_entries(lb_cfg.loads)
        profile = getattr(self, "inverter_profile", None)
        battery = battery_entry(
            decision,
            self.config.controller,
            grid_w=getattr(srv, "last_grid_w", None),
            battery_w=getattr(srv, "last_battery_w", None),
            control_unit=(
                profile.behavior.control_unit
                if profile is not None
                else self.config.inverter.control_unit
            ),
        )
        entries = ordered_entries(lb_cfg.give_way_order, evs, sheds, battery)

        status = self._load_balancer.tick(now, phase_current, updated_at, entries)
        self._last_balancer_status = status

        if manual:
            if lb_cfg.actuate:
                self._balancer_applied = await self._apply_balancer_reductions(
                    status, {c.id: c for c in chargers}, servo_a
                )
                for line in self._balancer_applied:
                    logger.warning("Load balancer ACTED (manual override, reduce-only): %s", line)
        elif lb_cfg.actuate:
            self._balancer_applied = await self._balancer_actuator.apply(
                self.ha_client,
                status,
                chargers={c.id: c for c in chargers},
                servo_a=servo_a,
                loads={ld.device_id: ld for ld in lb_cfg.loads},
                shadow=self.config.shadow_mode,
            )
            for line in self._balancer_applied:
                logger.warning("Load balancer ACTED: %s", line)
        else:
            # actuate off: hand back anything still held from when it was on.
            self._balancer_applied = await self._release_load_balancer()

        # Summary on STATE CHANGE only (per-entry changes are logged by the core).
        if status.state != self._last_logged_balancer_state:
            self._last_logged_balancer_state = status.state
            logger.info(
                "Load balancer (%s) %s: %s | phases %s | would: %s",
                "ACTUATING" if lb_cfg.actuate else "OBSERVE, not acting",
                status.state,
                status.reason,
                {f"L{p}": round(a, 1) for p, a in status.phase_current_a.items()},
                would_summary(status),
            )

    async def _anyone_home(self, entities: list[str]) -> bool | None:
        """Is anyone on this load's presence list home? None when nothing is readable."""
        if not entities or not self.ha_client:
            return None
        states: list[str | None] = []
        for entity in entities:
            with contextlib.suppress(Exception):
                raw = await self.ha_client.get_state_value(entity)
                states.append(None if raw is None else str(raw))
        return anyone_home(states)

    def _cyclic_extra_hours(self, load_id: str) -> float:
        """Opportunistic run-time already spent by this load in the current local day."""
        day, hours = self._cyclic_extra.get(load_id, ("", 0.0))
        return hours if day == self._local_day() else 0.0

    def _local_day(self) -> str:
        """Today in the SITE's timezone. The container runs local time but comparators
        that assume UTC have stalled this system before — so be explicit."""
        import pytz

        return datetime.now(pytz.timezone(self.config.timezone)).strftime("%Y-%m-%d")

    def _note_cyclic_extra(self, load_id: str, now: float, *, running: bool) -> None:
        """Fold this tick's elapsed time into the day's opportunistic budget.

        Measured from tick to tick rather than from a commanded start, so a run that
        the fuse guard or a force_off cuts short is billed only for what it actually
        drew. The delta is capped at an hour to keep a clock jump from swallowing the
        whole budget in one tick.

        Held in memory only: a restart hands the load a fresh budget. That is the mild
        direction of the two — the price gates still apply and the planner's floor is
        untouched — but it is a real limitation, not a rounding error.
        """
        day = self._local_day()
        stored_day, hours = self._cyclic_extra.get(load_id, (day, 0.0))
        if stored_day != day:
            stored_day, hours = day, 0.0
        last = self._cyclic_extra_ts.get(load_id)
        if running and last is not None and 0.0 < (now - last) <= 3600.0:
            hours += (now - last) / 3600.0
        self._cyclic_extra[load_id] = (stored_day, hours)
        if running:
            self._cyclic_extra_ts[load_id] = now
        else:
            self._cyclic_extra_ts.pop(load_id, None)

    async def _note_write_verified(
        self, device: Any, *, ok: bool, detail: str
    ) -> None:
        """Fold one appliance check into the escalation state and notify on change."""
        threshold = int(getattr(device, "drift_alert_after", 3) or 0)
        if threshold <= 0 or not getattr(device, "state_entity", None):
            return
        prev = self._verify_state.get(device.id, VerifyState())
        new, signal = note_attempt(prev, ok=ok, threshold=threshold)
        self._verify_state[device.id] = new
        if signal is VerifySignal.ALERT:
            logger.error(
                "Water %s: %d consecutive failed corrections — %s",
                device.id, new.streak, detail,
            )
            await self.dispatcher.notify_unverified(
                getattr(device, "name", None) or device.id,
                f"{detail} — {new.streak} misslyckade rättningar i rad.",
            )
        elif signal is VerifySignal.RECOVERED:
            logger.info("Water %s: appliance follows commands again", device.id)
            await self.dispatcher.notify_unverified(
                getattr(device, "name", None) or device.id,
                "apparaten följer kommandon igen.",
                recovered=True,
            )

    async def _water_appliance_drift(
        self, device: Any, intended: Any, off_temp: Any, power_w: float | None
    ) -> tuple[bool, str]:
        """Has the real appliance drifted from what we intend? (needs state_entity)"""
        if not getattr(device, "state_entity", None) or not self.ha_client:
            return False, ""
        raw = await self.ha_client.get_state(device.state_entity)
        state = None
        setpoint = None
        if isinstance(raw, dict):
            state = raw.get("state")
            attrs = cast("Any", raw.get("attributes") or {})
            sp = attrs.get("temperature")
            if isinstance(sp, int | float):
                setpoint = float(sp)
        return detect_appliance_drift(
            intended_temp=None if intended is None else float(intended),
            off_temp=None if off_temp is None else float(off_temp),
            appliance_state=state,
            appliance_setpoint_c=setpoint,
            power_w=power_w,
            idle_power_w=float(getattr(device, "idle_power_w", 100.0)),
        )

    def _boost_blocked(
        self,
        device: Any,
        ctx: dict[str, Any] | None,
        group_used_kw: dict[str, float],
    ) -> str | None:
        """Why a manual boost must leave this heater off, or None to boost it.

        Fuse first (same test as the planned path), then the shared-feed groups:
        members are admitted in config order until the group's ceiling is reached.
        ``group_used_kw`` accumulates across the devices of one tick.
        """
        if ctx is not None and getattr(device, "fuse_shed", False):
            shed, why = should_shed_for_fuse(
                phase_currents_a=ctx["phase_currents"],
                budget_a=ctx["fuse_budget_a"],
                heater_phases=getattr(device, "phase_map", ()),
                grid_w=ctx["grid_w"] or 0.0,
            )
            if shed:
                return f"fuse — {why}"
        groups: list[LoadGroupConfig] = (
            getattr(getattr(self, "config", None), "load_groups", None) or []
        )
        power_kw = float(getattr(device, "power_kw", 0.0) or 0.0)
        mine = [g for g in groups if device.id in g.members]
        for grp in mine:
            used = group_used_kw.get(grp.id, 0.0)
            if used + power_kw > float(grp.max_power_kw) + 1e-6:
                return (
                    f"group {grp.id}: {used:.1f} kW already boosted, "
                    f"+{power_kw:.1f} kW exceeds {grp.max_power_kw:.1f} kW"
                )
        for grp in mine:
            group_used_kw[grp.id] = group_used_kw.get(grp.id, 0.0) + power_kw
        return None

    def _in_a_load_group(self, device_id: str) -> bool:
        groups: list[LoadGroupConfig] = (
            getattr(getattr(self, "config", None), "load_groups", None) or []
        )
        return any(device_id in g.members for g in groups)

    async def _note_group_saturation(
        self, device: Any, power_w: float | None, now_ts: float
    ) -> None:
        """Track whether a grouped device is switched on but no longer drawing.

        The distinction this exists to draw, and the ONLY reason it reads the relay:

            SHED     relay OPEN,  ~0 W  -> keeps its claim. The phase guard cut it and
                                          it resumes the moment the guard lets go.
            SATURATED relay CLOSED, ~0 W -> releases its claim. The thermostat is
                                          satisfied; holding the group's budget buys
                                          nobody anything.

        Both read 0 W, which is why 2026-09-02's gate deliberately judged the COMMAND
        and not the power. That was right. It was also blind to the second row, and on
        2026-09-06 the second row cost the spa the cheapest 3.5 hours of the day.

        Fail-safe throughout: anything unreadable, ambiguous, or merely momentary leaves
        the claim standing. A device only stops holding the budget on positive evidence.
        """
        did = getattr(device, "id", None)
        if not did:
            return
        if float(getattr(self.config, "group_release_after_s", 0.0) or 0.0) <= 0.0:
            self._group_idle_since.pop(did, None)
            return
        if not self._in_a_load_group(did):
            return
        dispatcher = getattr(self, "dispatcher", None)
        target = getattr(device, "target_entity", None)
        # Not claiming anything, so there is nothing to release.
        if dispatcher is None or not dispatcher.water_claims_supply(target):
            self._group_idle_since.pop(did, None)
            return
        # Cheap tests first. The relay read below is an extra HA round-trip, and a tick
        # is already 100% HTTP-bound — so only pay for it once the power says it might
        # matter.
        if power_w is None:
            self._group_idle_since.pop(did, None)
            return
        scale = float(getattr(device, "power_scale", 1.0) or 1.0)
        idle_w = float(getattr(device, "idle_power_w", 100.0) or 100.0)
        if abs(power_w * scale) >= idle_w:
            # Drawing. Any real draw resets the clock outright — a tank that starts
            # re-heating must get its budget back on the very next tick, not after a
            # second dwell.
            self._group_idle_since.pop(did, None)
            return
        # A relay we cannot read as a plain switch tells us nothing about shed-vs-
        # satisfied, and guessing here would re-create the collision the gate prevents.
        if not target or not str(target).startswith("switch."):
            self._group_idle_since.pop(did, None)
            return
        relay = None
        if self.ha_client is not None:
            with contextlib.suppress(Exception):
                relay = await self.ha_client.get_state_value(target)
        if str(relay).strip().lower() != "on":
            # Open, unknown or unreadable. SHED until proven otherwise.
            self._group_idle_since.pop(did, None)
            return
        if did not in self._group_idle_since:
            self._group_idle_since[did] = now_ts

    def _group_member_released(self, device_id: str, now_ts: float) -> bool:
        """Has this member been saturated long enough to stop holding the budget?"""
        after = float(getattr(self.config, "group_release_after_s", 0.0) or 0.0)
        if after <= 0.0:
            return False
        # getattr: unit tests build the engine with object.__new__ and set only what
        # they exercise. No memory means no evidence of saturation, which must read as
        # "still claiming" — this helper may only ever RELEASE a claim.
        seen: dict[str, float] = getattr(self, "_group_idle_since", None) or {}
        since = seen.get(device_id)
        return since is not None and (now_ts - since) >= after

    async def _force_heater_heat_mode(
        self, device: Any, intended: int, off_temp: int
    ) -> Any | None:
        """Force a drifted climate heater into its heating mode, or None if N/A.

        Heat direction only: writing "off" to the appliance is not the same as the
        bridge's fan_only (it would stop the circulation pump and lose the standing
        warmth idle-hold exists to protect), so the OFF direction keeps using the
        helper nudge.
        """
        mode = getattr(device, "climate_heat_mode", None)
        entity = getattr(device, "state_entity", None)
        if not mode or not entity or not str(entity).startswith("climate."):
            return None
        if intended <= off_temp:
            return None
        try:
            return await self.dispatcher.force_heater_climate_mode(
                entity, mode, setpoint_c=float(intended)
            )
        except Exception as exc:
            # Never let the correction kill the tick — the helper nudge still runs.
            logger.warning("Water %s: climate mode correction failed: %s", device.id, exc)
            return None

    def _drift_nudge_value(self, device: Any, intended: int, off_temp: int) -> int:
        """A neighbouring target that lands in the SAME branch of the HA bridge.

        Re-writing the value the helper already holds may not fire a state trigger, so
        the correction writes a neighbour first and the real target second. The
        neighbour must not flip the bridge's heat/off decision, so it moves AWAY from
        the threshold: colder when we intend off, warmer when we intend heat.
        """
        if intended <= off_temp:
            return intended - 1
        ceiling = device.temp_max if device.temp_max is not None else intended + 1
        return min(intended + 1, int(ceiling))

    def _group_sibling_claiming_supply(self, device: Any) -> str | None:
        """Why this device must not boost right now, or None if it may.

        The surplus boost overrides the plan by design — it sees real-time surplus the
        planner cannot. But it decided per device, so it also overrode the load-group
        cap the MILP enforces, and nothing downstream noticed: the string "load_group"
        did not appear anywhere under executor/.

        On this site that produced a fight the spa always won. Both loads sit on the
        villavagn's 10 A sub-fuse inside a 2.3 kW group; 1.8 + 1.6 = 3.4 kW does not fit.
        The planner honoured that (it booked the spa zero times on 2026-09-03), but the
        boost re-commanded the spa on every 60 s tick while the tank sat out a 15-minute
        dwell — so the tank lost every round, 22 times that day, and its water never got
        hot. Darkstar cannot even see that phase: the sub-fuse sensor appears nowhere in
        its config, and its own fuse guard watches the house meter.

        A sibling counts as claiming the supply when it has been TOLD to draw, not when
        it happens to be drawing — see ActionDispatcher.water_claims_supply.

        Only ever REFUSES a boost. It cannot start anything, cannot raise a target, and
        with no load_groups configured it returns None on the first line, which is
        exactly today's behaviour.
        """
        groups: list[LoadGroupConfig] = self.config.load_groups
        # getattr, not self.dispatcher: unit tests build the engine with object.__new__
        # and set only what they exercise, so the attribute may not exist at all. No
        # dispatcher means no command memory to consult, and the honest answer is then
        # "I cannot tell" — which must permit, since this gate may only ever refuse.
        dispatcher = getattr(self, "dispatcher", None)
        if not groups or dispatcher is None:
            return None
        by_id = {d.id: d for d in self.config.water_heater_devices}
        my_kw = float(getattr(device, "power_kw", 0.0) or 0.0)
        for grp in groups:
            if device.id not in grp.members:
                continue
            for member_id in grp.members:
                if member_id == device.id:
                    continue
                sib = by_id.get(member_id)
                if sib is None:
                    continue
                if not dispatcher.water_claims_supply(sib.target_entity):
                    continue
                # Commanded on, relay closed, drawing nothing for long enough: the
                # thermostat is satisfied and will not use what it is holding. It keeps
                # running — nothing here touches it — it just stops standing in the way.
                if self._group_member_released(member_id, time.time()):
                    continue
                sib_kw = float(getattr(sib, "power_kw", 0.0) or 0.0)
                if my_kw + sib_kw > grp.max_power_kw:
                    return (
                        f"group {grp.id} claimed by {member_id} "
                        f"({sib_kw:.1f}+{my_kw:.1f} kW > {grp.max_power_kw:.1f} kW cap)"
                    )
        return None

    def _spa_bathing_runtime(self) -> SpaBathingRuntime:
        # Lazy, like the window-load runtime: unit tests build bare engines.
        runtime: SpaBathingRuntime | None = self.__dict__.get("_spa_bathing")
        if runtime is None:
            runtime = SpaBathingRuntime()
            self.__dict__["_spa_bathing"] = runtime
        return runtime

    async def _spa_bathing_step(
        self,
        device: Any,
        planned_temp: Any,
        off_temp: Any,
        heater_w: float | None,
        slot: Any,
        now: datetime,
    ) -> BathingStep | None:
        """The bathing rules' say for this heater this tick (executor/spa_bathing.py).

        None = no bathing block, ``enabled: false``, ``shadow: true`` (logged only) or
        a failure: the caller then runs exactly the pre-bathing path. Never raises.
        """
        cfg = getattr(device, "bathing", None)
        if cfg is None or not cfg.enabled:
            return None
        try:
            if now.tzinfo is None:
                return None
            runtime = self._spa_bathing_runtime()
            ha = self.ha_client
            windows = await runtime.windows(
                cfg, now.timestamp(), self.config.timezone, ha
            )
            measured = await runtime.read_temp_c(ha, cfg.temp_sensor)
            # The planner's ambient first (same plan => same reachability verdict),
            # then the sensor, then the configured default.
            ambient = runtime.plan_ambient_c(self.config.schedule_path, device.id, now)
            if ambient is None:
                ambient = await runtime.read_ambient_c(ha, cfg)
            runtime.log_no_ctx_hold(device.id, False)
            eff = runtime.effective_config(cfg)
            idle_w = float(getattr(device, "idle_power_w", 100.0) or 0.0)
            normal = (
                device.temp_normal
                if device.temp_normal is not None
                else self.config.water_heater.temp_normal
            )
            decision, latched = decide_bathing_rules(
                cfg=eff,
                now=now,
                windows=windows,
                measured_temp_c=measured,
                planned_temp=int(planned_temp),
                off_temp=int(off_temp),
                normal_temp=int(normal),
                device_max_temp=getattr(device, "temp_max", None),
                power_kw=float(getattr(device, "power_kw", 0.0) or 0.0),
                ambient_c=ambient,
                floor_latched=runtime.floor_latched.get(device.id, False),
                heating_now=None if heater_w is None else heater_w > idle_w,
            )
            runtime.floor_latched[device.id] = latched
            if cfg.shadow:
                runtime.log_transition(device.id, decision, shadow=True)
                return None
            acting = decision.action != "none"
            # Load-group cap beats comfort (owner decision): a sibling that claims the
            # group's supply (the villavagn tank on the shared 10 A sub-fuse) keeps
            # every bathing heat-write away, exactly like the surplus boost. The
            # planned command stands; the rule waits for the group.
            blocked_by = (
                self._group_sibling_claiming_supply(device)
                if acting
                and decision.temp_c is not None
                and int(decision.temp_c) > int(off_temp)
                else None
            )
            runtime.log_group_wait(device.id, blocked_by, decision.rule)
            if blocked_by is not None:
                acting = False
                runtime.forget_logged(device.id)  # re-log the rule once the group frees
            else:
                runtime.log_transition(device.id, decision, shadow=False)
            plan_mode = getattr(slot, "water_heater_bathing", {}).get(device.id)
            # An idle-held spa at its setpoint thermostat-reheats at every 1 C drop,
            # which is exactly the cooling a bathing plan counts on — so outside a
            # window of a solver plan the off-write must land. Unknown windows keep
            # the legacy hold (fail safe).
            outside_window = window_active(windows, now) is False
            skip_idle = acting or (plan_mode == "solver" and outside_window)
            at_cap = measured is not None and measured >= eff.temp_max_c - 0.5
            skip_boost = at_cap or (
                acting and decision.rule in (RULE_CATCH_UP, RULE_ECO_FLOOR)
            )
            return BathingStep(
                temp_c=decision.temp_c if acting else None,
                skip_idle_hold=skip_idle,
                skip_surplus_boost=skip_boost,
            )
        except Exception as exc:
            logger.warning(
                "spa-bathing %s: rules failed (%s) — legacy control this tick",
                getattr(device, "id", "?"),
                exc,
                exc_info=True,
            )
            return None

    async def _spa_bathing_hold_without_ctx(
        self, device: Any, planned_temp: Any, off_temp: Any, now: datetime
    ) -> bool:
        """True = skip this tick's write: a bath is on, the plan says off, and the
        energy ctx read failed (so the normal bathing step never ran).

        Only the in-window no-off rule, and it can only ever HOLD (no write at all) —
        never heat. Still below what can be judged without the ctx: a load-group
        sibling claiming the supply, or a manual override, lets the planned command
        through. The fuse shed needs the ctx's phase currents; it cannot be judged, so
        the device is left as it is rather than heated. False = the legacy path.
        """
        cfg = getattr(device, "bathing", None)
        if cfg is None or not cfg.enabled or cfg.shadow:
            return False
        try:
            if now.tzinfo is None:
                return False
            runtime = self._spa_bathing_runtime()
            if int(planned_temp) > int(off_temp):
                runtime.log_no_ctx_hold(device.id, False)
                return False
            windows = await runtime.windows(
                cfg, now.timestamp(), self.config.timezone, self.ha_client
            )
            if window_active(windows, now) is not True:
                runtime.log_no_ctx_hold(device.id, False)
                return False
            blocked_by = self._group_sibling_claiming_supply(device)
            runtime.log_group_wait(device.id, blocked_by, RULE_IN_WINDOW)
            if blocked_by is not None:
                runtime.log_no_ctx_hold(device.id, False)
                return False
            try:
                ovr = await self._heater_override(device)
            except Exception:
                ovr = None  # unknown: hold rather than write either way
            if ovr not in (None, "auto"):
                runtime.log_no_ctx_hold(device.id, False)
                return False
            runtime.log_no_ctx_hold(device.id, True, "ingen ctx")
            return True
        except Exception as exc:
            logger.warning(
                "spa-bathing %s: no-ctx hold failed (%s) — legacy control this tick",
                getattr(device, "id", "?"),
                exc,
            )
            return False

    def _water_surplus_boost(
        self,
        device: Any,
        power_w: float | None,
        ctx: dict[str, Any],
        heated_today_kwh: float | None,
    ) -> int | None:
        """The boost target while surplus is cheap and the daily bound allows, else None.

        Vacation wins: an empty house does not want a 40-degree spa, however free the
        energy looks. The planner already zeroes the plan on vacation; since this path
        overrides the plan it has to honour that itself.
        """
        if not getattr(device, "surplus_boost", False) or self._water_on_vacation(device, ctx):
            return None
        blocked_by = self._group_sibling_claiming_supply(device)
        if blocked_by is not None:
            if self._water_boost_state.get(device.id) != (False, blocked_by):
                self._water_boost_state[device.id] = (False, blocked_by)
                logger.info("Water surplus-boost %s: off (%s)", device.id, blocked_by)
            return None
        boost, reason = should_boost_on_surplus(
            power_w=power_w,
            grid_w=ctx["grid_w"],
            battery_w=ctx["battery_w"],
            import_price_sek_kwh=ctx["import_price"],
            export_price_sek_kwh=ctx["export_price"],
            heater_power_w=float(getattr(device, "power_kw", 0.0) or 0.0) * 1000.0,
            max_price_sek_kwh=self._heater_surplus_ceiling(device, ctx),
            heated_today_kwh=heated_today_kwh,
            absorb_cap_kwh_per_day=getattr(device, "absorb_cap_kwh_per_day", None),
        )
        prev = self._water_boost_state.get(device.id)
        if prev != (boost, reason):
            self._water_boost_state[device.id] = (boost, reason)
            logger.info(
                "Water surplus-boost %s: %s (%s)",
                device.id, "ON" if boost else "off", reason,
            )
        hold_minutes = float(getattr(device, "surplus_boost_min_minutes", 0.0) or 0.0)
        now_mono = time.monotonic()
        if boost:
            # Arm/extend the hold only on a genuine surplus tick.
            if hold_minutes > 0.0:
                self._water_boost_hold_until[device.id] = now_mono + hold_minutes * 60.0
        else:
            hold_until = self._water_boost_hold_until.get(device.id)
            # A price/vacation/daily-cap refusal must win instantly — the hold exists to
            # ride out NOISE in the measured surplus, not to keep heating through an
            # expensive hour. Only "no surplus" is held against.
            #
            # But "no surplus" is checked FIRST inside should_boost_on_surplus, so it
            # masks a simultaneous price refusal. Re-check the price here, against the
            # IMPORT side: with the surplus gone the held kWh is genuinely bought, so
            # that — not the export price — is what the ceiling must judge. Unknown
            # price does not hold (fails closed, like the rest of this module).
            ceiling = self._heater_price_ceiling(device, ctx)
            dip_price = ctx.get("import_price")
            price_allows_hold = ceiling is None or (
                dip_price is not None and dip_price <= ceiling
            )
            if (
                hold_until is not None
                and now_mono < hold_until
                and reason == NO_SURPLUS_REASON
                and price_allows_hold
            ):
                logger.info(
                    "Water surplus-boost %s: surplus dipped, holding the boost "
                    "(%.0f s of %.0f min left)",
                    device.id, hold_until - now_mono, hold_minutes,
                )
                boost = True
            elif hold_until is not None:
                self._water_boost_hold_until.pop(device.id, None)
        if not boost:
            return None
        return (
            device.temp_boost
            if device.temp_boost is not None
            else self.config.water_heater.temp_boost
        )

    def _water_idle_hold(
        self,
        device: Any,
        temp: Any,
        off_temp: Any,
        power_w: float | None,
        ctx: dict[str, Any],
    ) -> bool:
        """
        True => skip this heater's planned OFF write (see executor/water_hold.py).

        Only ever suppresses a write TO the off temperature; a heat command always
        goes through. Any unreadable input falls through to the normal off-write.
        """
        if not getattr(device, "idle_hold", False):
            return False
        # Vacation: the planner's OFF is meant. Holding it would let the spa keep
        # heating itself on its own thermostat whenever surplus or a cheap price
        # says "idle" — the same 40-degree spa for an empty house that the
        # surplus boost already refuses.
        if self._water_on_vacation(device, ctx):
            return False
        # Only a write TO the off temperature is ever suppressed; a heat command
        # always goes through. Anything non-numeric is not our case — act normally.
        try:
            if off_temp is None or temp is None or float(temp) != float(off_temp):
                return False
        except (TypeError, ValueError):
            return False

        hold, reason = should_hold_off_write(
            power_w=power_w,
            grid_w=ctx["grid_w"],
            battery_w=ctx["battery_w"],
            import_price_sek_kwh=ctx["import_price"],
            export_price_sek_kwh=ctx["export_price"],
            heater_power_w=float(getattr(device, "power_kw", 0.0) or 0.0) * 1000.0,
            idle_power_w=float(getattr(device, "idle_power_w", 100.0)),
            max_price_sek_kwh=self._heater_price_ceiling(device, ctx),
        )
        # Log only on transition — this runs every tick.
        prev = self._water_hold_state.get(device.id)
        if prev != (hold, reason):
            self._water_hold_state[device.id] = (hold, reason)
            logger.info(
                "Water idle-hold %s: %s off-write (%s)",
                device.id, "HOLDING" if hold else "allowing", reason,
            )
        return hold

    async def _track_command_failures(self, action_results: list[ActionResult]) -> None:
        """Notify once when one command type has failed ACTION_FAILURE_NOTIFY_STREAK
        ticks in a row; reset when it next succeeds.

        Counts only real failures (success False, not skipped). Refused writes
        (unreachable entity, inverter fault gate: skipped, not successful) and
        unverified writes have their own once-per-episode notices
        (notify_unreachable / notify_inverter_fault / notify_unverified), so they
        neither count nor reset here; any successful result (including "already at
        target") resets its type. Goes through dispatcher.notify_error, i.e.
        gated on notifications.on_error.
        """
        counts: dict[str, int] = self.__dict__.setdefault("_action_fail_counts", {})
        notified: set[str] = self.__dict__.setdefault("_action_fail_notified", set())
        failed_types: dict[str, ActionResult] = {}
        ok_types: set[str] = set()
        for r in action_results:
            if not r.success and not r.skipped:
                failed_types.setdefault(r.action_type, r)
            elif r.success:
                ok_types.add(r.action_type)
        for t in ok_types - failed_types.keys():
            if t in notified:
                logger.info("Command %s succeeds again after a failure streak", t)
            counts.pop(t, None)
            notified.discard(t)
        for t, r in failed_types.items():
            counts[t] = counts.get(t, 0) + 1
            if counts[t] >= ACTION_FAILURE_NOTIFY_STREAK and t not in notified:
                notified.add(t)
                msg = (
                    f"Command {t} failed {counts[t]} ticks in a row"
                    f"{f' ({r.entity_id})' if r.entity_id else ''}: {r.message}"
                )
                logger.warning(msg)
                if self.dispatcher:
                    try:
                        await self.dispatcher.notify_error(msg)
                    except Exception as e:
                        logger.warning("Command-failure notification failed: %s", e)

    def _sensor_kw(self, raw: Any, entity: str | None) -> float | None:
        """A W power state as kW, or None when absent/unknown/non-numeric.

        Never raises. A non-numeric (or non-finite) state logs a WARNING at most
        once per BAD_SENSOR_WARN_INTERVAL_S per entity, so a sensor stuck on a
        text state cannot spam the log every tick.
        """
        if raw is None or raw == "" or raw in ("unknown", "unavailable"):
            return None
        try:
            val = float(raw)
        except (ValueError, TypeError):
            val = float("nan")
        if math.isfinite(val):
            return val / 1000
        warned: dict[str, float] = self.__dict__.setdefault("_bad_sensor_warned", {})
        key = entity or "?"
        now = time.monotonic()
        last = warned.get(key)
        if last is None or now - last >= BAD_SENSOR_WARN_INTERVAL_S:
            warned[key] = now
            logger.warning(
                "Sensor %s reads non-numeric %r — ignoring it this tick (warning "
                "repeats at most every %d min)",
                key,
                raw,
                BAD_SENSOR_WARN_INTERVAL_S // 60,
            )
        return None

    def _resolve_manual_override(self, raw: Any) -> bool:
        """Manual-override state with unreadable blips held, not read as "off".

        An unavailable/unknown/failed read used to mean False: writes resumed for
        that tick and every blip sent a leave + enter notification pair. Hold the
        last readable state instead; with nothing readable yet, False (as before).
        """
        if raw is None or str(raw).strip().lower() in ("", "unknown", "unavailable", "none"):
            held = self._manual_last_known
            if not held:
                return False
            now = time.time()
            if self._manual_unreadable_since is None:
                self._manual_unreadable_since = now
            if (now - self._manual_unreadable_since) > MANUAL_UNREADABLE_MAX_S:
                # Bounded hold: a dead helper must not park the executor forever.
                logger.error(
                    "Manual override entity %s unreadable for > %.0f min — dropping "
                    "manual control, executor resumes",
                    self.config.manual_override_entity,
                    MANUAL_UNREADABLE_MAX_S / 60.0,
                )
                self._manual_last_known = False
                self._manual_unreadable_since = None
                self._manual_dropped_unreadable = True
                return False
            logger.warning(
                "Manual override entity %s unreadable (%r) — holding last state ON",
                self.config.manual_override_entity,
                raw,
            )
            return True
        self._manual_unreadable_since = None
        active = str(raw).strip().lower() == "on"
        self._manual_last_known = active
        return active

    async def _gather_system_state(self) -> SystemState:
        """Gather current system state from Home Assistant."""
        state = SystemState()

        # The planner's floor, for the controller's PV-surplus hold guard. It was
        # never filled in: the dataclass default (10) happened to match most
        # configs. Fail-soft — a malformed value keeps the default.
        with contextlib.suppress(ValueError, TypeError, AttributeError):
            state.min_soc_percent = float(
                cast("Any", self._full_config.get("battery", {}) or {}).get(
                    "min_soc_percent", state.min_soc_percent
                )
            )

        if not self.ha_client:
            return state

        from backend.core.ha_client import gather_sensor_reads

        # Get entity IDs from config (input_sensors section)
        input_sensors = self._full_config.get("input_sensors", {})
        soc_entity = input_sensors.get("battery_soc", "sensor.inverter_battery")
        pv_power_entity = input_sensors.get("pv_power", "sensor.inverter_pv_power")
        load_power_entity = input_sensors.get("load_power", "sensor.inverter_load_power")

        system_config = self._full_config.get("system", {})
        meter_type = system_config.get("grid_meter_type", "net")

        work_mode_entity: str | None = getattr(self.config.inverter, "work_mode_entity", None)
        grid_charging_entity: str | None = getattr(
            self.config.inverter, "grid_charging_entity", None
        )

        ha = self.ha_client

        # Build batch of independent sensor reads
        reads: list[tuple[str, Any]] = []

        if self.config.has_battery:
            reads.append(("soc", lambda e=soc_entity: ha.get_state_value(e)))
        if self.config.has_solar:
            reads.append(("pv_power", lambda e=pv_power_entity: ha.get_state_value(e)))

        reads.append(("load_power", lambda e=load_power_entity: ha.get_state_value(e)))

        import_entity: str | None = None
        export_entity: str | None = None
        if meter_type == "dual":
            import_entity = input_sensors.get("grid_import_power")
            export_entity = input_sensors.get("grid_export_power")
            if import_entity:
                reads.append(("grid_import", lambda e=import_entity: ha.get_state_value(e)))
            if export_entity:
                reads.append(("grid_export", lambda e=export_entity: ha.get_state_value(e)))

        if self.config.has_battery and work_mode_entity:
            reads.append(("work_mode", lambda e=work_mode_entity: ha.get_state_value(e)))

        if self.config.has_battery and grid_charging_entity:
            reads.append(("grid_charging", lambda e=grid_charging_entity: ha.get_state_value(e)))

        water_entity: str | None = None
        if self.config.has_water_heater:
            # Use first configured per-device target entity (or legacy global entity if present)
            if self.config.water_heater_devices:
                water_entity = self.config.water_heater_devices[0].target_entity
            elif hasattr(self.config.water_heater, "target_entity"):
                water_entity = self.config.water_heater.target_entity  # type: ignore[union-attr]
            if water_entity:
                reads.append(("water_temp", lambda e=water_entity: ha.get_state_value(e)))  # type: ignore[misc]

        if self.config.manual_override_entity:
            override_entity = self.config.manual_override_entity
            reads.append(("manual_override", lambda e=override_entity: ha.get_state_value(e)))

        manual_raw: Any = None
        try:
            results = await gather_sensor_reads(reads, context="executor_state")

            soc_str = results.get("soc")
            soc_val: float | None = None
            if soc_str and soc_str not in ("unknown", "unavailable"):
                with contextlib.suppress(ValueError, TypeError):
                    soc_val = float(soc_str)
            if soc_val is not None:
                state.current_soc_percent = soc_val
                self._last_good_soc = (soc_val, time.monotonic())
            elif (
                self._last_good_soc is not None
                and time.monotonic() - self._last_good_soc[1] <= SOC_HOLD_SECONDS
            ):
                # A dropped read is not a new battery state: reuse the last one
                # for a few ticks rather than the dataclass default of 50 %.
                state.current_soc_percent = self._last_good_soc[0]
            else:
                state.soc_known = False
                logger.warning(
                    "Battery SoC unreadable (%r) and no recent reading to fall back "
                    "on — export is blocked until it returns",
                    soc_str,
                )

            # Per-entity safe parse (upstream 42716df2 idea): one non-numeric
            # power state used to raise here and skip every read below it —
            # including manual_override. A bad reading keeps the field's default.
            pv_kw = self._sensor_kw(results.get("pv_power"), pv_power_entity)
            if pv_kw is not None:
                state.current_pv_kw = pv_kw  # W to kW
            load_kw = self._sensor_kw(results.get("load_power"), load_power_entity)
            if load_kw is not None:
                state.current_load_kw = load_kw
            imp_kw = self._sensor_kw(results.get("grid_import"), import_entity)
            if imp_kw is not None:
                state.current_import_kw = imp_kw
            exp_kw = self._sensor_kw(results.get("grid_export"), export_entity)
            if exp_kw is not None:
                state.current_export_kw = exp_kw

            work_mode = results.get("work_mode")
            if work_mode:
                state.current_work_mode = work_mode

            grid_charge = results.get("grid_charging")
            if grid_charge is not None:
                state.grid_charging_enabled = grid_charge == "on"

            # Switch-type water targets read "on"/"off", not a temperature. Never
            # abort the gather over it — that used to skip every read below
            # (incl. manual_override) and spam a warning per tick.
            water_str = results.get("water_temp")
            if water_str and water_str not in ("unknown", "unavailable"):
                with contextlib.suppress(ValueError, TypeError):
                    state.current_water_temp = float(water_str)

            # Pass water heater configuration to state
            state.has_water_heater = self._has_water_heater

            manual_raw = results.get("manual_override")

        except Exception as e:
            logger.warning("Failed to gather some system state: %s", e)

        if self.config.manual_override_entity:
            state.manual_override_active = self._resolve_manual_override(manual_raw)

        # Vacation export floor: an away household reserves nothing for its own
        # return, so the guard's floor may be lowered while away (owner
        # 2026-08-27). Read per tick — the planner's own relaxation is
        # solver-side only, and without this the servo kept blocking export at
        # the configured floor and the away kWh were planned but never sold
        # (review-caught before deploy). Fail-soft: any error keeps the
        # configured floor, and homecoming restores it on the next tick.
        try:
            vac_floor = cast("Any", self._full_config.get("vacation", {}) or {}).get(
                "export_floor_soc_percent"
            )
            if vac_floor is not None and await self._vacation_active():
                state.vacation_export_floor_percent = float(vac_floor)
        except Exception as e:
            logger.warning("Vacation export-floor read failed (keeping config floor): %s", e)

        return state

    def _create_execution_record(
        self,
        now_iso: str,
        slot: SlotPlan,
        slot_start: str | None,
        state: SystemState,
        decision: ControllerDecision,
        override: OverrideResult,
        action_results: list[ActionResult],
        success: bool,
        duration_ms: int,
        ev_isolation_reason: str | None = None,
    ) -> ExecutionRecord:
        """Create an execution record for logging."""
        # Top-level failure reason on the record (existing error_message column,
        # upstream b7cddc26): which commands failed and why, so the history view
        # does not need the per-action JSON to answer "what went wrong".
        error_message: str | None = None
        if not success:
            failed = [r for r in action_results if not r.success and not r.skipped]
            if failed:
                error_message = "; ".join(f"{r.action_type}: {r.message}" for r in failed)[:500]
        return ExecutionRecord(
            executed_at=now_iso,
            slot_start=slot_start or now_iso,
            # Planned values
            planned_charge_kw=slot.charge_kw,
            planned_discharge_kw=slot.discharge_kw,
            planned_export_kw=slot.export_kw,
            planned_water_kw=slot.water_kw,
            planned_soc_target=slot.soc_target,
            planned_soc_projected=slot.soc_projected,
            ev_charging_kw=slot.ev_charging_kw,
            ev_charger_plans=slot.ev_charger_plans if slot.ev_charger_plans else None,
            water_heater_plans=slot.water_heater_plans if slot.water_heater_plans else None,
            # Commanded values
            commanded_work_mode=decision.mode_intent,
            commanded_grid_charging=1 if decision.mode_intent == "charge" else 0,
            commanded_charge_current_a=decision.charge_value,
            commanded_discharge_current_a=decision.discharge_value,
            commanded_unit=self.config.inverter.control_unit,
            commanded_soc_target=decision.soc_target,
            commanded_water_temp=decision.water_temp,
            # State before
            before_soc_percent=state.current_soc_percent,
            before_work_mode=state.current_work_mode,
            before_water_temp=state.current_water_temp,
            before_pv_kw=state.current_pv_kw,
            before_load_kw=state.current_load_kw,
            # Override
            override_active=1 if override.override_needed else 0,
            override_type=(override.override_type.value if override.override_needed else None),
            override_reason=override.reason if override.override_needed else ev_isolation_reason,
            # Results (NEW: full detail for each controlled entity)
            action_results=[
                {
                    "type": r.action_type,
                    "success": r.success,
                    "message": r.message,
                    "entity_id": r.entity_id,
                    "previous_value": r.previous_value,
                    "new_value": r.new_value,
                    "verified_value": r.verified_value,
                    "verification_success": r.verification_success,
                    "skipped": r.skipped,
                    "error_details": r.error_details,  # REV F52 Phase 5: HA API error details
                }
                for r in action_results
            ],
            # Result
            success=1 if success else 0,
            error_message=error_message,
            duration_ms=duration_ms,
            source="native",
            executor_version=EXECUTOR_VERSION,
        )

    async def _update_battery_cost(
        self,
        state: SystemState,
        decision: ControllerDecision,
        slot: SlotPlan | None,
    ) -> None:
        """
        Update battery cost based on charging activity (Rev F1).

        Uses weighted average algorithm:
        - Grid charge: cost increases proportional to import price
        - PV charge: cost dilutes (free energy reduces avg cost)
        """
        if not self.config.has_battery:
            return

        try:
            from backend.battery_cost import BatteryCostTracker

            # Get battery capacity from config
            battery_cfg = self._full_config.get("battery", {})
            capacity_kwh = battery_cfg.get("capacity_kwh", 27.0)

            # Initialize tracker
            db_path = self._get_db_path()
            tracker = BatteryCostTracker(db_path, capacity_kwh)

            # Estimate charging this slot (5 min @ planned power)
            slot_duration_h = self.config.interval_seconds / 3600.0

            # Grid charge: if mode_intent is "charge" and charge value > 0
            grid_charge_kwh: float = 0.0
            is_grid_charging = decision.mode_intent == "charge"
            if is_grid_charging and decision.charge_value > 0:
                # Rough estimate: charge_value * voltage / 1000 * efficiency * duration
                voltage_v: float = getattr(self.config.controller, "system_voltage_v", 48.0) or 48.0
                efficiency: float = (
                    getattr(self.config.controller, "charge_efficiency", 0.92) or 0.92
                )
                charge_kw: float = (decision.charge_value * voltage_v / 1000.0) * efficiency
                grid_charge_kwh = charge_kw * slot_duration_h

            # PV charge: if PV exceeds load, surplus goes to battery
            pv_charge_kwh = 0.0
            if state.current_pv_kw and state.current_load_kw:
                pv_surplus_kw = max(0.0, state.current_pv_kw - state.current_load_kw)
                pv_charge_kwh = pv_surplus_kw * slot_duration_h * 0.95  # 95% efficiency

            # Get current import price
            import_price = 0.5  # Default fallback
            try:
                from backend.core.prices import get_nordpool_data

                prices = await get_nordpool_data("config.yaml")

                if prices:
                    # Get current slot's price
                    import pytz

                    tz = pytz.timezone(self.config.timezone)
                    now = datetime.now(tz)
                    for p in prices:
                        st = p.get("start_time")
                        if st and st <= now < st + timedelta(hours=1):
                            import_price = p.get("import_price_sek_kwh", 0.5)
                            break
            except Exception as e:
                logger.debug("Failed to fetch import price: %s", e)

            # Always update to keep energy state synced (cost only changes during charge)
            tracker.update_cost(
                current_soc_percent=state.current_soc_percent or 50.0,
                grid_charge_kwh=grid_charge_kwh,
                pv_charge_kwh=pv_charge_kwh,
                import_price_sek=import_price,
            )

        except Exception as e:
            logger.debug("Battery cost update skipped: %s", e)

    def _apply_fuse_battery_cap(self, decision: Any) -> None:
        """Cap the battery's commanded charge power: fuse guard AND EV priority.

        Two servo-computed caps, min()-composed, applied in place right before
        dispatcher.execute — the only call site. Fuse guard (25 A/phase) below; the
        EV-priority cap is the return channel the reserve gate never had: it tells
        the battery to leave the cars the surplus they were just told to take.

        The battery is the guard's only non-EV shed lever — planner grid-charging
        (9.5 kW ≈ 13.8 A on every phase) stacked on the 1-phase VVB block can exceed
        the fuse with zero cars to clamp. BOTH fields must be capped: the sungrow
        'charge' mode renders {{charge_value}} into forced_charge_discharge_power AND
        max_charge_power, while {{max_charge}} only reaches self_consumption/idle —
        capping max_charge alone was a no-op in exactly the motivating scenario
        (review-caught, critical). W control-unit only; the servo owns the phase
        readings. None => guard off; blind/stale sensors => cap 0. Rounded to 100 W
        so the 10 s meter jitter doesn't defeat the dispatcher's write dedup.
        """
        if self._ev_surplus is None:
            return
        # The ENGINE's attribute is inverter_profile (dispatcher's is .profile — a
        # latent copy of that name at engine.py:2377 survives only because the dead
        # legacy EV switch path never runs). getattr: profile loading can fail and
        # leave the attribute unset entirely.
        profile = getattr(self, "inverter_profile", None)
        unit = (
            profile.behavior.control_unit
            if profile is not None
            else self.config.inverter.control_unit
        )
        if unit != "W":
            return
        now = time.time()
        caps: list[tuple[str, float]] = []

        fuse_cap = self._ev_surplus.fuse_battery_cap_w(now)
        if isinstance(fuse_cap, int | float):
            caps.append(("Fuse guard", float(fuse_cap)))

        # EV-priority cap (2026-08-23): the servo's "what the cars leave over this
        # tick". Only while the decision leaves the battery to soak PV on its own —
        # self_consumption/idle from the PLAN. A forced charge, an export block or a
        # human override is an explicit statement about the battery and is not
        # second-guessed by a car. getattr + isinstance: the engine tests stand in a
        # MagicMock for the servo, and a MagicMock must never become a cap.
        ev_cap = None
        ev_accessor = getattr(self._ev_surplus, "ev_priority_battery_cap_w", None)
        if (
            callable(ev_accessor)
            and getattr(decision, "source", "plan") != "override"
            and getattr(decision, "mode_intent", None) in ("self_consumption", "idle")
        ):
            ev_cap = ev_accessor(now)
        if isinstance(ev_cap, int | float):
            caps.append(("EV priority", float(ev_cap)))

        if not caps:
            return
        label, cap = min(caps, key=lambda c: c[1])
        # Rounded to 100 W so the 10 s meter jitter doesn't defeat the dispatcher's
        # write dedup — and FLOORED at 100 W, never 0: number.battery_max_charge_power
        # is min 10 / step 100 on the SH10RT, and a 0 W write is out of range — HA
        # rejects it and the OLD setpoint stays. The fuse cap's blind-sensor 0.0 had
        # been that silent no-op on this site until 2026-08-23.
        cap = max(100.0, round(cap / 100.0) * 100.0)
        for field_name in ("charge_value", "max_charge"):
            val = getattr(decision, field_name, None)
            if isinstance(val, int | float) and val > cap:
                logger.info(
                    "%s: capping battery %s %.0f -> %.0f W",
                    label,
                    field_name,
                    val,
                    cap,
                )
                setattr(decision, field_name, cap)

    def _ev_power_reading_stale(self) -> bool:
        """True when no charger's power sensor has reported within _EV_POWER_STALE_S.

        A zero from a sensor that has not spoken is ignorance, not a failure. The
        Tesla Fleet integration reports every ~10 min while the car is awake; on
        2026-09-13 and 2026-09-14 the car started itself at the top of a block and
        the notifier counted five zero-ticks off a reading from before the block,
        alarming while 5-11 kW was flowing. Chargers whose age is unknown are ignored;
        with no known age at all this returns False so the notifier keeps working on
        sites without the surplus servo.
        """
        ages = cast(
            "dict[str, float | None]",
            getattr(self._ev_surplus, "last_power_report_age_s", None) or {},
        )
        known = [a for a in ages.values() if a is not None]
        if not known:
            return False
        stale = min(known) > _EV_POWER_STALE_S
        if stale and not self._ev_stale_logged:
            self._ev_stale_logged = True
            logger.info(
                "EV charge-failure detector paused: freshest EV power report is %.0f s "
                "old (> %.0f s) — a silent sensor is not a failed charge",
                min(known), _EV_POWER_STALE_S,
            )
        elif not stale:
            self._ev_stale_logged = False
        return stale

    def _ev_plan_intentionally_suppressed(self) -> bool:
        """True when the servo DELIBERATELY isn't executing the planned EV slots.

        A plan slot the servo soc-gated (car already above its guarantee band) or
        vacation-gated is working-as-designed, not a charge failure — without this
        check the failure notifier counts those ticks and fires false errors every
        gated block (review-caught). Conservative: only suppress when the servo has
        plan notes and NONE of them says 'active'.
        """
        if self._ev_surplus is None:
            return False
        notes = cast("Any", getattr(self._ev_surplus, "last_plan_note", None) or {})
        if not notes:
            return False
        values = [str(v) for v in cast("dict[str, Any]", notes).values()]
        if "soc_unknown" in values:
            return False  # blind, not deliberate: let the failure alarm count
        return all(v != "active" for v in values)

    def _ev_plan_actuation_possible(self) -> bool:
        """True when at least one charger can actually execute a planned EV slot.

        Two paths exist: the legacy planner switch path (_control_ev_charger — needs a
        non-empty switch_entity on a planner ev_chargers entry) and the surplus servo's
        plan-floor bridge (a servo charger with plan_floor: true). With neither, planned
        EV energy is advisory-only and the charge-failure notifier must stay quiet.
        """
        for ev in cast(
            "list[dict[str, Any]]", self._full_config.get("ev_chargers", []) or []
        ):
            if ev.get("enabled", True) and str(ev.get("switch_entity") or "").strip():
                return True
        _ev_surplus_raw = cast(
            "dict[str, Any]",
            cast("dict[str, Any]", self._full_config.get("executor", {}) or {}).get(
                "ev_surplus", {}
            )
            or {},
        )
        for c in cast("list[dict[str, Any]]", _ev_surplus_raw.get("chargers", []) or []):
            if c.get("plan_floor"):
                return True
        return False

    async def _control_ev_charger(self, slot: "SlotPlan | None", now: datetime) -> None:
        """
        Control all configured EV charger switches per-device.

        Each charger gets independent switch control and safety timeout based
        on its per-device plan from slot.ev_charger_plans.
        """
        if not self.dispatcher or not self.ha_client:
            return

        for charger_cfg in self.config.ev_chargers:
            switch_entity = charger_cfg.switch_entity
            if not switch_entity:
                continue

            charger_id = charger_cfg.id
            charger_plan_kw = slot.ev_charger_plans.get(charger_id, 0.0) if slot else 0.0
            should_charge = charger_plan_kw > 0.1

            # Get or create per-device state
            if charger_id not in self._ev_charger_states:
                self._ev_charger_states[charger_id] = EVChargerState()
            dev_state = self._ev_charger_states[charger_id]

            try:
                current_state = await self.ha_client.get_state_value(switch_entity)
                is_currently_on = current_state == "on" if current_state else False

                # Safety timeout: stop if plan expired
                if is_currently_on and not should_charge and dev_state.charging_started_at:
                    elapsed = (now - dev_state.charging_started_at).total_seconds() / 60
                    if elapsed > 30:
                        logger.warning(
                            "EV charger %s safety timeout: Auto-stopping after %d minutes",
                            charger_id,
                            int(elapsed),
                        )
                        should_charge = False

                if should_charge and not is_currently_on:
                    result = await self.dispatcher.set_ev_charger_switch(
                        switch_entity, turn_on=True, charging_kw=charger_plan_kw
                    )
                    if result.success:
                        dev_state.charging_active = True
                        dev_state.charging_started_at = now
                        dev_state.charging_slot_end = now + timedelta(minutes=15)
                        self.history.log_execution(
                            ExecutionRecord(
                                executed_at=now.isoformat(),
                                slot_start=now.isoformat(),
                                commanded_work_mode="ev_charge_start",
                                before_soc_percent=0,
                                success=1 if not result.skipped else 0,
                                source="ev_charger",
                                duration_ms=result.duration_ms,
                                action_results=[
                                    {
                                        "type": result.action_type,
                                        "success": result.success,
                                        "message": result.message,
                                        "entity_id": result.entity_id,
                                        "charger_id": charger_id,
                                        "previous_value": result.previous_value,
                                        "new_value": result.new_value,
                                        "verified_value": result.verified_value,
                                        "verification_success": result.verification_success,
                                        "skipped": result.skipped,
                                        "error_details": result.error_details,
                                    }
                                ],
                            )
                        )

                elif not should_charge and is_currently_on:
                    result = await self.dispatcher.set_ev_charger_switch(
                        switch_entity, turn_on=False, charging_kw=0.0
                    )
                    if result.success:
                        dev_state.charging_active = False
                        dev_state.charging_started_at = None
                        dev_state.charging_slot_end = None
                        self.history.log_execution(
                            ExecutionRecord(
                                executed_at=now.isoformat(),
                                slot_start=now.isoformat(),
                                commanded_work_mode="ev_charge_stop",
                                before_soc_percent=0,
                                success=1 if not result.skipped else 0,
                                source="ev_charger",
                                duration_ms=result.duration_ms,
                                action_results=[
                                    {
                                        "type": result.action_type,
                                        "success": result.success,
                                        "message": result.message,
                                        "entity_id": result.entity_id,
                                        "charger_id": charger_id,
                                        "previous_value": result.previous_value,
                                        "new_value": result.new_value,
                                        "verified_value": result.verified_value,
                                        "verification_success": result.verification_success,
                                        "skipped": result.skipped,
                                        "error_details": result.error_details,
                                    }
                                ],
                            )
                        )

                elif should_charge and is_currently_on:
                    dev_state.charging_slot_end = now + timedelta(minutes=15)

            except Exception as e:
                logger.error("Failed to control EV charger %s: %s", charger_id, e)
