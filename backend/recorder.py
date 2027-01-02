import asyncio
import contextlib
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytz
import yaml

from backend.core.ha_client import (
    _normalize_energy_to_kwh,  # pyright: ignore[reportPrivateUsage]
    gather_sensor_reads,
    get_energy_from_power_history,
    get_ha_entity_state,
    get_ha_sensor_float,
    get_ha_sensor_kw_normalized,
    get_power_history_batch,
    integrate_power_history_split_kwh,
)
from backend.core.prices import get_nordpool_data
from backend.learning.backfill import BackfillEngine

# Local imports
from backend.learning.store import LearningStore
from backend.loads.service import LoadDisaggregator
from backend.validation import get_max_energy_per_slot, validate_energy_values

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("recorder")

# Past days fetched from Nordpool per price-repair run.
_BACKFILL_MAX_DAYS_PER_RUN = 10

# The price series seen on the previous recorder wake (see the price lookup).
_previous_price_series: list[dict[str, Any]] = []


def finished_slot_bounds(now: datetime) -> tuple[datetime, datetime]:
    """[start, end) of the most recently COMPLETED 15-minute slot at ``now``.

    The recorder wakes a few seconds after each quarter boundary; the only slot
    with complete data is the one that just ended — one block back from where
    ``now`` lands. (A mid-slot invocation, e.g. the first run after startup,
    also gets the previous complete slot: the running quarter is unfinished and
    unmeasurable either way.)
    """
    minute_block = (now.minute // 15) * 15
    current_block = now.replace(minute=minute_block, second=0, microsecond=0)
    return current_block - timedelta(minutes=15), current_block


class RecorderStateStore:
    """Manages JSON persistence of meter readings for delta-based energy calculation.

    Stores last seen cumulative meter values and timestamps to calculate energy
    deltas between 15-minute observation slots.
    """

    def __init__(self, state_file: Path | str = "data/recorder_state.json"):
        self.state_file = Path(state_file)
        self._state: dict[str, Any] = {}
        # Readings staged by an open transaction (see begin/commit); None = no
        # transaction, every get_delta persists immediately (the historical mode).
        self._pending: dict[str, Any] | None = None
        # Deltas of the current cycle that spanned more than one slot, by state key:
        # {"kwh": everything the counter moved, "seconds": the span it moved over}.
        self.multi_slot_deltas: dict[str, dict[str, float]] = {}
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        """Ensure the state file directory exists."""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        """Load state from JSON file. Returns empty dict if file doesn't exist or is corrupted."""
        try:
            if self.state_file.exists():
                with self.state_file.open("r", encoding="utf-8") as f:
                    self._state = json.load(f)
                    logger.debug(f"Loaded recorder state from {self.state_file}")
                    return self._state
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to load state file ({e}), starting fresh")
            # If corrupted, remove the file to start fresh
            with contextlib.suppress(OSError):
                self.state_file.unlink()

        self._state = {}
        return self._state

    def save(self) -> None:
        """Save current state to JSON file."""
        try:
            self._ensure_directory()
            with self.state_file.open("w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2)
            logger.debug(f"Saved recorder state to {self.state_file}")
        except OSError as e:
            logger.error(f"Failed to save state file: {e}")

    def begin(self) -> None:
        """Open a transaction: readings taken from here on are staged, not persisted.

        The recorder takes every counter delta early and writes the row last. When
        the write (or anything in between) raised, the retry three seconds later
        used to find the state already advanced, read 0.0 for every counter and
        store an all-zero row over a slot that had real energy in it. Staging the
        readings until ``commit`` makes the retry recompute the same deltas.
        """
        self._pending = {}
        self.multi_slot_deltas = {}

    def commit(self) -> None:
        """Persist the readings staged since ``begin`` (the row is safely stored)."""
        if self._pending is not None:
            self._state.update(self._pending)
            self._pending = None
            self.save()

    def rollback(self) -> None:
        """Drop the readings staged since ``begin`` (the row was not stored)."""
        self._pending = None

    def _put(self, key: str, entry: dict[str, Any]) -> None:
        if self._pending is not None:
            self._pending[key] = entry
        else:
            self._state[key] = entry
            self.save()

    def get_delta(
        self,
        key: str,
        current_value: float,
        timestamp: datetime,
        sensor_timestamp: datetime | None = None,
        target_seconds: float = 900.0,
    ) -> tuple[float | None, bool]:
        """Energy to book for the slot that just ended, from a cumulative counter.

        When *sensor_timestamp* (the HA ``last_updated`` time) is supplied,
        the raw delta is scaled proportionally so that it represents exactly
        *target_seconds* of energy (default 900 s = 15 min).  This corrects
        the sawtooth artifact caused by sensor-update and recorder cycles
        running at different frequencies.

        The scaled figure is an ESTIMATE, so it is reconciled against the counter:
        the state remembers ``booked``, the counter level already credited to
        rows, and that level is held between the reading itself (energy the
        counter has shown is never left unbooked) and the reading plus what it
        has plausibly accrued since its own last update (the estimate never runs
        further ahead than that). Without this the scaling leaked: HA only moves
        ``last_updated`` when the value changes, so a 0.1 kWh counter that ticks
        once after 40 quiet minutes had its tick scaled by 15/40 although the
        quiet slots had booked nothing (measured 2026-10 on the live Sungrow
        counters, which are polled every 10 minutes: -1.4 % on battery discharge
        over a week, and 0.28-0.75 of the true energy on a trickle).

        A delta that spans more than one slot (the recorder was down, or earlier
        cycles failed) is not booked whole into this row: the row gets its
        time-proportional share and ``multi_slot_deltas`` reports the full span.

        Args:
            key: Unique identifier for this meter (e.g., 'total_pv_production')
            current_value: Current meter reading
            timestamp: Current timestamp (recorder time)
            sensor_timestamp: HA sensor's last_updated time (optional)
            target_seconds: Target time span for scaling (default 900 = 15 min)

        Returns:
            Tuple of (delta_value, is_valid):
            - delta_value: Energy delta in kWh, or None if no previous state
            - is_valid: False if the counter went backwards (negative delta)
        """
        previous = (self._pending or {}).get(key) or self._state.get(key, {})
        previous_value = previous.get("value")
        previous_sensor_ts_str = previous.get("sensor_timestamp")

        # -- persist new state ------------------------------------------------
        new_entry: dict[str, Any] = {
            "value": current_value,
            "timestamp": timestamp.isoformat(),
        }
        if sensor_timestamp is not None:
            new_entry["sensor_timestamp"] = sensor_timestamp.isoformat()

        # No previous state - can't calculate delta
        if previous_value is None:
            logger.debug(f"No previous state for {key}, storing initial value")
            self._put(key, new_entry)
            return None, True

        # Calculate delta
        try:
            delta = current_value - float(previous_value)
            booked_level = float(previous.get("booked", previous_value))
        except (TypeError, ValueError):
            logger.warning(f"Invalid previous value for {key}: {previous_value}")
            self._put(key, new_entry)
            return None, True

        # The counter went backwards. A genuine reset (replaced meter, daily
        # counter rolling over) and a counter that is not monotonic get the same
        # treatment: rebase to the new reading and let the caller fall back. The
        # live load counter is the second kind — a template over several inverter
        # counters that DECLINES for hours while AC-coupled PV charges the battery
        # (2026-10: 83 of 671 quarters, never rebounding to the old level), so
        # holding the high-water mark would silence it for the rest of the day.
        if delta < 0:
            is_reset = current_value < 0.5 * float(previous_value)
            logger.warning(
                f"{'Meter reset' if is_reset else 'Counter went backwards'} for {key}: "
                f"{previous_value} -> {current_value} (delta={delta:.3f} kWh). Using fallback."
            )
            self._put(key, new_entry)
            return None, False

        # -- delta spanning more than one slot ----------------------------------
        # Everything the counter moved since the last STORED row arrives at once.
        # The slots in between have no rows to put it in (and minting rows here
        # would fake coverage), while booking hours of energy into one quarter
        # hands savings and the load forecast a 12x outlier — or a 0.0, when
        # validation finds it above the per-slot limit. So this row gets the share
        # a uniform spread assigns to it, never more than was measured, and the
        # caller flags it with the whole span so a repair can place the rest.
        span_seconds = 0.0
        with contextlib.suppress(TypeError, ValueError):  # unknown span: a normal cycle
            span_seconds = (
                timestamp - datetime.fromisoformat(str(previous.get("timestamp")))
            ).total_seconds()
        if span_seconds > 1.5 * target_seconds:
            unbooked = max(0.0, current_value - booked_level)
            if unbooked > 0:
                self.multi_slot_deltas[key] = {
                    "kwh": round(unbooked, 3),
                    "seconds": round(span_seconds),
                }
            self._put(key, new_entry)
            return unbooked * target_seconds / span_seconds, True

        # -- time-proportional scaling ----------------------------------------
        # Without this, deltas alternate between ~10 min and ~20 min of real
        # production when sensors update every 10 min but we record every 15.
        estimate = delta
        accrued = 0.0  # what the counter has plausibly gained since ITS last update
        if delta > 0 and sensor_timestamp is not None and previous_sensor_ts_str is not None:
            try:
                prev_sensor_ts = datetime.fromisoformat(previous_sensor_ts_str)
                actual_seconds = (sensor_timestamp - prev_sensor_ts).total_seconds()
                # Only scale within a sane window (5 min - 60 min).
                # Outside that range (restarts, long gaps) raw delta is safer.
                if 300 <= actual_seconds <= 3600:
                    estimate = delta * (target_seconds / actual_seconds)
                    lag_seconds = (timestamp - sensor_timestamp).total_seconds()
                    accrued = delta * min(max(lag_seconds, 0.0), actual_seconds) / actual_seconds
                    logger.debug(
                        f"{key}: scaled {delta:.3f} kWh over {actual_seconds:.0f}s "
                        f"to {estimate:.3f} kWh over {target_seconds:.0f}s"
                    )
            except (ValueError, TypeError):
                estimate, accrued = delta, 0.0  # keep raw delta on parse errors

        # Reconcile the estimate with the counter (see the docstring).
        new_level = min(max(booked_level + estimate, current_value), current_value + accrued)
        booked = max(0.0, new_level - booked_level)
        if booked_level + booked != current_value:
            new_entry["booked"] = booked_level + booked
        self._put(key, new_entry)

        return booked, True

    def get_last_timestamp(self, key: str) -> datetime | None:
        """Get the timestamp of the last reading for a given key."""
        previous = self._state.get(key, {})
        timestamp_str = previous.get("timestamp")
        if timestamp_str:
            try:
                return datetime.fromisoformat(timestamp_str)
            except ValueError:
                pass
        return None


def _load_config() -> dict[str, Any]:
    try:
        with Path("config.yaml").open(encoding="utf-8") as f:
            result: Any = yaml.safe_load(f)
            if isinstance(result, dict):
                return result  # type: ignore[return-value]
            return {}
    except FileNotFoundError:
        return {}


def _heater_idle_kw(heater: dict[str, Any]) -> float | None:
    """The heater's explicit ``idle_power_w`` in kW, or None when unset/invalid."""
    raw = heater.get("idle_power_w")
    if raw is None or raw == "":
        return None
    try:
        idle_w = float(raw)
    except (TypeError, ValueError):
        return None
    if not idle_w >= 0:  # also rejects nan
        return None
    return idle_w / 1000.0


async def _exact_slot_power_shadow(
    input_sensors: dict[str, Any],
    meter_type: str,
    slot_start: datetime,
    slot_end: datetime,
) -> dict[str, float] | None:
    """Grid/battery energy of the slot from power history (sign-split), for the shadow.

    One HA history request covers every entity. Sign conventions are the ones the
    snapshot path above uses: net grid_power is +import/-export and battery_power
    +discharge/-charge, each flipped by its ``*_inverted`` flag; dual-meter
    grid_import_power / grid_export_power are both positive magnitudes. Returns
    only the flows it could integrate ({} keys missing), None when nothing worked.
    """
    entities: dict[str, str] = {}
    if meter_type == "dual":
        for key in ("grid_import_power", "grid_export_power"):
            if input_sensors.get(key):
                entities[key] = str(input_sensors[key])
    elif input_sensors.get("grid_power"):
        entities["grid_power"] = str(input_sensors["grid_power"])
    if input_sensors.get("battery_power"):
        entities["battery_power"] = str(input_sensors["battery_power"])
    if not entities:
        return None

    history = await get_power_history_batch(list(entities.values()), slot_start, slot_end)
    if not history:
        return None

    def split(key: str) -> tuple[float, float] | None:
        states = history.get(entities.get(key, ""))
        return integrate_power_history_split_kwh(states, slot_start, slot_end) if states else None

    out: dict[str, float] = {}
    if meter_type == "dual":
        imp = split("grid_import_power")
        exp = split("grid_export_power")
        if imp is not None:
            out["import"] = round(imp[0], 3)
        if exp is not None:
            out["export"] = round(exp[0], 3)
    else:
        grid = split("grid_power")
        if grid is not None:
            pos, neg = grid
            if input_sensors.get("grid_power_inverted", False):
                pos, neg = neg, pos
            out["import"], out["export"] = round(pos, 3), round(neg, 3)
    batt = split("battery_power")
    if batt is not None:
        pos, neg = batt
        if input_sensors.get("battery_power_inverted", False):
            pos, neg = neg, pos
        out["discharge"], out["charge"] = round(pos, 3), round(neg, 3)
    return out or None


async def record_observation_from_current_state(
    config: dict[str, Any] | None = None,
    disaggregator: LoadDisaggregator | None = None,
    state_store: RecorderStateStore | None = None,
):
    """Capture current system state and store as an observation.

    The counter readings are committed to the state store only once the cycle has
    finished: a cycle that raises leaves the state where it was, so the caller's
    retry measures the same slot again instead of reading 0.0 from every counter.
    """
    # Initialize state store for cumulative energy tracking
    if state_store is None:
        state_store = RecorderStateStore()
        state_store.load()

    state_store.begin()
    try:
        await _record_observation(config, disaggregator, state_store)
    except BaseException:
        state_store.rollback()
        raise
    # Also reached when the cycle deliberately stored nothing (SoC unknown): the
    # readings are still consumed there, exactly as before.
    state_store.commit()


async def _record_observation(
    config: dict[str, Any] | None,
    disaggregator: LoadDisaggregator | None,
    state_store: RecorderStateStore,
) -> None:
    if not config:
        config = _load_config()
    db_path = config.get("learning", {}).get("sqlite_path", "data/planner_learning.db")
    tz_name = config.get("timezone", "Europe/Stockholm")
    tz = pytz.timezone(tz_name)

    # Initialize store (in-place initialization is acceptable for the standalone script)
    store = LearningStore(db_path, tz)

    # Identify the just-FINISHED slot. The recorder wakes a few seconds after each
    # quarter boundary; the only slot with complete data is the one that just
    # ended, i.e. one block BACK from where "now" lands. The old code took the
    # just-STARTED block, so every history integral covered a 9-40 s sliver of
    # the future quarter extrapolated to 15 min: continuously-running loads came
    # out roughly right by luck, while cycling loads (the house VVB's 5-minute
    # 3.5 kW bursts) were a coin flip and usually 0.000 — which kept the
    # min_kwh_per_day comfort floor permanently unmet and re-booked the tank at
    # peak prices every replan (live 2026-08-25). The cumulative-counter deltas
    # in this same observation already describe the finished quarter (they span
    # [previous run, now]), so this also re-keys the row to the slot its data
    # actually belongs to — prices, savings and realism now join the right slot.
    now = datetime.now(tz)
    slot_start, slot_end = finished_slot_bounds(now)

    # Gather Data
    input_sensors = config.get("input_sensors", {})

    # Helper to get sensor value and convert W to kW if needed.
    # Uses get_ha_sensor_kw_normalized which reads unit_of_measurement from HA
    # and only divides by 1000 when the sensor reports in Watts.
    # This correctly handles both W-reporting (most inverters) and
    # kW-reporting (Fronius SolarNet) sensors automatically.
    async def get_kw(key: str, default: float = 0.0) -> float:
        entity = input_sensors.get(key)
        if not entity:
            return default
        val = await get_ha_sensor_kw_normalized(str(entity))
        if val is None:
            return default
        return val

    # Helper to get cumulative energy sensor value and timestamp
    async def get_cumulative_kwh(key: str) -> tuple[float | None, datetime | None]:
        """Fetch cumulative energy sensor value in kWh and its HA timestamp.

        Returns:
            Tuple of (kwh_value, sensor_timestamp) where sensor_timestamp is
            the HA entity's last_updated time for time-proportional scaling.
        """
        entity = input_sensors.get(key)
        if not entity:
            return None, None
        return await get_cumulative_kwh_for_entity(str(entity))

    async def get_cumulative_kwh_for_entity(entity_id: str) -> tuple[float | None, datetime | None]:
        """Fetch cumulative energy sensor value in kWh and its HA timestamp by entity ID.

        Args:
            entity_id: The Home Assistant entity ID to fetch

        Returns:
            Tuple of (kwh_value, sensor_timestamp) where sensor_timestamp is
            the HA entity's last_updated time for time-proportional scaling.
        """
        try:
            # Fetch full state to get both value and unit_of_measurement
            state = await get_ha_entity_state(entity_id)
            if not state:
                return None, None

            raw_value = state.get("state")
            if raw_value in (None, "unknown", "unavailable"):
                return None, None

            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                return None, None

            # Get unit of measurement for normalization (handles Wh, kWh, MWh)
            attributes = state.get("attributes", {})
            unit = attributes.get("unit_of_measurement")

            # Normalize to kWh
            kwh = _normalize_energy_to_kwh(value, unit)

            # Extract the sensor's own timestamp for time-proportional scaling
            sensor_ts: datetime | None = None
            for ts_key in ("last_updated", "last_changed"):
                ts_str = state.get(ts_key)
                if ts_str:
                    try:
                        sensor_ts = datetime.fromisoformat(ts_str)
                        break
                    except (ValueError, TypeError):
                        continue

            return kwh, sensor_ts
        except Exception:
            return None, None

    # Grid Metering Logic (REV // UI5)
    meter_type = config.get("system", {}).get("grid_meter_type", "net")

    # Build batch of independent power sensor reads (Current Power State Snapshot)
    power_reads: list[tuple[str, Any]] = [
        ("pv_power", lambda: get_kw("pv_power")),
        ("load_power", lambda: get_kw("load_power")),
        ("battery_power", lambda: get_kw("battery_power")),
    ]

    # Collect water heater sensor reads (ARC15: read from water_heaters[] array)
    water_heater_sensors: list[str] = []
    if config.get("system", {}).get("has_water_heater", True):
        for water_heater in config.get("water_heaters", []):
            if water_heater.get("enabled", True):
                sensor = water_heater.get("sensor")
                if sensor:
                    water_heater_sensors.append(str(sensor))
                    power_reads.append(
                        (f"wh_{sensor}", lambda s=str(sensor): get_ha_sensor_kw_normalized(s))
                    )
    if meter_type == "dual":
        power_reads.append(("grid_import_power", lambda: get_kw("grid_import_power")))
        power_reads.append(("grid_export_power", lambda: get_kw("grid_export_power")))
    else:
        power_reads.append(("grid_power", lambda: get_kw("grid_power")))

    # Collect EV charger sensor reads into the batch
    ev_charger_sensors: list[str] = []
    if config.get("system", {}).get("has_ev_charger", False):
        ev_chargers: list[dict[str, Any]] = config.get("ev_chargers") or []
        for ev_charger in ev_chargers:
            if ev_charger.get("enabled", True):
                sensor = ev_charger.get("sensor")
                if sensor:
                    ev_charger_sensors.append(str(sensor))
                    power_reads.append(
                        (f"ev_{sensor}", lambda s=str(sensor): get_ha_sensor_kw_normalized(s))
                    )

    power_results = await gather_sensor_reads(power_reads, context="recorder_observation")

    pv_kw: float = power_results.get("pv_power") or 0.0
    total_load_kw: float = power_results.get("load_power") or 0.0
    battery_kw: float = power_results.get("battery_power") or 0.0

    # Detect a glitched/frozen total-load read. The Sungrow modbus load_power register
    # intermittently returns 0 (≈1% of reads) and FREEZES AT 0 FOR HOURS during strong
    # export, while PV/grid/battery stay valid. A whole house is never truly at 0 W, so a
    # 0 read is a bad sensor sample. The old guard SKIPPED the whole observation here —
    # which threw away perfectly good PV/grid/battery data for entire sunny middays (the
    # 2026-08-03 "MAE regression" incident: gap-backfill then zero-filled the skipped
    # slots and every eval joined against fake pv=0 rows). Instead: keep recording, and
    # RESCUE the load from the slot's energy balance further down (all other channels are
    # healthy through these glitches, so load = pv + import - export ± battery holds).
    # Only flag when a load_power sensor is actually configured: a deployment with no
    # dedicated load sensor (load derived elsewhere) is not a glitch.
    load_read_invalid = bool(input_sensors.get("load_power")) and total_load_kw <= 0.0
    if load_read_invalid:
        logger.warning(
            "Recorder: load_power read invalid (%.3f kW) — recording anyway, load will "
            "be balance-derived (Sungrow modbus glitch; PV/grid/battery unaffected)",
            total_load_kw,
        )

    # Disaggregate loads if disaggregator is provided (REV // ML2).
    # Skip during a glitched load read: calculate_base_load(0.0, controllable) would
    # increment the disaggregator's negative-base-load quality counter on every
    # export-season glitch tick — a sensor fault, not a disaggregation failure.
    controllable_kw = 0.0
    if disaggregator and load_read_invalid:
        disaggregator = None
    if disaggregator:
        controllable_kw = await disaggregator.update_current_power()
        load_kw = disaggregator.calculate_base_load(total_load_kw, controllable_kw)
        logger.info(
            f"Disaggregation: Total={total_load_kw:.3f}kW, Controllable={controllable_kw:.3f}kW -> Base={load_kw:.3f}kW"
        )
    else:
        load_kw = total_load_kw

    import_kw: float = 0.0
    export_kw: float = 0.0
    grid_net_kw: float = 0.0
    grid_unmeasured = False
    soc_stale = False

    if meter_type == "dual":
        import_kw = power_results.get("grid_import_power") or 0.0
        export_kw = power_results.get("grid_export_power") or 0.0
    else:
        grid_net_kw = power_results.get("grid_power") or 0.0
        import_kw = max(0.0, grid_net_kw)
        export_kw = max(0.0, -grid_net_kw)

    # Apply inversion flags if configured (REV F55)
    input_sensors = config.get("input_sensors", {})
    if input_sensors.get("battery_power_inverted", False):
        battery_kw = -battery_kw
        logger.debug(f"Applied battery_power_inverted: {battery_kw:.3f}kW")

    # Handle grid inversion for net meter type
    if meter_type == "net" and input_sensors.get("grid_power_inverted", False):
        grid_net_kw = -grid_net_kw
        import_kw = max(0.0, grid_net_kw)
        export_kw = max(0.0, -grid_net_kw)
        logger.debug(f"Applied grid_power_inverted: net={grid_net_kw:.3f}kW")

    # Calculate Energy for the 15m slot
    # Try cumulative energy sensors first, fallback to power snapshot method
    async def calculate_energy_from_cumulative(
        cumulative_key: str, power_kw: float, state_key: str
    ) -> tuple[float, bool]:
        """Calculate energy using cumulative sensor with fallback to power snapshot.

        Returns:
            Tuple of (energy_kwh, used_cumulative):
            - energy_kwh: Calculated energy in kWh
            - used_cumulative: True if cumulative sensor was used, False if fallback
        """
        cumulative, sensor_ts = await get_cumulative_kwh(cumulative_key)
        if cumulative is not None:
            delta, is_valid = state_store.get_delta(
                state_key, cumulative, now, sensor_timestamp=sensor_ts
            )
            if delta is not None and is_valid:
                logger.debug(f"Using cumulative {cumulative_key}: delta={delta:.3f} kWh")
                return delta, True
            elif not is_valid:
                # Meter reset detected, use fallback
                logger.warning(f"Meter reset for {cumulative_key}, using power snapshot")

        # Fallback to power snapshot
        return power_kw * 0.25, False

    # Calculate PV energy.
    # PRIMARY: integrate the pv_power sensor over the slot window (same as EV/water below).
    # On sites where the cumulative total_pv_production counter only covers part of the array
    # (e.g. a Sungrow-only kWh counter that omits an AC-coupled Fronius), pv_power is the
    # correct COMBINED power and history-integration captures the full production. Fall back to
    # the cumulative counter (then its own power-snapshot terminal) when pv_power is not
    # configured or its history is unavailable.
    pv_kwh: float
    # Set when PV did NOT come from integrating pv_power history: "snapshot" (one
    # instantaneous reading x 15 min) or "counter" (pv_power configured but its history
    # unavailable, e.g. right after an HA restart; the counter may omit an AC-coupled
    # array). Readers that compare PV against a forecast (planner intraday correction)
    # must not read such a slot as weather.
    pv_unmeasured: str | None = None
    pv_power_entity = input_sensors.get("pv_power")
    pv_history_kwh = (
        await get_energy_from_power_history(str(pv_power_entity), slot_start, slot_end)
        if pv_power_entity
        else None
    )
    if pv_history_kwh is not None and pv_history_kwh >= 0:
        pv_kwh = pv_history_kwh
        logger.debug(f"PV: history energy={pv_kwh:.3f} kWh (pv_power={pv_power_entity})")
    else:
        pv_kwh, used_cumulative_pv = await calculate_energy_from_cumulative(
            "total_pv_production", pv_kw, "pv_total"
        )
        if not used_cumulative_pv:
            pv_unmeasured = "snapshot"
        elif pv_power_entity:
            pv_unmeasured = "counter"
        logger.debug(
            f"PV: {'cumulative' if used_cumulative_pv else 'snapshot'} energy={pv_kwh:.3f} kWh"
        )

    # Calculate load energy
    load_kwh, used_cumulative_load = await calculate_energy_from_cumulative(
        "total_load_consumption", load_kw, "load_total"
    )

    # Calculate import energy (only if dual meter or using cumulative)
    import_kwh: float
    export_kwh: float

    if meter_type == "dual":
        # For dual meters, calculate import and export separately
        import_kwh, _ = await calculate_energy_from_cumulative(
            "total_grid_import", import_kw, "grid_import_total"
        )
        export_kwh, _ = await calculate_energy_from_cumulative(
            "total_grid_export", export_kw, "grid_export_total"
        )
    else:
        # For net meter, try to get cumulative import and export if available
        import_cumulative, import_ts = await get_cumulative_kwh("total_grid_import")
        export_cumulative, export_ts = await get_cumulative_kwh("total_grid_export")

        if import_cumulative is not None and export_cumulative is not None:
            # Use cumulative sensors for both
            import_delta, import_valid = state_store.get_delta(
                "grid_import_total", import_cumulative, now, sensor_timestamp=import_ts
            )
            export_delta, export_valid = state_store.get_delta(
                "grid_export_total", export_cumulative, now, sensor_timestamp=export_ts
            )

            if import_delta is not None and import_valid:
                import_kwh = import_delta
            else:
                import_kwh = import_kw * 0.25
                if not import_valid:
                    logger.warning("Import meter reset detected, using power snapshot")

            if export_delta is not None and export_valid:
                export_kwh = export_delta
            else:
                export_kwh = export_kw * 0.25
                if not export_valid:
                    logger.warning("Export meter reset detected, using power snapshot")
        else:
            # Fallback to net power calculation
            import_kwh = import_kw * 0.25
            export_kwh = export_kw * 0.25
            if power_results.get("grid_power") is None:
                # No counters AND no power reading: the zeros above are not a
                # measurement of anything. An inverter-integration outage used
                # to land as "consumed 4 kWh of water and EV, bought nothing",
                # which savings booked as pure profit (~65 SEK in one evening).
                grid_unmeasured = True

    # Calculate EV charging energy using power history API
    ev_charging_kwh = 0.0
    ev_charger_energy: dict[str, float] = {}  # Task 8.1: per-device recording
    # Chargers whose slot energy is NOT a history measurement, same vocabulary as
    # water_unmeasured below: "snapshot" (one power read x 15 min) or "unavailable"
    # (no read at all, booked as 0 — the charger's real energy then stays in base load).
    ev_unmeasured: dict[str, str] = {}
    if config.get("system", {}).get("has_ev_charger", False):
        ev_chargers: list[dict[str, Any]] = config.get("ev_chargers") or []
        for ev_charger in ev_chargers:
            if ev_charger.get("enabled", True):
                sensor = ev_charger.get("sensor")
                charger_id = str(ev_charger.get("id", ""))
                if sensor:
                    energy = await get_energy_from_power_history(str(sensor), slot_start, slot_end)
                    if energy is not None:
                        ev_charging_kwh += energy
                        if charger_id:
                            ev_charger_energy[charger_id] = energy
                        logger.debug(f"EV {charger_id}: history energy={energy:.3f} kWh")
                    else:
                        snapshot_kw = power_results.get(f"ev_{sensor}")
                        charger_power = snapshot_kw or 0.0
                        device_kwh = charger_power * 0.25
                        ev_charging_kwh += device_kwh
                        ev_unmeasured[charger_id or str(sensor)] = (
                            "unavailable" if snapshot_kw is None else "snapshot"
                        )
                        # A snapshot is not a slot measurement: keep the aggregate
                        # contribution but do NOT record it per-device — the store's
                        # device upsert is last-write-wins, so a fallback re-record
                        # would permanently overwrite an authoritative
                        # history-derived slot_device_energy value with ~0.
                        logger.debug(f"EV {charger_id}: snapshot fallback={device_kwh:.3f} kWh")

    # Calculate water heater energy using power history API.
    #
    # HEATING energy only: a sample at or below the heater's idle_power_w counts as 0,
    # the executor's own "not heating" rule (executor/water_hold.py). Integrating raw
    # power credited standby draw (electronics, a spa's circulation/filter pump) as
    # heating — into heated_today, the absorption stats and the per-tank savings. The
    # standby energy is not lost: it is simply not subtracted from base load below,
    # so it stays in load_kwh where every other always-on consumer lives. Applied only
    # when idle_power_w is set EXPLICITLY on the heater (the executor's 100 W default
    # would silently change what an unconfigured heater records).
    water_kwh = 0.0
    water_heater_energy: dict[str, float] = {}  # Task 8.1: per-device recording
    # Heaters whose slot energy is NOT a history measurement: "snapshot" (one power
    # read x 15 min) or "unavailable" (no read at all, booked as 0). Flagged rather
    # than passed off as a measured value.
    water_unmeasured: dict[str, str] = {}
    for water_heater in config.get("water_heaters", []):
        if water_heater.get("enabled", True):
            sensor = water_heater.get("sensor")
            heater_id = str(water_heater.get("id", ""))
            if sensor:
                idle_kw = _heater_idle_kw(water_heater)
                history_kwargs: dict[str, Any] = {} if idle_kw is None else {"idle_kw": idle_kw}
                energy = await get_energy_from_power_history(
                    str(sensor), slot_start, slot_end, **history_kwargs
                )
                if energy is not None:
                    water_kwh += energy
                    if heater_id:
                        water_heater_energy[heater_id] = energy
                    logger.debug(f"Water {heater_id}: history energy={energy:.3f} kWh")
                else:
                    snapshot_kw = power_results.get(f"wh_{sensor}")
                    heater_power = snapshot_kw or 0.0
                    if idle_kw is not None and heater_power <= idle_kw:
                        heater_power = 0.0
                    device_kwh = heater_power * 0.25
                    water_kwh += device_kwh
                    water_unmeasured[heater_id or str(sensor)] = (
                        "unavailable" if snapshot_kw is None else "snapshot"
                    )
                    # Snapshot fallback: aggregate only, no per-device row (see the
                    # EV branch above — a re-record must not zero a good value).
                    logger.debug(f"Water {heater_id}: snapshot fallback={device_kwh:.3f} kWh")

    # Cyclic loads (pool pump, filter): planned loads since 2026-08-21, so they are
    # recorded per device like the tanks — the planner credits heated_today from the
    # SAME store rows, which is what stops every replan from re-demanding the full
    # daily need (the tanks' old "walking block"). Kept out of the water aggregate
    # (not hot water), but subtracted from base load below: the pre-scheduler adds
    # their consumption back as fixed solver load, and a base-load forecast that
    # still contains it would count them twice.
    cyclic_kwh = 0.0
    for cyclic in cast(
        "list[dict[str, Any] | list[Any] | str | float | None]",
        config.get("cyclic_loads", []) or [],
    ):
        if not isinstance(cyclic, dict) or not cyclic.get("enabled", True):
            continue
        sensor = cyclic.get("power_sensor") or cyclic.get("sensor")
        load_id = str(cyclic.get("id", ""))
        if not sensor or not load_id:
            continue
        energy = await get_energy_from_power_history(str(sensor), slot_start, slot_end)
        if energy is not None:
            cyclic_kwh += energy
            water_heater_energy[load_id] = energy
            logger.debug(f"Cyclic {load_id}: history energy={energy:.3f} kWh")

    # Isolate base load: subtract known deferrable loads from total load.
    # Apply when load represents total consumption (cumulative sensor, or power snapshot without
    # disaggregator). Skip when disaggregator already provided base-load-only power_kw.
    # True when the subtraction below went negative and was clamped: the devices
    # claim more energy than the load meter saw, so base load is a floor, not a value.
    base_load_clamped = False
    if (used_cumulative_load or not disaggregator) and (
        ev_charging_kwh > 0 or water_kwh > 0 or cyclic_kwh > 0
    ):
        base_load_kwh = load_kwh - ev_charging_kwh - water_kwh - cyclic_kwh
        if base_load_kwh < 0:
            base_load_clamped = True
            logger.warning(
                f"Negative base load: total={load_kwh:.3f}kWh, EV={ev_charging_kwh:.3f}kWh, "
                f"water={water_kwh:.3f}kWh, cyclic={cyclic_kwh:.3f}kWh. Clamping to 0."
            )
            base_load_kwh = 0.0
        load_kwh = base_load_kwh

    # Standard inverter convention: positive = discharge, negative = charge
    batt_discharge_kw = battery_kw if battery_kw > 0 else 0.0
    batt_charge_kw = abs(battery_kw) if battery_kw < 0 else 0.0
    # Prefer the cumulative charge/discharge counters over the single power snapshot —
    # a burst charge inside the slot is invisible to an instantaneous read. These delta
    # calls consume/advance RecorderStateStore state, so they must run every tick here
    # in the main path (not only when the balance-rescue below fires).
    batt_charge_kwh, _ = await calculate_energy_from_cumulative(
        "total_battery_charge", batt_charge_kw, "battery_charge_total"
    )
    batt_discharge_kwh, _ = await calculate_energy_from_cumulative(
        "total_battery_discharge", batt_discharge_kw, "battery_discharge_total"
    )

    # Balance-rescue the load when the load register glitched (read invalid above) or the
    # cumulative load counter ALSO froze (delta ≈ 0 while the house demonstrably ran).
    # Energy conservation over the slot: total_load = pv + import - export + discharge -
    # charge; base load = total - EV - water - cyclic (same isolation as the normal path:
    # the planner adds cyclic loads back on top of base load, so a rescued row that kept
    # the pump energy in "base" double-counted it on ~90% of sunny quarters). All the
    # balance inputs come from channels that stay healthy through the Sungrow load-register
    # glitch, so this records a REAL value instead of skipping the slot (pre-2026-08 the
    # skip → zero-filled backfill rows poisoned eval and starved training of every
    # strong-export slot — the highest-PV data the residual model most needs).
    load_rescued = False
    balance_total_kwh = pv_kwh + import_kwh - export_kwh + batt_discharge_kwh - batt_charge_kwh
    balance_base_kwh = max(0.0, balance_total_kwh - ev_charging_kwh - water_kwh - cyclic_kwh)

    # Energy-balance tripwire. How far the slot is from closing:
    #   (import + pv + discharge) - (export + charge + base_load + water + EV + cyclic)
    # Two things about WHERE and HOW this is computed are load-bearing:
    #
    # BEFORE the rescue below, because the rescue ASSIGNS load_kwh = balance_base_kwh,
    # which drives this residual to exactly zero BY CONSTRUCTION. Measured on the live
    # DB over 2026-08-04..09-01 against the load_rescued flag itself: 28.6% of all
    # quarters and 90% of quarters above 2.5 kWh PV are rescued — i.e. a tripwire
    # placed after the rescue would be blind on precisely the slots most likely broken.
    #
    # UNCLAMPED, unlike balance_base_kwh above. A max(0.0, ...) residual could only ever
    # show one sign, and the two largest real imbalances in that month were NEGATIVE
    # (-7.2 kWh and -3.7 kWh, both at low PV).
    #
    # cyclic_kwh is included here as in both base-load isolations above; omitting it
    # would leave a term of the identity unaccounted.
    balance_residual_kwh = balance_total_kwh - (
        load_kwh + ev_charging_kwh + water_kwh + cyclic_kwh
    )

    # A transient 0-read with a HEALTHY cumulative-counter delta must keep the
    # measured value — the counter is the better instrument. Rescue only when the
    # measurement itself is absent/zero: read invalid WITHOUT a cumulative source,
    # or a ~zero energy result (frozen counter delta / zero snapshot).
    if (
        (load_read_invalid and not used_cumulative_load) or load_kwh <= 0.001
    ) and balance_base_kwh > 0.02 and not grid_unmeasured:
        # (Not when the grid is unmeasured: the balance would then be pv - water -
        # EV with import and export both invented as zero — fabricated load.)
        logger.info(
            "Recorder: load balance-rescued to %.3f kWh (sensor said %.3f, read_invalid=%s)",
            balance_base_kwh,
            load_kwh,
            load_read_invalid,
        )
        load_kwh = balance_base_kwh
        load_rescued = True
        # The clamped 0 was replaced by the balance value (flagged load_rescued).
        base_load_clamped = False

    # B1 shadow (opt-in, recorder.exact_slot_power_shadow): grid and battery energy
    # integrated from POWER history over exactly [slot_start, slot_end), next to the
    # counter deltas used above. The Sungrow counters tick every ~10 min, so their
    # quarter is misaligned with the exact-slot EV/water/PV integrals; on a VVB/EV
    # burst quarter that skews the balance (and, after the clamp at 0, biases base
    # load up). This only MEASURES that: nothing here feeds a training column.
    recorder_cfg: dict[str, Any] = config.get("recorder", {}) or {}
    shadow_exact: dict[str, float] | None = None
    if recorder_cfg.get("exact_slot_power_shadow", False):
        try:
            shadow_exact = await _exact_slot_power_shadow(
                input_sensors, meter_type, slot_start, slot_end
            )
        except Exception as exc:  # a shadow must never cost the observation
            logger.warning("Recorder: exact-slot power shadow failed: %s", exc)
        if shadow_exact is not None:
            shadow_exact["base"] = round(
                max(
                    0.0,
                    pv_kwh
                    + shadow_exact.get("import", import_kwh)
                    - shadow_exact.get("export", export_kwh)
                    + shadow_exact.get("discharge", batt_discharge_kwh)
                    - shadow_exact.get("charge", batt_charge_kwh)
                    - ev_charging_kwh
                    - water_kwh
                    - cyclic_kwh,
                ),
                3,
            )
            logger.info(
                "Recorder shadow_exact %s: import %.3f/%s export %.3f/%s charge %.3f/%s "
                "discharge %.3f/%s base %.3f/%.3f (counter/exact)",
                slot_start,
                import_kwh,
                shadow_exact.get("import"),
                export_kwh,
                shadow_exact.get("export"),
                batt_charge_kwh,
                shadow_exact.get("charge"),
                batt_discharge_kwh,
                shadow_exact.get("discharge"),
                load_kwh,
                shadow_exact["base"],
            )

    # Battery
    soc_entity = input_sensors.get("battery_soc")
    soc_percent = None
    if soc_entity:
        soc_percent = await get_ha_sensor_float(soc_entity)

    if soc_percent is None:
        # Fallback: Try to get last known SoC from DB
        cached_soc = await store.get_system_state("last_known_soc")
        if cached_soc and soc_entity:
            try:
                soc_percent = float(cached_soc)
                soc_stale = True
                logger.warning(
                    f"Battery SoC sensor ({soc_entity}) unavailable. "
                    f"Using last known value: {soc_percent:.1f}%"
                )
            except ValueError:
                logger.error(
                    f"Cached SoC value is corrupted: '{cached_soc}'. "
                    "Cannot use fallback. Skipping observation."
                )
                soc_percent = None

        if soc_percent is None and soc_entity:
            logger.warning(
                f"Battery SoC sensor ({soc_entity}) unavailable and no valid cached value. "
                "Skipping observation record."
            )
            await store.close()
            return
    else:
        # Valid SoC obtained - update cache
        await store.set_system_state("last_known_soc", str(soc_percent))

    # Fetch Price Data (REV // Complete Cost Reality Fix)
    # The row describes the just-FINISHED slot (slot_start), so the price must be
    # looked up for THAT slot — get_current_slot_prices would return the slot
    # containing "now", one step later, mispricing every observation by one slot.
    import_price = None
    export_price = None
    try:
        global _previous_price_series
        _price_series = await get_nordpool_data()
        # Also search the series from the previous wake. At 00:00:05 the finished
        # slot is yesterday's 23:45, and the fresh series holds only today — so
        # that slot went unpriced every single night and nothing repaired it.
        for _p in [*(_price_series or []), *_previous_price_series]:
            # A forecast-filled slot (ML D+1 fallback, possibly served stale across
            # midnight) is model output, not a billed price: never record it as an
            # observation. Leave the price NULL so backfill_missing_prices fills it.
            if _p.get("price_is_forecast"):
                continue
            if _p["start_time"] <= slot_start < _p["end_time"]:
                import_price = _p.get("import_price_sek_kwh")
                export_price = _p.get("export_price_sek_kwh")
                break
        if _price_series:
            _previous_price_series = list(_price_series)
    except Exception as _price_exc:
        logger.warning(f"Price lookup for {slot_start} failed: {_price_exc}")

    if import_price is not None:
        logger.info(f"Price data fetched: Import={import_price:.4f}, Export={export_price:.4f}")
    else:
        logger.warning("Failed to fetch price data for observation slot %s", slot_start)

    # Construct Record
    record = {
        "slot_start": slot_start,
        "slot_end": slot_end,
        "pv_kwh": pv_kwh,
        "load_kwh": load_kwh,
        "import_kwh": import_kwh,
        "export_kwh": export_kwh,
        "water_kwh": water_kwh,  # Task 8.3: aggregate preserved for backward compat
        # Task 8.2: per-device dicts, persisted by the store into slot_device_energy
        # (savings v2 needs the per-tank split — the aggregate cannot attribute
        # PV-boost hours to the right tank).
        "water_heater_energy": water_heater_energy if water_heater_energy else None,
        "ev_charging_kwh": ev_charging_kwh,
        # Cyclic-load energy subtracted from load_kwh above (both the normal isolation
        # and the balance rescue). Persisted so money consumers (savings, hindsight
        # benchmark) can add it back to whole-house consumption exactly; load_kwh
        # itself stays base load for the forecaster.
        "cyclic_kwh": cyclic_kwh,
        "ev_charger_energy": ev_charger_energy if ev_charger_energy else None,
        "batt_charge_kwh": batt_charge_kwh,
        "batt_discharge_kwh": batt_discharge_kwh,
        "soc_end_percent": soc_percent,
        "import_price_sek_kwh": import_price,
        "export_price_sek_kwh": export_price,
        "created_at": datetime.now(UTC).isoformat(),
    }
    # Energy-balance tripwire: does conservation close on this slot?
    #
    # ABSTAINS on rescued or invalid-read slots rather than reporting them balanced. A
    # rescued slot's residual is identically zero because the rescue computed load from
    # this very identity; calling that "balanced" would be reporting the rescue's own
    # arithmetic back to us.
    #
    # THRESHOLD. The review that raised this proposed +/-0.1 kWh. Measured against
    # 2772 live quarters (2026-08-04..09-01, rescued slots excluded), +/-0.1 fires on
    # 40.4% of them -- 27.6 flags/day, which is a log-spammer, not a signal. The
    # non-rescued night population (pv < 0.05) closes tightly: median residual 0.0001
    # kWh, only 6% past 0.1. The default below fires on 2.2% (1.5/day), spread across
    # the day rather than clustered, and catches both signs.
    #
    # A PV-proportional allowance was considered and REJECTED on measurement: the
    # hypothesis was that load_kwh is blind to the AC-coupled Fronius, which would make
    # the residual scale with PV at roughly the Fronius production share (~0.58). The
    # measured slope is +0.113 kWh per kWh PV with r = 0.155, and the per-bucket medians
    # are not monotonic in PV (0.000 / +0.100 / +0.234 / -0.174 / -0.002). PV explains
    # almost none of the variance, so a flat tolerance is the honest form.
    #
    # NOTE: that calibration was run on a residual WITHOUT cyclic_kwh, which was not
    # persisted then (slot_observations.cyclic_kwh exists since 2026-11-03). If cyclic loads are
    # configured and material, re-check the live firing rate before trusting the default.
    balance_tolerance_kwh = float(recorder_cfg.get("balance_tolerance_kwh", 1.5))
    balance_tripped = (
        not load_rescued
        and not load_read_invalid
        and abs(balance_residual_kwh) > balance_tolerance_kwh
    )
    if balance_tripped:
        logger.warning(
            "Recorder: energy balance did not close for %s: residual %+.3f kWh "
            "(tolerance %.3f) — pv=%.3f import=%.3f export=%.3f charge=%.3f "
            "discharge=%.3f load=%.3f water=%.3f ev=%.3f cyclic=%.3f",
            slot_start,
            balance_residual_kwh,
            balance_tolerance_kwh,
            pv_kwh,
            import_kwh,
            export_kwh,
            batt_charge_kwh,
            batt_discharge_kwh,
            load_kwh,
            water_kwh,
            ev_charging_kwh,
            cyclic_kwh,
        )

    # Provenance: tag rescued rows AND unrescued-but-invalid reads (the latter so a
    # later repair/analysis can find them even though eval/train filters exclude them),
    # plus slots whose energy balance did not close.
    #
    # Written ONLY when one of these fires, never on every row. quarantine.py selects
    # its price-mint population on _NO_PROVENANCE -- quality_flags IS NULL or '{}' --
    # and treats anything else as claimed by a writer that "must not be relabelled"
    # (quarantine.py:61-63). Stamping every row would empty that population entirely.
    # Counters whose delta covered more than this slot (recorder gap): the energy
    # columns hold this slot's uniform share; the flag keeps the whole span.
    _multi_slot: Any = getattr(state_store, "multi_slot_deltas", None)
    multi_slot: dict[str, Any] = (
        dict(cast("dict[str, Any]", _multi_slot)) if isinstance(_multi_slot, dict) else {}
    )

    if (
        load_rescued
        or load_read_invalid
        or balance_tripped
        or grid_unmeasured
        or soc_stale
        or multi_slot
        or water_unmeasured
        or ev_unmeasured
        or base_load_clamped
        or pv_unmeasured
        or shadow_exact
    ):
        flags: dict[str, Any] = {}
        if water_unmeasured:
            flags["water_unmeasured"] = water_unmeasured
        if ev_unmeasured:
            flags["ev_unmeasured"] = ev_unmeasured
        if base_load_clamped:
            flags["base_load_clamped"] = True
        if pv_unmeasured:
            flags["pv_unmeasured"] = pv_unmeasured
        if shadow_exact:
            # Opt-in diagnostics only; free-form key that no reader interprets
            # (train/hindsight/savings match their own keys). Note it makes every
            # row "claimed" for quarantine.py, harmless for live rows (never
            # price-mint fingerprints) — which is why it is off by default.
            flags["shadow_exact"] = shadow_exact
        if multi_slot:
            flags["multi_slot_delta"] = multi_slot
        if grid_unmeasured:
            flags["grid_unmeasured"] = True
        if soc_stale:
            flags["soc_stale"] = True
        if load_rescued:
            flags["load_rescued"] = "energy_balance"
        if load_read_invalid:
            flags["load_read_invalid"] = True
        if balance_tripped:
            # The residual VALUE, not a boolean: a bare flag would bake today's
            # tolerance into history irreversibly, while the number stays re-derivable
            # against any later threshold.
            flags["balance_residual_kwh"] = round(balance_residual_kwh, 3)
        record["quality_flags"] = json.dumps(flags)

    logger.info(
        f"Recording observation for {slot_start}: SOC={soc_percent}% "
        f"PV={pv_kwh:.3f}kWh Load={load_kwh:.3f}kWh Water={water_kwh:.3f}kWh "
        f"EV={ev_charging_kwh:.3f}kWh Bat={battery_kw:.3f}kW"
    )

    # Validate energy values before storage.
    #
    # A ValueError here means system.grid.max_power_kw is absent, and that key is not
    # optional decoration — its absence means the configuration itself did not load.
    # Every sensor lookup above then returned nothing and this record is all zeros with
    # SOC=None, which is a FABRICATION, not a measurement of a quiet quarter.
    #
    # Live incident 2026-09-02/03: run.sh overwrote config.yaml with a 27-byte stub
    # after a parse failure (fixed separately), and the recorder wrote 44 consecutive
    # all-zero observations across eleven hours while logging this very warning each
    # time. They landed with quality_flags "{}" — indistinguishable from a real quarter
    # in which nothing happened, and from the pre-2026-08-08 price-mint rows that
    # backend/learning/quarantine.py exists to label.
    #
    # The row is still stored rather than skipped, on quarantine.py's reasoning: the
    # PRICE on it is real and is read by price_outlook's 14-day average and by the ML
    # price lags, so discarding it throws away good data to avoid bad. It is stored
    # TAGGED, so "never measured" cannot masquerade as "measured 0.0 kWh".
    try:
        max_kwh = get_max_energy_per_slot(config)
        validated = validate_energy_values(record, max_kwh)
        # validate_energy_values replaces a spike (or a non-finite value) with 0.0.
        # Name the columns it touched: a zeroed value is "unknown", and without the
        # flag the row reads as a measured quiet quarter.
        zeroed = sorted(
            key
            for key, value in validated.items()
            if key.endswith("_kwh") and value == 0.0 and record.get(key) != 0.0
        )
        record = validated
        if zeroed:
            _add_quality_flag(record, "load_spike_zeroed", zeroed)
    except ValueError as e:
        logger.warning(
            "Could not validate energy values: %s. Configuration looks absent — "
            "tagging this observation as unmeasured rather than storing zeros as fact.",
            e,
        )
        _add_quality_flag(record, "no_config", True)

    # Store
    df = pd.DataFrame([record])
    await store.store_slot_observations(df)
    await store.close()  # Clean up async engine connections


def _add_quality_flag(record: dict[str, Any], key: str, value: Any) -> None:
    """Add one flag to a record whose quality_flags may already be serialized."""
    flags: Any = {}
    if record.get("quality_flags"):
        try:
            flags = json.loads(str(record["quality_flags"]))
        except (ValueError, TypeError):
            flags = {}
    if not isinstance(flags, dict):
        flags = {}
    flags[key] = value
    record["quality_flags"] = json.dumps(flags)


async def _sleep_until_next_quarter() -> None:
    """Sleep until the next 15-minute boundary (UTC-based)."""
    now = datetime.now(UTC)
    minute_block = (now.minute // 15) * 15
    current_slot = now.replace(minute=minute_block, second=0, microsecond=0)
    next_slot = current_slot + timedelta(minutes=15)
    sleep_seconds = max(5.0, (next_slot - now).total_seconds())
    await asyncio.sleep(sleep_seconds)


async def backfill_missing_prices():
    """Backfill missing price data for historical observations."""
    try:
        from backend.core.prices import get_nordpool_data

        config = _load_config()
        db_path = config.get("learning", {}).get("sqlite_path", "data/planner_learning.db")
        tz_name = config.get("timezone", "Europe/Stockholm")
        tz = pytz.timezone(tz_name)

        store = LearningStore(db_path, tz)
        observations = await store.get_history_range(
            datetime.now(tz) - timedelta(days=30), datetime.now(tz)
        )

        missing_any = any(obs.get("import_price_sek_kwh") is None for obs in observations)
        if not missing_any:
            logger.info("[recorder] No missing prices to backfill.")
            await store.close()
            return

        logger.info("[recorder] Backfilling missing prices...")
        from backend.core.prices import get_nordpool_data_for_date

        def _local(raw: Any) -> datetime:
            ts = datetime.fromisoformat(raw) if isinstance(raw, str) else raw
            return tz.localize(ts) if ts.tzinfo is None else ts.astimezone(tz)

        missing = [o for o in observations if o.get("import_price_sek_kwh") is None]
        today = datetime.now(tz).date()
        days = sorted({_local(o["slot_start"]).date() for o in missing}, reverse=True)

        # Today comes from the cached series; every other day is fetched for
        # that day. Before, only today's series was consulted, so a slot whose
        # price was missed (every night's 23:45, until 2026-10-11) stayed
        # unpriced for good. Bounded per run: prices for a past day never change,
        # and the next run picks up whatever is left.
        indexed_prices: dict[datetime, dict[str, Any]] = {}
        for day in days[:_BACKFILL_MAX_DAYS_PER_RUN]:
            series = (
                await get_nordpool_data()
                if day == today
                else await get_nordpool_data_for_date(day)
            )
            for p in series or []:
                indexed_prices[p["start_time"]] = p

        rows_to_update: list[dict[str, Any]] = []
        for obs in missing:
            price_slot = indexed_prices.get(_local(obs["slot_start"]))
            if price_slot and price_slot.get("import_price_sek_kwh") is not None:
                rows_to_update.append(
                    {
                        "slot_start": obs["slot_start"],
                        "import_price_sek_kwh": price_slot["import_price_sek_kwh"],
                        "export_price_sek_kwh": price_slot.get("export_price_sek_kwh"),
                    }
                )

        if rows_to_update:
            # Only the rows that were missing a price — not a rewrite of every
            # priced row in the window, as this used to do on each run.
            await store.store_slot_prices(rows_to_update)
        logger.info(
            "[recorder] Price backfill: %d of %d unpriced slot(s) filled across %d day(s).",
            len(rows_to_update), len(missing), min(len(days), _BACKFILL_MAX_DAYS_PER_RUN),
        )

        await store.close()
    except Exception as e:
        logger.error(f"[recorder] Price backfill failed: {e}")
        import traceback

        traceback.print_exc()


async def main() -> int:
    """Background recorder loop: capture observations every 15 minutes."""
    print("[recorder] Starting live observation recorder (15m cadence)")

    config = _load_config()

    # Run backfill on startup
    try:
        # BackfillEngine.run is now async.
        backfill = BackfillEngine()
        await backfill.run()
    except Exception as e:
        print(f"[recorder] Backfill failed: {e}")

    # Run Price Backfill on startup
    await backfill_missing_prices()

    # Initialize disaggregator (REV // ML2)
    disaggregator = LoadDisaggregator(config)

    while True:
        try:
            await record_observation_from_current_state(config, disaggregator)
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"[recorder] Error while recording observation: {exc}")

        await _sleep_until_next_quarter()


if __name__ == "__main__":
    import contextlib

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
