"""
Deferrable smart-appliance controller — runtime wiring (turnkey, observe-first).

Give Darkstar a ``power_sensor`` (+ the plug's ``switch_entity``) and it does the rest:
auto-arms when a cycle starts (power rises), picks the cheapest FORECAST window for the
WHOLE cycle before the deadline (duration-aware, unlike a "is it cheap right now?"
trigger), detects done, publishes ``sensor.<prefix><id>_state``, and notifies.

Default OFF. Even when enabled it runs **observe-only** by default: it publishes state +
the forecast recommendation and sends notifications without touching the plug, so its
decisions can be verified first. Setting ``observe_only: false`` arms actuation (Fas 3):
the plug is held OFF only for an armed-but-deferred cycle and re-enabled at the cheapest
window (resume-on-power continues the programme); a RUNNING cycle is never interrupted,
an idle plug always stays ON (manual starts keep working), and the override boolean
forces straight through.

Pure logic lives in ``executor/deferrable.py`` (update_appliance_power_state,
recommend_appliance_action); this module is the I/O shell (read HA, read the planner
schedule, publish, notify, persist), mirroring ``ev_surplus_runtime`` / ``fmb_soc_runtime``.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

from .deferrable import (
    CUT_BY_HUMAN,
    CUT_BY_US,
    AppliancePowerConfig,
    AppliancePowerState,
    WindowSlot,
    classify_plug_cut,
    recommend_appliance_action,
    restore_decision,
    should_reclaim_after_manual_cut,
    update_appliance_power_state,
)

logger = logging.getLogger("darkstar.deferrable")

_STATE_FILE = "data/deferrable_state.json"
# Below this, a "cycle" is a fragment (a released-but-never-resumed run, a sensor
# hiccup), not a wash. Measured break-even on this site was ~0.20 kWh: under it the
# whole day's achievable electricity spread is worth less than the wait penalty, so
# "run now" wins regardless of price. Used only to distrust the INPUT, never to
# substitute a value.
_MIN_TRUSTWORTHY_CYCLE_KWH = 0.2
# Append-only per-cycle ledger (one JSON object per line), written on every "done"
# event so the savings load-shift credit has a durable arm->done record — the
# state file above only holds CURRENT state and wipes start_ts on completion.
_LEDGER_FILE = "data/deferrable_cycles.jsonl"
# Reserved key for chain-tracking metadata inside the state file (not a load id).
_CHAINS_KEY = "_chains"
# The cycle detectors merge measured runs separated by <20 min (cycle_learning's
# fixed merge_gap_minutes=20.0). A silent re-arm whose gap from the PHYSICAL stop
# (~ last_done_ts - done_delay_s) exceeds this is detected as a SEPARATE run, so
# the ledger chain must split too — otherwise the new run inherits the previous
# programme's armed_ts (fabricated shift credit) and its done row erases the
# previous one via the (load_id, armed_ts) dedupe. At the default done_delay_s=300
# the silent-rearm horizon (done_delay_s + rearm_cooldown_s = 1200 s) equals this
# gap, so the split can only trigger when done_delay_s > 300.
_CYCLE_MERGE_GAP_S = 1200.0
# Paths already warned about in load_forward_slots (reset when the file appears).
_missing_schedule_warned: set[str] = set()


def _f(v: Any) -> float | None:
    if v is None or v in ("unknown", "unavailable", ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@dataclass
class DeferrableApplianceCfg:
    """One appliance's control wiring (parsed from a ``deferrable_loads[]`` entry)."""

    id: str
    name: str
    power_sensor: str | None = None
    switch_entity: str | None = None
    override_entity: str | None = None
    typical_minutes_sensor: str | None = None  # learned duration; falls back to seed
    energy_sensor_learned: str | None = None  # learned per-cycle kWh; falls back to seed
    seed_energy_kwh: float = 0.0  # cycle energy when nothing is learned yet
    # What an hour of waiting is worth, in SEK. 0 = off (absolute cheapest window,
    # the historical behaviour). See cheapest_window_start for why this is a price
    # per hour and not a percentage.
    wait_cost_sek_per_hour: float = 0.0
    power: AppliancePowerConfig = field(default_factory=AppliancePowerConfig)
    seed_duration_min: float = 120.0
    deadline_mode: str = "cheapest_within_hours"  # or "hard_deadline"
    window_hours: float = 14.0
    hard_deadline: str | None = None  # "HH:MM"


@dataclass
class DeferrableRuntimeConfig:
    """``executor.deferrable_appliances`` config + the per-appliance list."""

    enabled: bool = False
    observe_only: bool = True
    notify_service: str | None = None
    publish_prefix: str = "darkstar_"
    slot_minutes: float = 15.0
    # MUST match ExecutorConfig.schedule_path's default. These are two parsers of
    # the same config key, and when the key is absent each falls back to its own
    # literal — they disagreed ("schedule.json" vs "data/schedule.json") from the
    # day this file was written until 2026-08-20, which left load_forward_slots
    # reading a path that does not exist, returning [], and recommend_appliance_
    # action failing open to "run" on EVERY tick. The forecast gate never gated:
    # it armed the dishwasher at 06:44 on a peak morning and "recommended" run.
    # Fail-open is right under deadline pressure; it is wrong as a permanent,
    # silent state. See also test_deferrable_runtime's default-parity test.
    schedule_path: str = "data/schedule.json"
    timezone: str = "Europe/Stockholm"
    appliances: list[DeferrableApplianceCfg] = field(default_factory=lambda: [])


def parse_deferrable_runtime_config(
    full_config: dict[str, Any],
) -> DeferrableRuntimeConfig | None:
    """Build runtime config from ``executor.deferrable_appliances`` + top-level
    ``deferrable_loads``. None when the executor block is absent."""
    executor = cast("dict[str, Any]", full_config.get("executor", {}) or {})
    raw = executor.get("deferrable_appliances")
    if not isinstance(raw, dict):
        return None
    raw = cast("dict[str, Any]", raw)

    appliances: list[DeferrableApplianceCfg] = []
    for c in cast("list[dict[str, Any]]", full_config.get("deferrable_loads", []) or []):
        if not c.get("id") or not c.get("enabled", True):
            continue
        if not c.get("power_sensor"):
            continue  # turnkey path requires a power sensor
        lid = str(c["id"])
        prefix = str(raw.get("publish_prefix", "darkstar_"))
        appliances.append(
            DeferrableApplianceCfg(
                id=lid,
                name=str(c.get("name", lid)),
                power_sensor=c.get("power_sensor") or None,
                switch_entity=c.get("switch_entity") or None,
                override_entity=c.get("override_entity") or None,
                typical_minutes_sensor=f"sensor.{prefix}{_slug(lid)}_typical_minutes",
                energy_sensor_learned=f"sensor.{prefix}{_slug(lid)}_last_cycle_energy",
                seed_energy_kwh=float(c.get("energy_kwh", 0.0) or 0.0),
                wait_cost_sek_per_hour=float(c.get("wait_cost_sek_per_hour", 0.0) or 0.0),
                power=AppliancePowerConfig(
                    on_threshold_w=float(c.get("on_threshold_w", 10.0)),
                    off_threshold_w=float(c.get("off_threshold_w", 3.0)),
                    start_debounce_s=float(c.get("start_debounce_s", 3.0)),
                    done_delay_s=float(c.get("done_delay_s", 300.0)),
                    power_scale=float(c.get("power_scale", 1.0)),
                    manual_cut_return_s=float(c.get("manual_cut_return_minutes", 0.0) or 0.0)
                    * 60.0,
                    manual_cut_ask=bool(c.get("manual_cut_ask", False)),
                ),
                seed_duration_min=float(c.get("duration_min", 120.0)),
                deadline_mode=str(c.get("deadline_mode", "cheapest_within_hours")),
                window_hours=float(c.get("window_hours", 14.0)),
                hard_deadline=c.get("hard_deadline") or None,
            )
        )

    return DeferrableRuntimeConfig(
        enabled=bool(raw.get("enabled", False)),
        observe_only=bool(raw.get("observe_only", True)),
        notify_service=raw.get("notify_service") or None,
        publish_prefix=str(raw.get("publish_prefix", "darkstar_")),
        slot_minutes=float(raw.get("slot_minutes", 15.0)),
        schedule_path=str(executor.get("schedule_path", "data/schedule.json")),
        timezone=str(full_config.get("timezone", "Europe/Stockholm")),
        appliances=appliances,
    )


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s.strip().lower())


def load_forward_slots(schedule_path: str, now_ts: float, tz_name: str) -> list[WindowSlot]:
    """Read the planner schedule.json into forward price slots for window scheduling.

    Returns slots from one slot before ``now`` onward (so the in-progress slot counts),
    sorted by start. Empty on any read/parse failure (caller then can't recommend a defer).
    """
    try:
        import pytz

        path = Path(schedule_path)
        if not path.exists():
            # Loud, once per path: an absent schedule means every recommendation
            # fails open to "run" — the gate silently stops gating, which reads
            # as a decision. A misconfigured path must not look like a quiet day.
            if str(path) not in _missing_schedule_warned:
                _missing_schedule_warned.add(str(path))
                logger.warning(
                    "Deferrable: schedule file %s does not exist — every appliance "
                    "recommendation will fail open to 'run' until it appears",
                    path,
                )
            return []
        _missing_schedule_warned.discard(str(path))
        with path.open(encoding="utf-8") as fh:
            payload = cast("dict[str, Any]", json.load(fh))
        schedule = cast("list[dict[str, Any]]", payload.get("schedule", []) or [])
        tz = pytz.timezone(tz_name)
        out: list[WindowSlot] = []
        for s in schedule:
            start_str = s.get("start_time")
            if not start_str:
                continue
            try:
                start = datetime.fromisoformat(str(start_str).replace("Z", "+00:00"))
                start = tz.localize(start) if start.tzinfo is None else start
            except (ValueError, TypeError):
                continue
            price = _f(s.get("import_price_sek_kwh"))
            if price is None:
                continue
            # Surplus view (optional): the plan's export in this slot and its price.
            # Missing => the slot prices at import, exactly as before.
            out.append(WindowSlot(
                start_ts=start.timestamp(), import_price_sek_kwh=price,
                export_price_sek_kwh=_f(s.get("export_price_sek_kwh")),
                export_kw=max(0.0, _f(s.get("export_kw")) or 0.0),
            ))
        out.sort(key=lambda w: w.start_ts)
        # Keep current + future (drop deep past).
        return [w for w in out if w.start_ts >= now_ts - 7200.0]
    except Exception as exc:  # never let a bad schedule break the tick
        logger.warning("Deferrable: failed to load schedule slots: %s", exc)
        return []


class DeferrableApplianceController:
    """Stateful runtime: reads HA + schedule, runs the state machine, publishes, notifies."""

    def __init__(
        self,
        cfg: DeferrableRuntimeConfig,
        state_file: str = _STATE_FILE,
        ledger_file: str | None = None,
    ):
        self.cfg = cfg
        self._state_file = state_file
        # Darkstar's own HA user id, discovered once from a sensor only Darkstar writes.
        # None until discovered (or if discovery fails) — every consumer degrades to the
        # conservative reading, never to "that was us".
        self._own_user_id: str | None = None
        # Default the ledger next to the state file (data/ in production), so a
        # custom state location — e.g. a test tmp dir — keeps both together.
        self._ledger_file = ledger_file or str(
            Path(state_file).parent / Path(_LEDGER_FILE).name
        )
        self._state: dict[str, AppliancePowerState] = {}
        # Per-appliance cycle-chain metadata for the ledger: armed_ts of the FIRST
        # genuine arm (a rearm-cooldown continuation must not move it), whether we
        # ever held the plug, and the deadline anchored to that first arm.
        self._chains: dict[str, dict[str, Any]] = {}
        self._boot_recovered = False
        self._load_state()

    def _load_state(self) -> None:
        try:
            p = Path(self._state_file)
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                chains = raw.pop(_CHAINS_KEY, None)
                if isinstance(chains, dict):
                    self._chains = cast("dict[str, dict[str, Any]]", chains)
                for lid, d in raw.items():
                    self._state[lid] = AppliancePowerState(**d)
        except Exception as exc:
            logger.warning("Deferrable: could not load state: %s", exc)

    def _save_state(self) -> None:
        try:
            p = Path(self._state_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            blob: dict[str, Any] = {lid: asdict(s) for lid, s in self._state.items()}
            if self._chains:
                blob[_CHAINS_KEY] = self._chains
            p.write_text(json.dumps(blob), encoding="utf-8")
        except Exception as exc:
            logger.warning("Deferrable: could not save state: %s", exc)

    def _append_ledger(self, row: dict[str, Any]) -> None:
        """Append one completed-cycle record to the JSONL ledger (never raises)."""
        try:
            p = Path(self._ledger_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except Exception as exc:
            logger.warning(
                "Deferrable: cycle-ledger append failed for %s: %s", row.get("load_id"), exc
            )

    async def _read_on(self, ha: Any, entity: str | None, default: bool = False) -> bool:
        if not entity:
            return default
        v = await ha.get_state_value(entity)
        if v is None:
            return default
        return str(v).lower() in ("on", "true", "1", "home", "open")

    def _deadline_ts(
        self, cfg: DeferrableApplianceCfg, now_dt: datetime, start_ts: float | None
    ) -> float | None:
        """Deadline anchored to when the cycle ARMED, not to the current tick.

        A now-anchored deadline is a rolling horizon that never closes (a cheaper
        block always exists somewhere in the next N hours => hold forever) and a
        missed hard deadline would re-roll +24h each crossing. Anchoring to
        start_ts bounds every hold: once the anchored deadline passes,
        recommend_appliance_action fails open to "run".
        """
        anchor_dt = (
            datetime.fromtimestamp(start_ts, tz=now_dt.tzinfo)
            if start_ts is not None
            else now_dt
        )
        if cfg.deadline_mode == "hard_deadline" and cfg.hard_deadline:
            try:
                hh, mm = (int(x) for x in cfg.hard_deadline.split(":"))
            except ValueError:
                return None
            target = anchor_dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if target <= anchor_dt:
                target = target + timedelta(days=1)
            return target.timestamp()
        # cheapest_within_hours (soft): window_hours from ARMING
        return anchor_dt.timestamp() + cfg.window_hours * 3600.0

    async def run(
        self, ha: Any, now_ts: float, now_dt: datetime, *, shadow: bool = False
    ) -> dict[str, Any]:
        """One control cycle (observe-first)."""
        cfg = self.cfg
        if not cfg.enabled or not cfg.appliances:
            return {"enabled": False}

        # Boot recovery: if the persisted state was lost (an add-on update wipes
        # /app/data) while a plug was held OFF, no state entry exists and the cycle
        # can never re-arm through a dead plug — stranded until a human notices. On
        # the first actuating tick, power ON any configured plug that reads OFF and
        # has NO state entry (a live hold always has one). Trade-off: a deliberately
        # off idle plug is re-enabled once per add-on start — harmless for an idle
        # machine, and we notify.
        if not self._boot_recovered and not cfg.observe_only and not shadow:
            self._boot_recovered = True
            for app in cfg.appliances:
                if not app.switch_entity or app.id in self._state:
                    continue
                sw = await ha.get_state_value(app.switch_entity)
                if sw is not None and str(sw).lower() == "off":
                    try:
                        await ha.set_switch(app.switch_entity, True)
                        logger.warning(
                            "Deferrable: boot recovery — re-enabled %s (no persisted hold state)",
                            app.switch_entity,
                        )
                        if cfg.notify_service:
                            await ha.send_notification(
                                cfg.notify_service,
                                app.name,
                                "Plug re-enabled after restart (hold state lost)",
                            )
                    except Exception as exc:
                        logger.warning(
                            "Deferrable: boot recovery failed for %s: %s", app.id, exc
                        )

        slots = load_forward_slots(cfg.schedule_path, now_ts, cfg.timezone)
        summaries: list[dict[str, Any]] = []

        for app in cfg.appliances:
            if not app.power_sensor:
                continue
            # Full state, not just the value: last_changed says when the reading BECAME
            # this, which is what lets an already-sustained draw arm on the first tick
            # instead of waiting for a second one 60 s later (see power_since in
            # update_appliance_power_state).
            power_state = cast(
                "dict[str, Any] | None", await ha.get_state(app.power_sensor)
            )
            power_raw = (
                power_state.get("state")
                if isinstance(power_state, dict)
                else await ha.get_state_value(app.power_sensor)
            )
            power_readable = power_raw is not None and str(power_raw) not in (
                "unknown",
                "unavailable",
                "",
            )
            power = _f(power_raw) or 0.0
            power_since = None
            if isinstance(power_state, dict):
                _raw_since = power_state.get("last_changed") or power_state.get(
                    "last_updated"
                )
                if isinstance(_raw_since, str):
                    try:
                        power_since = datetime.fromisoformat(
                            _raw_since.replace("Z", "+00:00")
                        ).timestamp()
                    except ValueError:
                        power_since = None
            override = await self._read_on(ha, app.override_entity)
            sw_state = (
                await ha.get_state(app.switch_entity) if app.switch_entity else None
            )
            sw_raw = (
                cast("dict[str, Any]", sw_state).get("state")
                if isinstance(sw_state, dict)
                else None
            )
            # HA stamps the context that produced the state: a service call carries the
            # calling user's id, a device reporting itself carries None. Free here — the
            # same read that gives us on/off tells us whose hand it was.
            sw_user_id = (
                cast(
                    "dict[str, Any]",
                    cast("dict[str, Any]", sw_state).get("context") or {},
                ).get("user_id")
                if isinstance(sw_state, dict)
                else None
            )
            switch_readable = sw_raw is not None and str(sw_raw) not in (
                "unknown",
                "unavailable",
            )
            switch_on = (
                str(sw_raw).lower() in ("on", "true", "1") if switch_readable else True
            )

            prev = self._state.get(app.id, AppliancePowerState())

            # FREEZE on unreadable sensors: a device that dropped off the network (its
            # power sensor and plug flap together) must not advance the state machine —
            # power 'unavailable'->0.0 with an hours-old below_since would fire a false
            # "done", drop pending, and strand a held plug OFF forever (the VVB
            # stuck-switch incident, inverted). Publish the last state as stale, touch
            # nothing, and resume when readings return.
            frozen = not power_readable or (bool(app.switch_entity) and not switch_readable)
            if frozen:
                label = self._label(prev, "run", override) + " (stale)"
                await self._publish(ha, app, prev, label, "run", None, power, override, None)
                summaries.append(
                    {"id": app.id, "state": label, "power": None,
                     "action": "frozen", "event": None, "plug": None}
                )
                continue

            new_state, event = update_appliance_power_state(
                prev, power, switch_on, now_ts, app.power, power_since=power_since
            )
            new_state.held_by_us = prev.held_by_us and not switch_on
            # A named hand on the plug outranks our own memory of holding it. Without
            # this, a person switching off a plug Darkstar already held stayed invisible
            # (the state never changes, only the context does) and Darkstar would
            # re-energize it at the next window, overriding them.
            if not switch_on and switch_readable:
                actor = classify_plug_cut(
                    context_user_id=sw_user_id,
                    darkstar_user_id=await self._darkstar_user_id(ha),
                    held_by_us=new_state.held_by_us,
                )
                if actor == CUT_BY_HUMAN and new_state.held_by_us:
                    logger.info(
                        "Deferrable: %s — a person switched the plug off while we held "
                        "it; releasing our hold to them",
                        app.id,
                    )
                    new_state.held_by_us = False
                    new_state.manual_off_since = now_ts
                elif actor == CUT_BY_US:
                    new_state.manual_off_since = None
            if switch_on:
                # Answered — by a tap, by the app, by anyone. Nothing left to ask.
                new_state.restore_asked_at = None
            self._state[app.id] = new_state

            # Cycle-chain tracking for the ledger. A genuine "armed" event starts a
            # new chain; a silent re-arm within rearm_cooldown_s (continuation —
            # soak pause, resume after re-power) keeps the FIRST armed_ts so the
            # ledger row reflects the human's original start press. Deadline is
            # anchored to that first arm, mirroring _deadline_ts semantics.
            if event == "armed":
                self._chains[app.id] = {
                    "armed_ts": new_state.start_ts,
                    "held_ever": bool(new_state.held_by_us),
                    "deadline_ts": self._deadline_ts(app, now_dt, new_state.start_ts),
                }
            elif new_state.pending and not prev.pending:
                # Silent continuation re-arm. Keep the first-press chain ONLY
                # while cycle detection will merge the runs into one; past the
                # merge gap the runs split, and inheriting the old armed_ts would
                # price a distinct (never-deferred) programme against the previous
                # arm anchor. Also fresh when chain state was lost (restart/wipe):
                # no original press is known — record the resume honestly rather
                # than inventing an earlier timestamp.
                runs_will_split = (
                    prev.last_done_ts is not None
                    and (now_ts - (prev.last_done_ts - app.power.done_delay_s)) > _CYCLE_MERGE_GAP_S
                )
                if app.id not in self._chains or runs_will_split:
                    self._chains[app.id] = {
                        "armed_ts": new_state.start_ts,
                        "held_ever": bool(new_state.held_by_us),
                        "deadline_ts": self._deadline_ts(app, now_dt, new_state.start_ts),
                    }

            # Forecast recommendation (duration-aware) for an armed cycle.
            action, window_start = "run", None
            if new_state.pending and not override:
                duration_min = _f(await ha.get_state_value(app.typical_minutes_sensor or "")) or (
                    app.seed_duration_min
                )
                duration_slots = max(1, math.ceil(duration_min / cfg.slot_minutes))
                deadline_ts = self._deadline_ts(app, now_dt, new_state.start_ts)
                # Cycle energy turns the price curve into kronor so the wait price is
                # comparable with it. Learned first, seed second; without either the
                # penalty stays off rather than scoring a dimensionless number.
                energy_kwh, energy_src = await self._cycle_energy_kwh(ha, app)
                # A too-small energy does not merely bias this scorer, it DISABLES
                # deferral: the electricity term scales with kWh while the wait penalty
                # is absolute SEK/hour, so below break-even "run now" wins against every
                # possible price curve. Rather than let that happen silently, drop the
                # penalty — which is exactly the documented behaviour when no energy is
                # known at all (absolute cheapest window), and errs toward deferring.
                wait_cost = app.wait_cost_sek_per_hour
                if 0.0 < energy_kwh < _MIN_TRUSTWORTHY_CYCLE_KWH and wait_cost > 0.0:
                    logger.warning(
                        "Deferrable: %s cycle energy %.3f kWh (%s) is below the %.2f kWh "
                        "plausibility floor — dropping the wait penalty for this "
                        "decision so a fragment cannot silently disable deferral",
                        app.id, energy_kwh, energy_src, _MIN_TRUSTWORTHY_CYCLE_KWH,
                    )
                    wait_cost = 0.0
                # The cycle's average draw lets surplus slots price at the export
                # price (WindowSlot.effective_price). Unknown energy => 0 => import
                # only, the legacy scorer.
                appliance_kw = (
                    energy_kwh / (duration_min / 60.0)
                    if energy_kwh > 0.0 and duration_min > 0.0 else 0.0
                )
                action, window_start = recommend_appliance_action(
                    slots, now_ts, duration_slots, deadline_ts,
                    energy_kwh=energy_kwh,
                    wait_cost_sek_per_hour=wait_cost,
                    appliance_kw=appliance_kw,
                )

            # Fas 3 — plug actuation (only outside observe/shadow, only on a readable
            # switch). Semantics:
            #  - PAUSE only at genuine start detection (the "armed" event — a re-arm
            #    within rearm_cooldown_s is a continuation and emits none) or while WE
            #    are already holding the plug OFF. Never mid-cycle.
            #  - RESUME (ON) only a hold WE own, when the window arrives / the anchored
            #    deadline forces / override demands. A plug the USER cut (held_by_us
            #    False) is never re-energized — manual off wins, pending or not.
            #  - IDLE / DONE: hands off entirely.
            # Hand a manually cut cycle back to Darkstar once its timer expires. Done
            # BEFORE the actuation block so the reclaimed hold flows straight into the
            # ordinary defer/run logic below: the cycle waits for its cheap window
            # rather than snapping on the instant the timer runs out.
            reclaimed = should_reclaim_after_manual_cut(
                switch_on=switch_on,
                held_by_us=new_state.held_by_us,
                manual_off_since=new_state.manual_off_since,
                now_ts=now_ts,
                manual_cut_return_s=app.power.manual_cut_return_s,
            )
            decision = restore_decision(
                reclaim_due=reclaimed,
                ask=app.power.manual_cut_ask,
                can_notify=bool(cfg.notify_service) and not shadow,
                restore_asked_at=new_state.restore_asked_at,
                now_ts=now_ts,
                manual_cut_return_s=app.power.manual_cut_return_s,
            )
            if decision == "ask":
                new_state.restore_asked_at = now_ts
                await self._ask_about_restore(ha, app, new_state.pending)
                reclaimed = False  # the plug stays off until a human says otherwise
            elif decision == "restore":
                new_state.held_by_us = True
                new_state.manual_off_since = None
                new_state.restore_asked_at = None
                logger.info(
                    "Deferrable: %s reclaimed after manual cut (%.0f min) — %s",
                    app.id,
                    app.power.manual_cut_return_s / 60.0,
                    "resuming at its next scheduled window"
                    if new_state.pending
                    else "restoring the plug to its resting ON state",
                )
            else:
                reclaimed = False

            plug_cmd: str | None = None
            if (
                not cfg.observe_only
                and not shadow
                and app.switch_entity
                and switch_readable
            ):
                desired_on: bool | None = None
                if new_state.pending:
                    if (
                        action == "defer"
                        and not override
                        and (event == "armed" or new_state.held_by_us)
                    ):
                        desired_on = False
                    elif switch_on or new_state.held_by_us:
                        # run/override: keep a powered plug on, or release OUR hold.
                        desired_on = True
                    # else: user-cut plug (off, not ours) — hands off.
                elif reclaimed:
                    # IDLE and reclaimed: restore the resting state. Start detection
                    # watches the appliance's own draw, so a plug left off is not a
                    # machine kept safe — it is a detector switched off.
                    desired_on = True
                if desired_on is not None and desired_on != switch_on:
                    try:
                        ok = await ha.set_switch(app.switch_entity, desired_on)
                        plug_cmd = ("on" if desired_on else "off") if ok else "failed"
                        if ok:
                            # Ownership only — switch_was_on is deliberately NOT set
                            # here: the next tick's real switch read must see the
                            # OFF->ON transition so the state machine grants its
                            # re-power grace (below_since reset).
                            new_state.held_by_us = not desired_on
                    except Exception as exc:
                        logger.warning(
                            "Deferrable: plug actuation failed for %s: %s", app.id, exc
                        )
                        plug_cmd = "failed"

            chain = self._chains.get(app.id)
            if chain is not None and new_state.held_by_us:
                chain["held_ever"] = True

            if event == "done":
                # armed_ts comes from the chain (FIRST arm of the programme) with
                # prev.start_ts as fallback — read BEFORE the state machine cleared
                # it on the "done" transition. The chain is deliberately kept: a
                # rearm-cooldown continuation that completes later appends another
                # row with the SAME (load_id, armed_ts), and the ledger reader
                # collapses those to the final done. Only the next genuine "armed"
                # starts a fresh chain.
                self._append_ledger(
                    {
                        "load_id": app.id,
                        "armed_ts": (chain or {}).get("armed_ts") or prev.start_ts,
                        "done_ts": now_ts,
                        "held_by_us_ever": bool((chain or {}).get("held_ever", False)),
                        "deadline_ts": (chain or {}).get("deadline_ts"),
                        # Not cheaply available here (only instantaneous W reads);
                        # the publisher back-fills measured_kwh + run window from
                        # cycle detection at the first publish after done
                        # (savings_loadshift.enrich_cycle_ledger), so the row
                        # stays priceable beyond the detection history horizon.
                        "measured_kwh": None,
                    }
                )

            label = self._label(new_state, action, override)
            await self._publish(
                ha, app, new_state, label, action, window_start, power, override, plug_cmd
            )
            await self._maybe_notify(ha, app, event, action, window_start, override, shadow)

            summaries.append(
                {"id": app.id, "state": label, "power": round(power, 1),
                 "action": action, "event": event, "plug": plug_cmd}
            )

        self._save_state()
        logger.info("Deferrable (observe=%s): %s", cfg.observe_only,
                    [(s["id"], s["state"], s["action"]) for s in summaries])
        return {"enabled": True, "observe_only": cfg.observe_only, "appliances": summaries}

    def _label(self, st: AppliancePowerState, action: str, override: bool) -> str:
        if not st.pending:
            return "idle"
        if st.running:
            return "running"
        if override:
            return "armed"
        return "waiting" if action == "defer" else "armed"

    async def _ask_about_restore(
        self, ha: Any, app: DeferrableApplianceCfg, pending: bool
    ) -> None:
        """Put the choice back to the owner as an actionable notification.

        Two buttons, and the safe one needs no tap: ignoring this leaves the plug off.
        "Turn it on" is handled by an HA automation listening for
        mobile_app_notification_action — Darkstar deliberately does not act on the tap
        itself, because the plug going ON is the signal it already reads every tick.

        The tag makes a later ask REPLACE the earlier one rather than stacking a new
        card every interval.
        """
        what = (
            "En påbörjad körning avbröts"
            if pending
            else "Kontakten har varit avstängd"
        )
        await ha.send_notification(
            self.cfg.notify_service,
            app.name,
            f"{what} i {app.power.manual_cut_return_s / 3600.0:.0f} h. "
            "Ska den fortsätta vara av, eller slår vi på igen?",
            {
                "tag": f"darkstar_plug_{_slug(app.id)}",
                "actions": [
                    {
                        "action": f"DARKSTAR_PLUG_ON_{_slug(app.id).upper()}",
                        "title": "Slå på igen",
                    },
                    {
                        "action": f"DARKSTAR_PLUG_KEEP_OFF_{_slug(app.id).upper()}",
                        "title": "Låt vara av",
                    },
                ],
            },
        )

    async def _darkstar_user_id(self, ha: Any) -> str | None:
        """Darkstar's own HA user id, discovered once and cached for the process.

        Read from a sensor only Darkstar writes: HA stamps our published state with the
        context of our own token, so reading one back names us unambiguously. One HTTP
        read per process, and a failure simply leaves it None — callers then fall back
        to the conservative reading rather than guessing that a cut was ours.
        """
        if self._own_user_id is not None or not self.cfg.appliances:
            return self._own_user_id
        oid = f"sensor.{self.cfg.publish_prefix}{_slug(self.cfg.appliances[0].id)}_state"
        try:
            st = await ha.get_state(oid)
        except Exception as exc:
            logger.debug("Deferrable: could not discover own user id: %s", exc)
            return None
        if isinstance(st, dict):
            uid = cast(
                "dict[str, Any]", cast("dict[str, Any]", st).get("context") or {}
            ).get("user_id")
            if uid:
                self._own_user_id = str(uid)
                logger.info("Deferrable: Darkstar's HA user id is %s", self._own_user_id)
        return self._own_user_id

    async def _publish(
        self, ha: Any, app: DeferrableApplianceCfg, st: AppliancePowerState,
        label: str, action: str, window_start: float | None, power: float, override: bool,
        plug_cmd: str | None = None,
    ) -> None:
        oid = f"{self.cfg.publish_prefix}{_slug(app.id)}_state"
        rec_start = (
            datetime.fromtimestamp(window_start).astimezone().isoformat()
            if window_start is not None
            else None
        )
        attrs: dict[str, Any] = {
            "friendly_name": f"{app.name} status",
            "icon": "mdi:washing-machine",
            "load_id": app.id,
            "power_w": round(power, 1),
            "recommended_action": action,
            "recommended_start": rec_start,
            "would_defer": bool(st.pending and action == "defer"),
            "override": override,
            "observe_only": self.cfg.observe_only,
            "plug_commanded": plug_cmd,
            "armed_since": (
                datetime.fromtimestamp(st.start_ts).astimezone().isoformat()
                if st.start_ts is not None
                else None
            ),
        }
        try:
            await ha.set_state(f"sensor.{oid}", label, attrs)
        except Exception as exc:
            logger.warning("Deferrable: publish failed for %s: %s", app.id, exc)

    async def _cycle_energy_kwh(
        self, ha: Any, app: DeferrableApplianceCfg
    ) -> tuple[float, str]:
        """This cycle's expected energy in kWh, and where the number came from.

        LEARNED FIRST — and the learned value is the ``typical_energy_kwh`` ATTRIBUTE,
        a median over complete cycles, not the sensor's STATE. The state is
        ``last_cycle_energy``: literally the previous run, however unrepresentative.
        Reading the state here was the 2026-09-02 washer incident. The 2026-08-31 cycle
        had been correctly deferred, released at 12:07, never resumed by hand, and so
        measured 0.057 kWh of tumbling with no heat phase. That fragment became the next
        decision's entire cost basis: 0.1 kWh, which put the whole day's price spread
        below the wait penalty and ran the machine through the day's three most
        expensive hours. A median over five cycles cannot be moved like that — which is
        exactly why the duration input, the same statistic, survived the same event.

        Gated on the ``learned`` flag the publisher sets alongside it, so a median over
        too few cycles is not trusted either. Falls back to the last cycle, then to the
        configured seed, so an appliance with no history behaves exactly as before.
        """
        entity = app.energy_sensor_learned or ""
        if entity:
            state = cast("dict[str, Any] | None", await ha.get_state(entity))
            if state:
                attrs = cast("dict[str, Any]", state.get("attributes") or {})
                typical = _f(attrs.get("typical_energy_kwh"))
                if typical and attrs.get("learned"):
                    return typical, "learned median"
                last = _f(state.get("state"))
                if last:
                    return last, "last cycle"
        return app.seed_energy_kwh, "config seed"

    async def _maybe_notify(
        self, ha: Any, app: DeferrableApplianceCfg, event: str | None,
        action: str, window_start: float | None, override: bool, shadow: bool,
    ) -> None:
        if not self.cfg.notify_service or event is None or shadow:
            return
        title = app.name
        if event == "armed":
            if override:
                msg = "Started (override — running now)"
            elif action == "defer" and window_start is not None:
                when = datetime.fromtimestamp(window_start).astimezone().strftime("%H:%M")
                verb = "would wait" if self.cfg.observe_only else "waiting"
                msg = f"Started — cheaper window at {when}, {verb} (Darkstar)"
            else:
                msg = "Started (good window)"
        elif event == "done":
            msg = "Done"
        else:
            return
        try:
            await ha.send_notification(self.cfg.notify_service, title, msg)
        except Exception as exc:
            logger.warning("Deferrable: notify failed for %s: %s", app.id, exc)
