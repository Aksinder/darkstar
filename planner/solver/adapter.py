"""
Kepler Adapter Module

Convert between Planner DataFrame format and Kepler solver types.
Migrated from backend/kepler/adapter.py during Rev K13 modularization.
"""

import logging
import math
from dataclasses import replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from .types import (
    DeferrableLoadInput,
    EVChargerInput,
    EVDepartureTarget,
    ExcessPVSinkSpec,
    IncentiveBucket,
    KeplerConfig,
    KeplerInput,
    KeplerInputSlot,
    KeplerResult,
    LoadGroup,
    LoadPriority,
    WaterHeaterInput,
    planned_slot_hours,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)

# Absorption-cap headroom over the trailing daily absorption average. 1.5 leaves room
# for an above-average day without re-opening the phantom (trailing ~2.5 -> cap 6 via
# the min_kwh floor anyway on this site); a surprise draw beyond it is picked up by
# the next replan via heated_today/absorbed_today.
_ABSORB_CAP_MARGIN = 1.5
# Demand-ratchet headroom over MEASURED same-day absorption: once the tank has
# demonstrably taken absorbed_today, the cap allows 30% more, so a big-draw day keeps
# expanding its own budget for as long as the tank keeps absorbing. The thermostat
# terminates the loop physically the moment the tank is full.
_ABSORB_RATCHET_MARGIN = 1.3


def _parse_load_groups(config: dict[str, Any]) -> list[LoadGroup]:
    """Parse the optional top-level ``load_groups:`` list.

    A group with no positive cap or no members is dropped rather than added as a
    no-op: an empty ceiling in the model reads like a real one when debugging a plan.
    """
    raw: Any = config.get("load_groups") or []
    if not isinstance(raw, list):
        logger.warning("load_groups is not a list — ignoring")
        return []
    groups: list[LoadGroup] = []
    for entry in cast("list[dict[str, Any] | list[Any] | str | float | None]", raw):
        if not isinstance(entry, dict):
            continue
        gid = str(entry.get("id") or "").strip()
        try:
            cap = float(entry.get("max_power_kw") or 0.0)
        except (TypeError, ValueError):
            cap = 0.0
        members = [
            str(m) for m in cast("Iterable[Any]", entry.get("members") or []) if str(m).strip()
        ]
        if not gid or cap <= 0.0 or not members:
            logger.warning(
                "load_group %r skipped (needs id, max_power_kw > 0 and members)",
                gid or entry,
            )
            continue
        groups.append(LoadGroup(id=gid, max_power_kw=cap, members=members))
        logger.info("Load group %s: %.2f kW shared by %s", gid, cap, ", ".join(members))
    return groups


# Phase names accepted in per-device phase_map lists -> the learned profile's keys.
# Same vocabulary as the load balancer (a/b/c = L1/L2/L3 on this site).
_PHASE_KEYS = {
    "a": "A",
    "b": "B",
    "c": "C",
    "l1": "A",
    "l2": "B",
    "l3": "C",
    "1": "A",
    "2": "B",
    "3": "C",
}


def normalize_phase_map(raw: Any, device_id: str = "?") -> list[str]:
    """``[a|b|c|l1..l3|1..3]`` -> ``["A", ...]`` (deduplicated, order kept).

    Empty/absent => [] (unknown: the fuse-relief rows split it evenly). An unknown
    name is dropped LOUDLY — a guessed phase moves load onto the wrong conductor.
    """
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for p in cast("list[Any]", raw):
        key = _PHASE_KEYS.get(str(p).strip().lower())
        if key is None:
            logger.warning("%s: phase_map entry %r unknown - ignored", device_id, p)
        elif key not in out:
            out.append(key)
    return out


def ev_surplus_phase_maps(config: dict[str, Any]) -> dict[str, Any]:
    """``{charger_id: phase_map}`` from executor.ev_surplus.chargers[] — the servo's
    existing per-charger wiring, the fallback when an ev_chargers[] entry has none."""
    ex: Any = config.get("executor")
    evs: Any = cast("dict[str, Any]", ex).get("ev_surplus") if isinstance(ex, dict) else None
    raw: Any = cast("dict[str, Any]", evs).get("chargers") if isinstance(evs, dict) else None
    if not isinstance(raw, list):
        return {}
    return {
        str(c.get("id")): c.get("phase_map")
        for c in cast("list[dict[str, Any] | list[Any] | str | float | None]", raw)
        if isinstance(c, dict) and c.get("id") and c.get("phase_map")
    }


def _get_config_version(config: dict[str, Any]) -> int:
    """Detect config format version for ARC15 migration compatibility."""
    return int(config.get("config_version", 1))


def cyclic_loads_as_heater_specs(
    cyclic_loads_config: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Translate ``cyclic_loads:`` entries into the shape build_water_heater_inputs reads.

    A pool pump and a water heater are the SAME problem to the solver: a recurring
    daily energy need, splittable across slots, with a minimum spacing between starts
    and a maximum gap between them. The MILP block contains no temperature term at all
    — only the executor's actuation is temperature-shaped — so a second copy of that
    block for pumps would be duplicated constraints to keep in sync forever, for zero
    modelling gain.

    What genuinely differs is naming and actuation, and both live outside the solver.
    So cyclic loads are mapped onto the same primitive here and routed back out by id
    in the executor, which drives them as switches instead of writing a temperature.

    The config surface keeps honest names (``max_hours_between``, not
    ``max_hours_between_heating``) — a pool pump should not have to be spelled as a
    water heater in the user's own config.
    """
    specs: list[dict[str, Any]] = []
    for raw in cyclic_loads_config or []:
        if not isinstance(raw, dict):
            continue
        spec = dict(raw)
        # Copy only PRESENT values: setdefault would not rescue a key that exists
        # holding None, and float(None) is a crash rather than a default.
        if spec.get("max_hours_between") is not None:
            spec["max_hours_between_heating"] = spec["max_hours_between"]
        if spec.get("max_hours_between_heating") is None:
            spec["max_hours_between_heating"] = 24.0
        if spec.get("min_spacing_hours") is not None:
            spec["water_min_spacing_hours"] = spec["min_spacing_hours"]
        else:
            # Spacing DEFAULTS TO ZERO for cyclic loads, unlike tanks (5 h). Two reasons,
            # both load-bearing. Semantics: spacing exists so tank heating does not
            # fragment into comfortless slivers; a pump has no reheat dynamics and WANTS
            # fragmentation freedom — max_hours_between is its real requirement.
            # Solver cost: the spacing constraint is disjunctive, and inheriting the
            # tanks' 5 h default measured 36 s vs 11 s on the live 2026-08-20 instance
            # (2-vCPU box budget 240 s: timed out, dump-and-keep-plan fired, the pumps
            # silently never entered a plan). Explicit min_spacing_hours still wins.
            spec["water_min_spacing_hours"] = 0.0
        specs.append(spec)
    return specs


def build_water_heater_inputs(
    water_heaters_config: list[dict[str, Any]],
    global_wh_cfg: dict[str, Any] | None = None,
    water_heater_states: list[dict[str, Any]] | None = None,
) -> list[WaterHeaterInput]:
    """
    Build per-device WaterHeaterInput list from water_heaters[] config + state.

    Args:
        water_heaters_config: List of water heater config dicts from config.yaml
        global_wh_cfg: Global water_heating section (for enable_top_ups, spacing override)
        water_heater_states: Optional per-device state dicts.
            Each dict should have: id, heated_today_kwh (float), force_on_slots (list[int] | None)
            If None or empty, defaults are used.

    Returns:
        List of WaterHeaterInput objects for enabled heaters with power_kw > 0.
    """
    enabled_wh: list[dict[str, Any]] = [
        wh
        for wh in water_heaters_config
        if wh.get("enabled", True) and float(wh.get("power_kw", 0.0)) > 0
    ]

    # CONTROL-PAUSED devices leave the plan entirely, exactly like a disabled one.
    #
    # The executor has always skipped actuation for them, but the planner did not know,
    # so a paused tank was still scheduled — and planned water heat enters kepler's node
    # balance (kepler.py ~576). A device that cannot draw was reserving PV or grid import
    # in the plan's arithmetic: on a sunny day the solver could decline to charge the
    # battery because it expected the tank to soak the surplus, and export instead. Its
    # daily floor was booked every replan and never actuated, its plan-stability anchor
    # churned over slots nothing would ever run, and savings/loadshift counted energy
    # that never moved.
    #
    # The pause flag arrives fail-safe from get_initial_state: unreadable => NOT paused.
    # Keep it that way. Dropping a tank from the plan on a transient HA glitch would be
    # worse than the phantom load this removes.
    _paused_ids = {
        str(s.get("id"))
        for s in (water_heater_states or [])
        if s.get("id") and s.get("control_paused")
    }
    if _paused_ids:
        kept: list[dict[str, Any]] = []
        for wh in enabled_wh:
            hid = str(wh.get("id", ""))
            if hid in _paused_ids:
                via = next(
                    (
                        s.get("control_paused_via")
                        for s in (water_heater_states or [])
                        if s.get("id") == hid
                    ),
                    None,
                )
                logger.info(
                    "Water heater %s EXCLUDED from the plan — control-paused%s. Its daily "
                    "floor and any planned block are suspended while the pause stands; "
                    "the executor was already leaving it alone.",
                    hid,
                    f" via {via}" if via else "",
                )
                continue
            kept.append(wh)
        enabled_wh = kept

    if not enabled_wh:
        return []

    global_cfg = global_wh_cfg or {}
    enable_top_ups: bool = bool(global_cfg.get("enable_top_ups", True))

    # Build state lookup by heater ID
    state_by_id: dict[str, dict[str, Any]] = {}
    if water_heater_states:
        for s in water_heater_states:
            heater_id = s.get("id", "")
            if heater_id:
                state_by_id[heater_id] = s

    result: list[WaterHeaterInput] = []
    for wh in enabled_wh:
        heater_id: str = str(wh.get("id", ""))
        if not heater_id:
            continue

        # The config array uses 'water_min_spacing_hours' (with prefix) - handle both.
        # ABSENT and ZERO must not collapse: `or 5.0` turned an explicit "no spacing"
        # into five hours of forced separation. Found 2026-08-19 — the spa has been
        # configured 0 since it was set up and silently ran with 5 the whole time,
        # and a pump that wants continuous blocks would have hit the same wall.
        spacing_hours_raw: Any = wh.get("water_min_spacing_hours")
        if spacing_hours_raw is None:
            spacing_hours_raw = wh.get("min_spacing_hours")
        spacing_hours: float = 5.0 if spacing_hours_raw is None else float(spacing_hours_raw)

        # When top-ups disabled globally, disable per-device spacing too
        if not enable_top_ups:
            spacing_hours = 0.0

        state = state_by_id.get(heater_id, {})
        heated_today = float(state.get("heated_today_kwh", 0.0))
        force_on_slots: list[int] | None = state.get("force_on_slots")
        # Build #16: previous-plan anchor slots (already mapped to future_df indices
        # and price-gated in the pipeline). None/empty => no anchor for this heater.
        anchor_on_slots: list[int] | None = state.get("anchor_on_slots")

        min_kwh = float(wh.get("min_kwh_per_day", 0.0))

        # 2026-08-10 absorption cap (see WaterHeaterInput.absorb_cap_kwh_per_day).
        # cap = max(min_kwh, trailing_daily_absorption x margin), bounded by what the
        # tank could physically take in one day (full refill from cold + the day's
        # draw). Trailing absorption comes from slot_device_energy, i.e. MEASURED,
        # thermostat-limited intake — the honest estimate of draw + standing losses.
        # No trailing data => None => no cap (fail-open): a fresh install plans like
        # before until a week of measurements exists. Under-estimation is the safe
        # direction: the min_kwh floor still guarantees comfort, and the next replan
        # (~30 min) re-books via heated_today/absorbed_today when a surprise draw
        # empties a tank.
        absorbed_today = max(heated_today, float(state.get("absorbed_today_kwh", 0.0) or 0.0))
        absorb_cap: float | None = None
        # Owner-declared physical ceiling (kWh/day). The learned cap needs a week of
        # measurements and fails OPEN until then — fine for a tank that has always been
        # metered, dangerous for a newly added load: an uncapped 1.8 kW spa with a low
        # WTP gets booked into every cheap slot, and that phantom demand eats the
        # modeled surplus exactly like the 2026-08 fantomvatten incident. Declaring the
        # physics (spa: ~2 C/h => ~0.9 kWh per degree) bounds the plan from day one.
        # Used as the value while no trailing data exists, and as a hard upper bound on
        # the learned cap afterwards (the demand ratchet may still exceed it — measured
        # absorption IS reality and must never be capped below what already happened).
        cfg_cap_raw = wh.get("absorb_cap_kwh_per_day")
        cfg_cap: float | None = None
        if cfg_cap_raw is not None:
            try:
                cfg_cap = float(cfg_cap_raw)
                if cfg_cap <= 0.0:
                    cfg_cap = None
            except (TypeError, ValueError):
                logger.warning(
                    "water_heater %s: absorb_cap_kwh_per_day=%r not a number - ignoring",
                    heater_id,
                    cfg_cap_raw,
                )
        trailing_raw = state.get("absorbed_daily_avg_kwh")
        if trailing_raw is None and cfg_cap is not None:
            absorb_cap = max(cfg_cap, absorbed_today * _ABSORB_RATCHET_MARGIN)
        if trailing_raw is not None:
            trailing = max(0.0, float(trailing_raw))
            cap = max(min_kwh, trailing * _ABSORB_CAP_MARGIN)
            volume_l = float(wh.get("volume_litres", 0.0) or 0.0)
            if volume_l > 0:
                t_cold = float(wh.get("t_cold_c", 10.0) or 10.0)
                t_max = float(wh.get("t_max_c", 75.0) or 75.0)
                # 1.163 Wh per litre-kelvin (water specific heat).
                capacity_kwh = volume_l * max(0.0, t_max - t_cold) * 1.163 / 1000.0
                cap = min(cap, capacity_kwh + trailing)
            # DEMAND RATCHET — the fix for the big-draw-day lockout the hard-cap
            # design had: a draw never lowers measured absorption, refilling RAISES
            # it, so "wait for the next replan" pointed the wrong way. Instead the
            # tank's own measured intake is the demand probe: absorption above the
            # trailing average is EVIDENCE of an unusual day, and the cap grows with
            # it (x margin), re-opening profitable boost within the expanded cap.
            # Self-limiting: absorbed_today only grows while the tank actually takes
            # energy, and the hardware thermostat stops that the moment it is full.
            # Applied AFTER the physical bound — measured absorption IS physical
            # reality, and must never be capped below what already happened.
            if cfg_cap is not None:
                cap = min(cap, cfg_cap)
            cap = max(cap, absorbed_today * _ABSORB_RATCHET_MARGIN)
            absorb_cap = cap

        result.append(
            WaterHeaterInput(
                id=heater_id,
                power_kw=float(wh.get("power_kw", 3.0)),
                min_kwh_per_day=min_kwh,
                max_hours_between_heating=float(wh.get("max_hours_between_heating", 8.0)),
                min_spacing_hours=spacing_hours,
                force_on_slots=force_on_slots if force_on_slots else None,
                heated_today_kwh=heated_today,
                anchor_on_slots=anchor_on_slots if anchor_on_slots else None,
                absorb_cap_kwh_per_day=absorb_cap,
                absorbed_today_kwh=absorbed_today,
                absorbed_bucket_date=state.get("absorbed_bucket_date"),
                phases=normalize_phase_map(wh.get("phase_map"), heater_id),
            )
        )

    return result


def ev_state_for_solver(ha_state: dict[str, Any], charger_id: str, deadline: Any) -> dict[str, Any]:
    """Build the per-charger state dict the solver consumes from a live HA state.

    Carries through ``at_home`` (the home-zone gate set by ``get_initial_state``) so a
    car that is away is excluded by ``build_ev_charger_inputs``. Dropping it here is
    exactly the bug that let an away EV get scheduled — keep this the single place that
    constructs the solver state so the gate cannot be silently bypassed.
    """
    return {
        "id": charger_id,
        "soc_percent": ha_state.get("soc_percent", 0.0),
        "plugged_in": ha_state.get("plugged_in", False),
        "at_home": ha_state.get("at_home", True),
        "charging_now": bool(ha_state.get("charging_now", False)),
        "deadline": deadline,
    }


def build_ev_charger_inputs(
    ev_chargers_config: list[dict[str, Any]],
    ev_charger_states: list[dict[str, Any]] | None = None,
    load_priority_cfg: dict[str, Any] | None = None,
    departure_target_cfg: dict[str, Any] | None = None,
    fallback_phase_maps: dict[str, Any] | None = None,
) -> list[EVChargerInput]:
    """
    Build per-device EVChargerInput list from ev_chargers[] config + HA state.

    Args:
        ev_chargers_config: List of ev_charger config dicts from config.yaml
        ev_charger_states: Optional list of per-device HA state dicts.
            Each dict should have: id, soc_percent, plugged_in, deadline (optional)
            If None or empty, HA state defaults are used (0% SoC, not plugged in).
        load_priority_cfg: Optional ``load_priority`` config block. When enabled and a
            charger sets ``wtp_tier``, every incentive bucket's per-kWh value is sourced
            from that tier's ``base_wtp_sek_per_kwh`` — folding EV charging onto the same
            unified WTP scale as deferrable/water loads while preserving the SoC-bucket
            capacity structure. Off (or no ``wtp_tier``) => legacy per-bucket penalty_sek.
        departure_target_cfg: Optional ``ev_departure_target`` block. When enabled, a
            charger with both a deadline (its recurring ``departure_time``) and a
            ``departure_soc`` gets a soft "energy by departure" target priced at
            ``shortfall_penalty_sek_per_kwh``. Off (default) => no target.
        fallback_phase_maps: Optional ``{charger_id: phase_map}`` used when a charger
            has no ``phase_map`` of its own (the ev_surplus servo's per-charger map).

    Returns:
        List of EVChargerInput objects for enabled chargers.
        Chargers not plugged in are still included (solver skips them internally).
    """
    # Resolve tier -> per-kWh WTP once (empty unless the priority layer is enabled).
    ev_tier_wtp: dict[str, float] = {}
    lp_cfg = _mapping(load_priority_cfg, "load_priority")
    if bool(lp_cfg.get("enabled", False)):
        for tier_id, tier in _mapping(lp_cfg.get("tiers"), "load_priority.tiers").items():
            try:
                ev_tier_wtp[str(tier_id)] = float(
                    cast("dict[str, Any]", tier or {}).get("base_wtp_sek_per_kwh", 0.0)
                )
            except (TypeError, ValueError, AttributeError) as exc:
                logger.warning(
                    "load_priority: tier %s is malformed (%s) - ignoring for EVs", tier_id, exc
                )

    dep_cfg: dict[str, Any] = departure_target_cfg or {}
    dep_penalty = float(dep_cfg.get("shortfall_penalty_sek_per_kwh", 0.0) or 0.0)
    dep_enabled = bool(dep_cfg.get("enabled", False)) and dep_penalty > 0.0

    enabled_ev: list[dict[str, Any]] = [ev for ev in ev_chargers_config if ev.get("enabled", True)]

    # Filter out chargers registered as disabled (missing/zero max_power_kw)
    enabled_ev = [ev for ev in enabled_ev if not ev.get("disabled_reason")]

    # Build state lookup by charger ID
    state_by_id: dict[str, dict[str, Any]] = {}
    if ev_charger_states:
        for s in ev_charger_states:
            charger_id = s.get("id", "")
            if charger_id:
                state_by_id[charger_id] = s

    result: list[EVChargerInput] = []
    for ev in enabled_ev:
        charger_id: str = ev.get("id", "")
        if not charger_id:
            continue

        state = state_by_id.get(charger_id, {})

        soc_percent = float(state.get("soc_percent", 0.0))
        plugged_in = bool(state.get("plugged_in", False))
        # Home-zone gate (EV presence): when the car is away, exclude it from the plan
        # entirely so charging the car reports via its API at another location never
        # becomes a phantom load the MILP schedules around. Default True keeps existing
        # setups (no home_entity configured) unchanged.
        if not bool(state.get("at_home", True)):
            plugged_in = False
        deadline = state.get("deadline")  # datetime | None

        # Build incentive buckets from penalty_levels config. `or []` (not a .get default):
        # the key may be PRESENT with None — user YAML `penalty_levels:` parses to None, and
        # the vacation strip passes an explicit empty — and .get's default only applies when
        # the key is absent entirely.
        penalty_levels: list[dict[str, Any]] = ev.get("penalty_levels") or []
        buckets: list[IncentiveBucket] = [
            IncentiveBucket(
                threshold_soc=float(p.get("max_soc", 100.0)),
                value_sek=float(p.get("penalty_sek", 0.0)),
            )
            for p in penalty_levels
            if "max_soc" in p or "penalty_sek" in p
        ]

        # Load-priority WTP fold: a charger that opts into a tier has its bucket values
        # (the per-kWh charging incentive) sourced from the tier, replacing the raw
        # penalty_sek. The SoC thresholds — and thus the capacity cap — are unchanged.
        tier_id = ev.get("wtp_tier")
        if tier_id and ev_tier_wtp:
            if tier_id in ev_tier_wtp and buckets:
                wtp = ev_tier_wtp[tier_id]
                buckets = [
                    IncentiveBucket(threshold_soc=b.threshold_soc, value_sek=wtp) for b in buckets
                ]
            elif tier_id not in ev_tier_wtp:
                logger.warning(
                    "ev_charger %s references unknown wtp_tier %r - ignoring", charger_id, tier_id
                )

        departure_targets: list[EVDepartureTarget] = []
        departure_soc = ev.get("departure_soc")
        if dep_enabled and deadline is not None and departure_soc is not None:
            departure_targets.append(
                EVDepartureTarget(
                    deadline=deadline,
                    target_soc_percent=float(departure_soc),
                    shortfall_penalty_sek_per_kwh=dep_penalty,
                )
            )

        result.append(
            EVChargerInput(
                id=charger_id,
                max_power_kw=float(ev.get("max_power_kw") or 0.0),
                battery_capacity_kwh=float(ev.get("battery_capacity_kwh", 0.0)),
                current_soc_percent=soc_percent,
                plugged_in=plugged_in,
                deadline=deadline,
                incentive_buckets=buckets,
                charge_efficiency=float(ev.get("charge_efficiency", 1.0) or 1.0),
                departure_targets=departure_targets,
                charging_now=bool(state.get("charging_now", False)),
                phases=normalize_phase_map(
                    ev.get("phase_map") or (fallback_phase_maps or {}).get(charger_id),
                    charger_id,
                ),
            )
        )

    return result


def planner_to_kepler_input(
    df: pd.DataFrame,
    initial_soc_kwh: float,
    max_dc_input_kw: float | None = None,
) -> KeplerInput:
    """
    Convert Planner DataFrame to KeplerInput.
    Expects DataFrame index to be timestamps (start_time).

    Args:
        df: DataFrame with forecast data
        initial_soc_kwh: Initial battery state of charge in kWh
        max_dc_input_kw: Maximum DC power from PV strings (clips PV forecast)
    """
    slots: list[KeplerInputSlot] = []

    # Ensure required columns exist
    required_cols = ["load_forecast_kwh", "pv_forecast_kwh", "import_price_sek_kwh"]
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0.0

    if "export_price_sek_kwh" not in df.columns:
        df["export_price_sek_kwh"] = df["import_price_sek_kwh"]

    for idx, row in df.iterrows():
        start_time: datetime = idx  # type: ignore[assignment]
        if "end_time" in df.columns:
            end_time: datetime = row["end_time"]  # type: ignore[assignment]
        else:
            end_time = start_time + pd.Timedelta(minutes=15)

        # Prefer adjusted forecasts if available (already represents Base Load)
        load = float(row.get("adjusted_load_kwh", row.get("load_forecast_kwh", 0.0)))
        pv = float(row.get("adjusted_pv_kwh", row.get("pv_forecast_kwh", 0.0)))

        # PV DC clipping: limit PV to max DC input capacity
        if max_dc_input_kw is not None:
            slot_hours = (end_time - start_time).total_seconds() / 3600.0
            max_pv_kwh = max_dc_input_kw * slot_hours
            if pv > max_pv_kwh:
                original_pv = pv
                pv = max_pv_kwh
                logger.debug(
                    f"PV clipped from {original_pv:.3f} to {pv:.3f} kWh at {start_time} "
                    f"(max_dc={max_dc_input_kw}kW)"
                )

        slots.append(
            KeplerInputSlot(
                start_time=start_time,
                end_time=end_time,
                load_kwh=load,
                pv_kwh=pv,
                import_price_sek_kwh=float(row["import_price_sek_kwh"]),
                export_price_sek_kwh=float(row["export_price_sek_kwh"]),
            )
        )

    return KeplerInput(slots=slots, initial_soc_kwh=initial_soc_kwh)  # type: ignore[arg-type]


def first_slot_remaining_h(slot_start: datetime, slot_end: datetime, now: datetime) -> float:
    """Hours left in the slot [slot_start, slot_end) at ``now`` (aware instants).

    Clamped to [0, slot length]: ``now`` before the slot (a boundary plan) gives
    the full slot, ``now`` past its end gives 0 (the solver floors it).
    """
    slot_h = max(0.0, (slot_end - slot_start).total_seconds() / 3600.0)
    left = (slot_end - now).total_seconds() / 3600.0
    return max(0.0, min(slot_h, left))


def scale_first_slot_to_remaining(kepler_input: KeplerInput) -> KeplerInput:
    """Scale the in-progress slot's forecast energy to the time left in it.

    The forecast load and PV of slot 0 are full-slot energies; the solver plans
    that slot over ``first_slot_remaining_h`` only, so the energy still to come
    in it is the remaining share (upstream ccb47c07). Uses the SAME clamped
    duration as the solver (planned_slot_hours) so balance and limits agree.
    Replaces slot 0 with a scaled copy — the original object may be shared with
    the fine-grid list the coarse tail expands onto. A boundary plan (or None)
    is returned unchanged.
    """
    remaining_h = kepler_input.first_slot_remaining_h
    if remaining_h is None or not kepler_input.slots:
        return kepler_input
    first = kepler_input.slots[0]
    slot_h = (first.end_time - first.start_time).total_seconds() / 3600.0
    planned_h = planned_slot_hours([first], remaining_h)[0]
    if slot_h <= 0 or planned_h >= slot_h:
        return kepler_input
    share = planned_h / slot_h
    slots = list(kepler_input.slots)
    slots[0] = replace(first, load_kwh=first.load_kwh * share, pv_kwh=first.pv_kwh * share)
    return replace(kepler_input, slots=slots)


def _comfort_level_to_penalty(
    comfort_level: int, daily_kwh: float = 0.0, heater_power_kw: float = 0.0
) -> dict[str, float]:
    """Map comfort level (1-5) to penalty configuration and dynamic window size.

    Level 1: Economy - comfort is nice-to-have, large windows for bulk heating
    Level 5: Maximum - almost hard constraint, small windows for frequent heating

    Args:
        comfort_level: 1-5 comfort level
        daily_kwh: Daily water heating requirement
        heater_power_kw: Water heater power rating
    """
    # Comfort multipliers for window sizing
    COMFORT_MULTIPLIERS = {
        1: 1.5,  # Economy: Larger windows = bulk heating in cheapest period
        2: 1.0,  # Balanced: Moderate windows
        3: 0.8,  # Neutral: Slight spacing preference
        4: 0.5,  # Priority: More frequent heating
        5: 0.25,  # Maximum: Very frequent = stable temperature
    }

    # Calculate dynamic window size
    if daily_kwh > 0 and heater_power_kw > 0:
        min_heating_hours = daily_kwh / heater_power_kw
        multiplier = COMFORT_MULTIPLIERS.get(comfort_level, 0.8)
        max_block_hours = min_heating_hours * multiplier
    else:
        # Fallback to current behavior if parameters missing
        max_block_hours = 2.0

    # Penalty parameters explained:
    # - water_reliability_penalty_sek: Applied ONCE PER DAY when daily minimum (min_kwh_per_day) is not met.
    #   Higher values = stricter enforcement of daily heating requirement.
    #   Example: 300 SEK = 300 SEK total penalty if day fails to meet minimum.
    # - water_block_start_penalty_sek: Applied ONCE PER HEATING BLOCK when a new heating session starts.
    #   Higher values = preference for fewer, longer blocks vs many short blocks.
    #   Example: 1.5 SEK = 1.5 SEK penalty for each heating block created.
    # - water_block_penalty_sek: Applied PER SLOT when heating block exceeds max_block_hours.
    #   Higher values = stricter enforcement of window size limits.
    #   Example: 10 SEK = 10 SEK penalty for each 15-minute slot that overshoots the window.
    # - max_block_hours: Maximum duration for a single heating block (calculated dynamically).
    #   Smaller values = more frequent heating = more stable temperature.

    COMFORT_MAP = {
        # Level: {reliability, block_start, block, max_block_hours}
        1: {
            "water_reliability_penalty_sek": 2.0,
            "water_block_start_penalty_sek": 1.5,
            "water_block_penalty_sek": 0.5,
            "max_block_hours": max_block_hours,
        },  # Economy
        2: {
            "water_reliability_penalty_sek": 7.0,
            "water_block_start_penalty_sek": 2.25,
            "water_block_penalty_sek": 1.0,
            "max_block_hours": max_block_hours,
        },  # Balanced
        3: {
            "water_reliability_penalty_sek": 15.0,
            "water_block_start_penalty_sek": 3.0,
            "water_block_penalty_sek": 2.0,
            "max_block_hours": max_block_hours,
        },  # Neutral
        4: {
            "water_reliability_penalty_sek": 30.0,
            "water_block_start_penalty_sek": 4.5,
            "water_block_penalty_sek": 5.0,
            "max_block_hours": max_block_hours,
        },  # Priority
        5: {
            "water_reliability_penalty_sek": 300.0,
            "water_block_start_penalty_sek": 1.0,
            "water_block_penalty_sek": 10.0,
            "max_block_hours": max_block_hours,
        },  # Maximum
    }
    # Default to Level 3 (Neutral) if invalid
    params = COMFORT_MAP.get(comfort_level, COMFORT_MAP[3]).copy()
    # Explicitly disable legacy gap penalty
    params["water_comfort_penalty_sek"] = 0.0
    return params


def _apply_bulk_mode_override(params: dict[str, float]) -> dict[str, float]:
    """Apply bulk heating mode override - forces single block behavior.

    Overrides ONLY block-related parameters while preserving reliability penalties.
    This allows users to request bulk heating (single block) while maintaining
    their chosen reliability level (e.g., Level 5 + bulk mode = strict reliability
    but consolidated heating).

    Args:
        params: Penalty parameters from comfort level

    Returns:
        Modified parameters with bulk mode overrides
    """
    params["max_block_hours"] = 24.0  # Allow entire day as one block
    params["water_block_penalty_sek"] = 0.0  # No penalty for long blocks
    # Keep water_reliability_penalty_sek and water_block_start_penalty_sek unchanged
    return params


def _slot_minutes(slots: list[Any] | None, default: float = 15.0) -> float:
    """Infer slot length in minutes from the first slot, falling back to default."""
    if slots and len(slots) >= 1:
        s = slots[0]
        try:
            return (s.end_time - s.start_time).total_seconds() / 60.0
        except (AttributeError, TypeError):
            pass
    return default


def _resolve_deadline_slot(
    load_cfg: dict[str, Any],
    slots: list[Any] | None,
    slot_minutes: float,
) -> tuple[int | None, bool]:
    """Resolve (deadline_slot, hard) from a load's deadline config.

    - ``hard_deadline``: finish by the next occurrence of an "HH:MM" clock time.
    - ``cheapest_within_hours``: soft finish-by a number of hours from now.
    Returns (None, False) when no deadline applies (run any time in horizon).
    """
    mode = str(load_cfg.get("deadline_mode", "cheapest_within_hours"))
    if mode == "hard_deadline" and slots:
        hhmm = load_cfg.get("hard_deadline")
        target = _next_clock_time(slots, hhmm)
        if target is None:
            return None, True
        # Last slot that ends at/before the deadline.
        idx = None
        for i, s in enumerate(slots):
            if getattr(s, "end_time", None) is not None and s.end_time <= target:
                idx = i
        return (idx if idx is not None else None), True
    # Soft "cheapest within X hours".
    window_h = float(load_cfg.get("window_hours", 12.0))
    n = max(1, round(window_h * 60.0 / slot_minutes))
    horizon = len(slots) if slots else n
    return min(horizon - 1, n - 1), False


def _next_clock_time(slots: list[Any], hhmm: Any) -> datetime | None:
    """Next datetime matching "HH:MM" at/after the first slot start."""
    if not slots or not hhmm:
        return None
    try:
        hour, minute = (int(x) for x in str(hhmm).split(":"))
    except (ValueError, AttributeError):
        return None
    base = getattr(slots[0], "start_time", None)
    if base is None:
        return None
    target = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target < base:
        target = target + timedelta(days=1)
    return target


def build_deferrable_load_inputs(
    loads_config: list[dict[str, Any]],
    deferrable_load_states: list[dict[str, Any]] | None,
    slots: list[Any] | None,
    learned_phases: dict[str, str] | None = None,
) -> list[DeferrableLoadInput]:
    """Build DeferrableLoadInput list for loads with a *pending* run.

    A run is scheduled only when its state dict has ``pending=True`` (the HA
    bridge sets this when a cycle is queued/started). Duration and energy come
    from learned values in the state dict when present, otherwise the config
    seed. Loads without a pending run are omitted (no scheduling).

    Args:
        loads_config: ``deferrable_loads`` list from config.yaml.
        deferrable_load_states: per-load HA state dicts
            (``id``, ``pending``, optional ``duration_min``/``energy_kwh``/
            ``earliest_offset_min``).
        slots: KeplerInputSlot list (for slot length and deadline resolution).
    """
    slot_min = _slot_minutes(slots)
    state_by_id: dict[str, dict[str, Any]] = {
        str(s.get("id", "")): s for s in (deferrable_load_states or []) if s.get("id")
    }
    learned = learned_phases or {}
    out: list[DeferrableLoadInput] = []
    for cfg in loads_config:
        if not cfg.get("enabled", True):
            continue
        lid = str(cfg.get("id", ""))
        if not lid:
            continue
        state = state_by_id.get(lid)
        if not state or not state.get("pending", False):
            continue  # only schedule a run that is actually queued

        duration_min = float(state.get("duration_min", cfg.get("duration_min", 120.0)))
        energy_kwh = float(state.get("energy_kwh", cfg.get("energy_kwh", 1.0)))
        duration_slots = max(1, math.ceil(duration_min / slot_min))
        earliest_offset_min = float(state.get("earliest_offset_min", 0.0))
        earliest_slot = max(0, int(earliest_offset_min / slot_min))
        deadline_slot, hard = _resolve_deadline_slot(cfg, slots, slot_min)

        out.append(
            DeferrableLoadInput(
                id=lid,
                energy_kwh=energy_kwh,
                duration_slots=duration_slots,
                earliest_start_slot=earliest_slot,
                deadline_slot=deadline_slot,
                deadline_hard=hard,
                # Explicit config phase wins; otherwise fall back to the learned
                # device->phase mapping (Phase 3 control) so the deferrable phase
                # penalty balances real single-phase appliances without manual wiring.
                phase=cfg.get("phase") or learned.get(lid),
            )
        )
    return out


def build_load_priorities(
    planner_config: dict[str, Any],
) -> tuple[bool, dict[str, LoadPriority]]:
    """Parse the ``load_priority`` config block into resolved per-load WTP params.

    Schema (config.default.yaml)::

        load_priority:
          enabled: false
          rank_step_sek_per_kwh: 0.001   # intra-tier tiebreak granularity
          tiers:
            important: { base_wtp_sek_per_kwh: 3.0, urgency_wtp_sek_per_kwh: 5.0 }
            comfort:   { base_wtp_sek_per_kwh: 0.4, urgency_wtp_sek_per_kwh: 0.6 }
          loads:
            spa: { tier: comfort, rank: 0 }   # optional per-load base/urgency overrides

    Returns ``(enabled, {load_id: LoadPriority})``. When disabled or malformed the
    map is empty, so the solver applies no WTP term and behaviour is unchanged. A
    load that references an unknown tier is skipped (logged), never raising — a bad
    yaml can therefore never harden into a behaviour-changed or infeasible solve.
    """
    cfg = _mapping(planner_config.get("load_priority"), "load_priority")
    if not bool(cfg.get("enabled", False)):
        return False, {}

    tiers_cfg = _mapping(cfg.get("tiers"), "load_priority.tiers")
    loads_cfg = _mapping(cfg.get("loads"), "load_priority.loads")
    try:
        rank_step = float(cfg.get("rank_step_sek_per_kwh", 0.001))
    except (TypeError, ValueError):
        logger.warning("load_priority: rank_step_sek_per_kwh is not a number - using 0.001")
        rank_step = 0.001
    # Stable tier ordering (0 = first declared = most important) for metadata.
    tier_rank_by_id = {name: i for i, name in enumerate(tiers_cfg.keys())}

    priorities: dict[str, LoadPriority] = {}
    for load_id, raw in loads_cfg.items():
        try:
            priority = _parse_load_priority(load_id, raw, tiers_cfg, tier_rank_by_id, rank_step)
        except (TypeError, ValueError, AttributeError) as exc:
            logger.warning("load_priority: load %s is malformed (%s) - skipping", load_id, exc)
            continue
        if priority is not None:
            priorities[str(load_id)] = priority
    return True, priorities


def _mapping(raw: Any, name: str) -> dict[Any, Any]:
    """``raw`` as a dict; anything else is ignored, with a warning unless it is empty."""
    if isinstance(raw, dict):
        return cast("dict[Any, Any]", raw)
    if raw:
        logger.warning("%s is not a mapping - ignoring it", name)
    return {}


def _parse_load_priority(
    load_id: Any,
    raw: Any,
    tiers_cfg: dict[Any, Any],
    tier_rank_by_id: dict[Any, int],
    rank_step: float,
) -> LoadPriority | None:
    """One ``load_priority.loads`` entry, or None when it is skipped. Raises on bad values."""
    spec: dict[str, Any] = raw or {}
    tier_id = spec.get("tier")
    if tier_id is not None and tier_id not in tiers_cfg:
        logger.warning(
            "load_priority: load %s references unknown tier %r - skipping",
            load_id,
            tier_id,
        )
        return None
    tier: dict[str, Any] = tiers_cfg.get(tier_id, {}) or {}
    base = float(spec.get("base_wtp_sek_per_kwh", tier.get("base_wtp_sek_per_kwh", 0.0)))
    urgency = float(
        spec.get("urgency_wtp_sek_per_kwh", tier.get("urgency_wtp_sek_per_kwh", 0.0))
    )
    rank = int(spec.get("rank", 0))
    # Optional dynamic cap (percentile of the rolling 24 h import prices). Accept it
    # from the per-load spec or the tier default; clamp to (0, 100]; None => static.
    pct_raw = cast(
        "float | int | str | None",
        spec.get("wtp_percentile", tier.get("wtp_percentile")),
    )
    dynamic_percentile: float | None = None
    if pct_raw is not None:
        try:
            p = float(pct_raw)
            if 0.0 < p <= 100.0:
                dynamic_percentile = p
            else:
                logger.warning(
                    "load_priority: load %s wtp_percentile=%r out of (0,100] - ignoring",
                    load_id,
                    pct_raw,
                )
        except (TypeError, ValueError):
            logger.warning(
                "load_priority: load %s wtp_percentile=%r not a number - ignoring",
                load_id,
                pct_raw,
            )
    # With no WTP at all the load would be worth 0 to the solver, and a prioritised
    # heater has no daily-minimum floor to fall back on: it would never heat.
    wtp_keys = ("base_wtp_sek_per_kwh", "urgency_wtp_sek_per_kwh")
    if dynamic_percentile is None and not any(k in spec or k in tier for k in wtp_keys):
        logger.warning(
            "load_priority: load %s has no tier, WTP or wtp_percentile - skipping", load_id
        )
        return None
    return LoadPriority(
        tier_rank=tier_rank_by_id.get(tier_id, 0),
        base_wtp_sek_per_kwh=base,
        urgency_wtp_sek_per_kwh=urgency,
        # Lower rank => slightly higher WTP => preferred in intra-tier ties.
        rank_epsilon_sek_per_kwh=-rank * rank_step,
        dynamic_percentile=dynamic_percentile,
        dynamic_window_hours=_wtp_window_hours(spec, tier, load_id),
        may_skip_day=bool(spec.get("may_skip_day", tier.get("may_skip_day", False))),
    )


def _wtp_window_hours(spec: dict[str, Any], tier: dict[str, Any], load_id: str) -> float | None:
    """Per-load override for the dynamic-WTP window length, in hours."""
    raw: Any = spec.get("wtp_window_hours", tier.get("wtp_window_hours"))
    if raw is None:
        return None
    try:
        hours = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "load_priority: load %s wtp_window_hours=%r not a number - ignoring",
            load_id,
            raw,
        )
        return None
    if hours <= 0:
        logger.warning(
            "load_priority: load %s wtp_window_hours=%r must be > 0 - ignoring",
            load_id,
            raw,
        )
        return None
    return hours


def dynamic_wtp_from_prices(
    import_prices: list[float], percentile: float, window_slots: int
) -> float | None:
    """Return the ``percentile``-th percentile of the first ``window_slots`` import prices.

    Used as a load's effective base_wtp (price cap): it permits heating in the cheapest
    ``percentile``% of the rolling window and refuses the rest. Because a water heater's
    daily need is only a few slots — far fewer than that band — the load always has cheap
    slots available (it never starves, even on a uniformly-expensive day), while still
    refusing the window's most expensive hours. Linear-interpolated percentile (numpy
    "type 7"). Returns None for an empty window.
    """
    window = sorted(import_prices[: max(0, window_slots)])
    if not window:
        return None
    if len(window) == 1:
        return window[0]
    rank = (max(0.0, min(100.0, percentile)) / 100.0) * (len(window) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(window) - 1)
    frac = rank - lo
    return window[lo] * (1.0 - frac) + window[hi] * frac


def _excess_pv_cfg(planner_config: dict[str, Any]) -> dict[str, Any]:
    """Return the ``executor.excess_pv`` config dict (cast for typing)."""
    executor_cfg = cast("dict[str, Any]", planner_config.get("executor", {}) or {})
    return cast("dict[str, Any]", executor_cfg.get("excess_pv", {}) or {})


def _excess_pv_custom_cfg(planner_config: dict[str, Any]) -> dict[str, Any]:
    """Return the ``executor.excess_pv.custom_entity`` config dict (cast for typing)."""
    return cast("dict[str, Any]", _excess_pv_cfg(planner_config).get("custom_entity", {}) or {})


def _excess_pv_sinks(planner_config: dict[str, Any]) -> list[ExcessPVSinkSpec]:
    """Resolve the ordered excess-PV sink ladder for the solver.

    Uses the SAME normalizer as the executor config loader (dual-read with lossless
    synthesis from the legacy custom_entity block), so planner and executor always
    agree on the ladder — including on a live config that still runs the single
    custom_entity slot.
    """
    from executor.config import normalize_excess_pv_sinks

    return [
        ExcessPVSinkSpec(
            id=str(d["id"]),
            power_kw=float(d["power_kw"]),
            price_ceiling_sek_per_kwh=cast("float | None", d["price_ceiling_sek_per_kwh"]),
            enabled=bool(d["enabled"]),
        )
        for d in normalize_excess_pv_sinks(_excess_pv_cfg(planner_config))
    ]


def _excess_pv_price_ceiling(planner_config: dict[str, Any]) -> float | None:
    """Resolve the optional export-price ceiling for the custom-entity excess-PV sink.

    Read from ``executor.excess_pv.custom_entity.price_ceiling_sek_per_kwh``. Absent,
    null, or unparseable => None (no price gate, legacy behaviour). When present, the
    sink may only activate in slots whose export price is at or below the ceiling — the
    "low or minus price" trigger for soaking surplus locally (e.g. villavagn AC cooling)
    instead of exporting it for next to nothing.
    """
    raw: Any = _excess_pv_custom_cfg(planner_config).get("price_ceiling_sek_per_kwh", None)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        logger.warning("excess_pv price_ceiling_sek_per_kwh=%r not a number - ignoring", raw)
        return None


def parse_pv_charge_efficiency(raw: Any) -> float | None:
    """``battery.pv_charge_efficiency`` -> a number in (0, 1], or None (feature off).

    Unset/null is the normal case (legacy single-efficiency model). Anything else
    that is not a finite number in (0, 1] — 0, > 1, NaN, a non-numeric string, a bool — is a
    config mistake: warn and fall back to None rather than plan with a nonsense
    efficiency (a value > 1 would let the solver create energy from PV).
    """
    if raw is None:
        return None
    # Same coercion as charge_efficiency (float(), so numeric strings from a UI
    # save work); bools are rejected explicitly (float(True) == 1.0).
    value: float | None = None
    if not isinstance(raw, bool):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = None
    if value is None:
        logger.warning(
            "battery.pv_charge_efficiency=%r is not a number; ignoring it "
            "(DC PV charging uses charge_efficiency)",
            raw,
        )
        return None
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        logger.warning(
            "battery.pv_charge_efficiency=%r outside (0, 1]; ignoring it "
            "(DC PV charging uses charge_efficiency)",
            raw,
        )
        return None
    return value


_COUNT_SETTING_MAX = 500


def _non_negative_int(raw: Any) -> int:
    """Count-style config value -> int >= 0; unset, bool or garbage means 0 (off)."""
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        # OverflowError: int(float("inf")). Capped so a typo cannot fill the data volume.
        return min(_COUNT_SETTING_MAX, max(0, int(float(raw))))
    except (TypeError, ValueError, OverflowError):
        return 0


def config_to_kepler_config(
    planner_config: dict[str, Any],
    overrides: dict[str, Any] | None = None,
    slots: list[Any] | None = None,
    water_heater_states: list[dict[str, Any]] | None = None,
    ev_charger_states: list[dict[str, Any]] | None = None,
    deferrable_load_states: list[dict[str, Any]] | None = None,
    peak_power_baseline_kw: float | None = None,
    peak_hour_elapsed_import_kwh: float | None = None,
) -> KeplerConfig:
    """
    Convert the main config dictionary to KeplerConfig.

    Args:
        planner_config: Main configuration dictionary
        overrides: Optional runtime overrides
        slots: Optional list of KeplerInputSlot (Legacy argument, currently unused)
        peak_power_baseline_kw: Live month-to-date peak import (kW) resolved from HA
            by the pipeline; None => fall back to the grid.peak_power_baseline_kw literal.
    """
    system = planner_config.get("system", {})
    battery = system.get("battery", planner_config.get("battery", {}))

    kepler_overrides: dict[str, Any] = {}
    if overrides and "kepler" in overrides:
        kepler_overrides = overrides["kepler"]

    def get_val(key: str, default: float) -> float:
        # Check runtime overrides first, then config file, then default
        # Check kepler_overrides (legacy support)
        if key in kepler_overrides:
            return float(kepler_overrides[key])

        val = planner_config.get(key)
        # Check overrides (standard)
        if overrides and key in overrides:
            val = overrides[key]
        return float(val) if val is not None else default

    # ARC15: Detect config format and load water heating settings
    config_version = _get_config_version(planner_config)
    water_heaters_cfg = planner_config.get("water_heaters", [])
    ev_chargers: list[dict[str, Any]] = planner_config.get("ev_chargers") or []
    global_wh = planner_config.get("water_heating", {})

    # Build per-device WaterHeaterInput list
    if config_version >= 2 and water_heaters_cfg:
        water_inputs = build_water_heater_inputs(water_heaters_cfg, global_wh, water_heater_states)
    else:
        # Legacy format: no per-device support
        water_inputs = []

    # Cyclic loads (pool pump, filter) are NOT solver devices any more. They rode the
    # water primitive for two days (see cyclic_loads_as_heater_specs, kept for its
    # config-shape mapping) and timed the 2-vCPU box out twice: ~30 hourly binaries
    # per pump plus rolling max-gap windows, for loads worth a few kronor a day. They
    # are now pre-scheduled greedily in the pipeline (planner/cyclic_preschedule.py)
    # and enter the solver as FIXED base load — zero new variables.

    # For global comfort settings, use the water_heating section
    wh_cfg = global_wh

    # ARC15: Load EV charging settings (per-device)
    if config_version >= 2 and ev_chargers:
        ev_inputs = build_ev_charger_inputs(
            ev_chargers,
            ev_charger_states,
            load_priority_cfg=planner_config.get("load_priority"),
            fallback_phase_maps=ev_surplus_phase_maps(planner_config),
        )
    else:
        ev_inputs = []

    capacity = float(battery.get("capacity_kwh", 13.5))
    charge_eff = float(battery.get("charge_efficiency", 0.95))
    discharge_eff = float(battery.get("discharge_efficiency", 0.95))

    # Dynamic Power Limits (Rev F17)
    # Hardware limits (Amps or Watts) drive the Optimizer limits (kW)
    inverter_cfg = planner_config.get("executor", {}).get("inverter", {})
    control_unit = inverter_cfg.get("control_unit", "A")

    if control_unit == "W":
        max_charge_kw = float(battery.get("max_charge_w", 0.0)) / 1000.0
        max_discharge_kw = float(battery.get("max_discharge_w", 0.0)) / 1000.0
    else:
        # Amps mode - use nominal voltage for planning
        voltage = float(battery.get("nominal_voltage_v", battery.get("system_voltage_v", 48.0)))
        max_charge_kw = (float(battery.get("max_charge_a", 0.0)) * voltage) / 1000.0
        max_discharge_kw = (float(battery.get("max_discharge_a", 0.0)) * voltage) / 1000.0

    # Multi-inverter: fraction of total PV on the BATTERY (hybrid) inverter. The
    # max_inverter_ac_kw discharge headroom should only reserve room for THAT inverter's own
    # PV — PV on a separate AC-coupled inverter (e.g. Fronius) doesn't use the hybrid AC bus.
    # None unless at least one solar_arrays entry is tagged on_battery_inverter: true
    # (legacy single-inverter behaviour: all PV treated as on the hybrid inverter).
    hybrid_pv_fraction: float | None = None
    _arrays = cast("list[dict[str, Any]]", system.get("solar_arrays", []) or [])
    if any(a.get("on_battery_inverter") for a in _arrays):
        _total_kwp = sum(float(a.get("kwp", 0.0) or 0.0) for a in _arrays)
        _hybrid_kwp = sum(
            float(a.get("kwp", 0.0) or 0.0) for a in _arrays if a.get("on_battery_inverter")
        )
        if _total_kwp > 0.0:
            hybrid_pv_fraction = _hybrid_kwp / _total_kwp

    pv_charge_eff = parse_pv_charge_efficiency(battery.get("pv_charge_efficiency"))
    if pv_charge_eff is not None and pv_charge_eff < charge_eff:
        # Legal but physically odd (DC->DC skips a conversion stage). The split is an
        # optional path for the solver, so it can still store PV at charge_efficiency.
        logger.warning(
            "battery.pv_charge_efficiency=%.3f is below charge_efficiency=%.3f; "
            "DC PV charging is normally the MORE efficient path",
            pv_charge_eff,
            charge_eff,
        )

    # Top-level grid section: soft import cap (opt-in via enforce_import_limit so the
    # long-shipped import_limit_kw default doesn't suddenly activate for existing
    # configs) + effekttariff peak-demand-charge settings.
    _grid_cfg = cast("dict[str, Any]", planner_config.get("grid", {}) or {})
    _import_limit_raw = _grid_cfg.get("import_limit_kw")
    grid_import_limit_kw: float | None = (
        float(_import_limit_raw)
        if bool(_grid_cfg.get("enforce_import_limit", False))
        and _import_limit_raw is not None
        and _import_limit_raw != ""
        else None
    )
    resolved_peak_baseline_kw: float = (
        float(peak_power_baseline_kw)
        if peak_power_baseline_kw is not None
        else float(_grid_cfg.get("peak_power_baseline_kw", 0.0) or 0.0)
    )

    kepler_cfg = KeplerConfig(
        capacity_kwh=capacity,
        min_soc_percent=float(battery.get("min_soc_percent", 10.0)),
        max_soc_percent=float(battery.get("max_soc_percent", 100.0)),
        max_charge_power_kw=max_charge_kw,
        max_discharge_power_kw=max_discharge_kw,
        charge_efficiency=charge_eff,
        discharge_efficiency=discharge_eff,
        # Both knobs are FLOORS, so the higher configured value wins (upstream
        # 8fcfd4cf). battery_cycle_cost_kwh used to take precedence outright, so a
        # lower cycle cost silently undercut a wear_cost override/config (owner
        # rule: wear never below 0.45 SEK/kWh).
        wear_cost_sek_per_kwh=max(
            float(
                cast("dict[str, Any]", planner_config.get("battery_economics", {}) or {}).get(
                    "battery_cycle_cost_kwh"
                )
                or 0.0
            ),
            get_val("wear_cost_sek_per_kwh", 0.0),
        ),
        max_export_power_kw=(
            float(system.get("grid", {}).get("max_power_kw"))
            if system.get("grid", {}).get("max_power_kw")
            else None
        ),
        max_import_power_kw=(
            float(system.get("grid", {}).get("max_power_kw"))
            if system.get("grid", {}).get("max_power_kw")
            else None
        ),
        load_groups=_parse_load_groups(planner_config),
        max_inverter_ac_kw=(
            float(system.get("inverter", {}).get("max_ac_power_kw"))
            if system.get("inverter", {}).get("max_ac_power_kw")
            else None
        ),
        hybrid_pv_fraction=hybrid_pv_fraction,
        pv_charge_efficiency=pv_charge_eff,
        grid_import_limit_kw=grid_import_limit_kw,
        peak_power_cost_sek_per_kw=float(_grid_cfg.get("peak_power_cost_sek_per_kw", 0.0) or 0.0),
        peak_power_baseline_kw=resolved_peak_baseline_kw,
        peak_hour_elapsed_import_kwh=float(peak_hour_elapsed_import_kwh or 0.0),
        ramping_cost_sek_per_kw=float(
            planner_config.get("kepler", {}).get(
                "ramping_cost_sek_per_kw", get_val("ramping_cost_sek_per_kw", 0.05)
            )
        ),
        curtailment_penalty_sek=float(
            planner_config.get("kepler", {}).get("curtailment_penalty_sek", 0.001)
        ),
        ev_start_penalty_sek=max(
            0.0, float(planner_config.get("kepler", {}).get("ev_start_penalty_sek", 0.0) or 0.0)
        ),
        # kepler.solver: runtime knobs. 0/absent = the solver-module defaults
        # (240 s, 1 % gap). highs_options is forwarded verbatim to highspy's
        # setOptionValue — an ops escape hatch, not a tuning surface: the
        # 2026-08-26 replay sweep on five real failing instances measured
        # mip_heuristic_effort/mip_detect_symmetry/presolve as pure noise.
        solver_time_limit_s=float(
            cast("dict[str, Any]", planner_config.get("kepler", {}).get("solver") or {}).get(
                "time_limit_s", 0.0
            )
            or 0.0
        ),
        solver_gap_rel=float(
            cast("dict[str, Any]", planner_config.get("kepler", {}).get("solver") or {}).get(
                "gap_rel", 0.0
            )
            or 0.0
        ),
        solver_highs_options=(
            cast("dict[str, Any]", planner_config.get("kepler", {}).get("solver") or {}).get(
                "highs_options"
            )
            or None
        ),
        solver_dump_all_instances=_non_negative_int(
            cast("dict[str, Any]", planner_config.get("kepler", {}).get("solver") or {}).get(
                "dump_all_instances"
            )
        ),
        export_threshold_sek_per_kwh=get_val("export_threshold_sek_per_kwh", 0.0),
        # Per-device water heater inputs
        water_heaters=water_inputs,
        # Global water heating settings
        # PRODUCTION FIX B1: Disable gap constraint when enable_top_ups=false
        water_heating_max_gap_hours=float(
            wh_cfg.get("max_hours_between_heating", 8.0)
            if wh_cfg.get("enable_top_ups", True)
            else 0.0
        ),
        # Rev K23: Multi-Parameter Comfort Control (ALWAYS applied)
        # Rev K24: Apply bulk mode override if enable_top_ups=false
        # Use total power/daily_kwh across all heaters for max_block_hours calculation
        **(  # type: ignore[arg-type]
            _apply_bulk_mode_override(
                _comfort_level_to_penalty(
                    int(wh_cfg.get("comfort_level", 3)),
                    daily_kwh=sum(h.min_kwh_per_day for h in water_inputs),
                    heater_power_kw=sum(h.power_kw for h in water_inputs),
                )
            )
            if not wh_cfg.get("enable_top_ups", True)
            else _comfort_level_to_penalty(
                int(wh_cfg.get("comfort_level", 3)),
                daily_kwh=sum(h.min_kwh_per_day for h in water_inputs),
                heater_power_kw=sum(h.power_kw for h in water_inputs),
            )
        ),
        defer_up_to_hours=float(wh_cfg.get("defer_up_to_hours", 0.0)),
        water_hourly_blocks=bool(wh_cfg.get("hourly_blocks", True)),
        # Opt-in arc-flow water formulation (kepler.add_water_flow). Default off.
        water_flow_formulation=bool(wh_cfg.get("flow_formulation", False)),
        # Build #16 plan-stability anchor bonus (öre-scale). Default 0.05 SEK/slot:
        # over a typical 3-6 slot block that is ~0.6-1.2 SEK total. It must EXCEED the
        # solver's within-gap slack (gapRel 0.01 x a tens-of-SEK objective ~= 0.2-0.5 SEK,
        # possibly wider under the 120s time-box) or the time-boxed incumbent ignores it
        # and the walk persists — so 0.05/slot was too small; 0.2/slot clears it. Still
        # far below the WTP credit (SEK-scale/kWh) and reliability penalty (~thousands),
        # and the PV-aware per-block price-gate (kepler) drops it whenever a genuine
        # cheaper position beats the anchored one by more than the bonus, so a real price
        # change relocates the block. The executor block-commit is the robust relay
        # backstop if a time-boxed incumbent still ignores the anchor on a hard model.
        water_anchor_bonus_sek_per_slot=float(wh_cfg.get("anchor_bonus_sek_per_slot", 0.2)),
        # Rev E4: Export Toggle
        enable_export=bool(planner_config.get("export", {}).get("enable_export", True)),
        # Export SoC Floor: minimum SoC required to allow grid export
        export_floor_soc_percent=(
            float(planner_config.get("export", {}).get("export_floor_soc_percent"))
            if planner_config.get("export", {}).get("export_floor_soc_percent") is not None
            else None
        ),
        # Per-device EV charger inputs (multi-device support)
        ev_chargers=ev_inputs,
        # Excess PV dispatch
        excess_pv_slots=[],  # Populated by pipeline after forecast analysis
        excess_pv_sink=str(
            planner_config.get("executor", {}).get("excess_pv", {}).get("sink", "disabled")
        ),
        excess_pv_reward_sek_per_kwh=float(
            planner_config.get("executor", {})
            .get("excess_pv", {})
            .get("boost_reward_sek_per_kwh", 0.5)
        ),
        excess_pv_soc_threshold_percent=float(
            planner_config.get("executor", {})
            .get("excess_pv", {})
            .get("soc_threshold_percent", 95.0)
        ),
        excess_pv_custom_entity_power_kw=float(
            planner_config.get("executor", {})
            .get("excess_pv", {})
            .get("custom_entity", {})
            .get("power_kw", 1.0)
        ),
        excess_pv_price_ceiling_sek_per_kwh=_excess_pv_price_ceiling(planner_config),
        excess_pv_custom_entity_enabled=bool(
            _excess_pv_custom_cfg(planner_config).get("enabled", False)
        ),
        # Ordered sink ladder (shared normalizer with the executor loader; also
        # synthesized from the legacy custom_entity block, so the scalar fields
        # above become fallback-only once this list is non-empty).
        excess_pv_sinks=_excess_pv_sinks(planner_config),
    )

    # Deferrable household loads (dishwasher, washing machine, ...).
    # Only pending runs are scheduled; the master toggle lives in the pipeline
    # (default off), so absent state/config means nothing changes.
    loads_cfg: list[dict[str, Any]] = planner_config.get("deferrable_loads", []) or []
    if loads_cfg:
        # Phase 3 control: fall back to learned device->phase mappings for any load
        # without an explicit config phase, so the deferrable phase penalty balances
        # real single-phase appliances. Opt-in via phase_observer; empty otherwise.
        phase_obs_cfg: dict[str, Any] = planner_config.get("phase_observer", {}) or {}
        learned_phases: dict[str, str] = {}
        if phase_obs_cfg.get("enabled", False):
            from backend.learning.phase_learning import load_device_phases

            learned_phases = load_device_phases(planner_config)
        kepler_cfg.deferrable_loads = build_deferrable_load_inputs(
            loads_cfg, deferrable_load_states, slots, learned_phases
        )
    defl_settings: dict[str, Any] = planner_config.get("deferrable_load_settings", {}) or {}
    kepler_cfg.deferrable_soft_deadline_penalty_sek = float(
        defl_settings.get("soft_deadline_penalty_sek", 30.0)
    )
    kepler_cfg.deferrable_hard_deadline_penalty_sek = float(
        defl_settings.get("hard_deadline_penalty_sek", 1000.0)
    )
    kepler_cfg.deferrable_phase_penalty_sek = float(defl_settings.get("phase_penalty_sek", 0.0))

    # Load priority / WTP layer (flag-gated; empty map => byte-identical to before).
    kepler_cfg.load_priority_enabled, kepler_cfg.load_priorities = build_load_priorities(
        planner_config
    )

    # Phase-aware fuse relief (flag-gated). Loads the learned static/per-hour phase
    # split so the solver can shave real amps off a phase approaching the main fuse.
    # NOT an economics term — Swedish meters net phases momentarily (STAFS 2022:9),
    # see the comment block in types.py. The old "weight" knob is gone with the old
    # billing model; the knobs are now the relief threshold (A) and the price (SEK/Ah).
    phase_cfg: dict[str, Any] = planner_config.get("phase_aware", {}) or {}
    kepler_cfg.phase_aware_enabled = bool(phase_cfg.get("enabled", False))
    kepler_cfg.phase_relief_start_a = float(
        phase_cfg.get("relief_start_a", KeplerConfig.phase_relief_start_a)
    )
    kepler_cfg.phase_relief_sek_per_a_h = float(
        phase_cfg.get("relief_sek_per_a_h", KeplerConfig.phase_relief_sek_per_a_h)
    )
    # Reuse the site's existing line voltage: load_balancing first (the fuse guard's
    # own amps<->W conversion), then system.grid; 230 V when neither is set.
    _lb_cfg: Any = planner_config.get("load_balancing") or {}
    _grid_cfg: Any = (
        cast("dict[str, Any]", system).get("grid") if isinstance(system, dict) else None
    ) or {}
    _volt_raw: Any = (
        cast("dict[str, Any]", _lb_cfg).get("nominal_voltage_v")
        if isinstance(_lb_cfg, dict)
        else None
    ) or (
        cast("dict[str, Any]", _grid_cfg).get("nominal_voltage_v")
        if isinstance(_grid_cfg, dict)
        else None
    )
    try:
        _volt = float(_volt_raw) if _volt_raw is not None else 230.0
    except (TypeError, ValueError):
        _volt = 230.0
    kepler_cfg.phase_nominal_voltage_v = _volt if _volt > 0 else 230.0
    if kepler_cfg.phase_aware_enabled:
        from backend.learning.phase_learning import load_phase_fractions, load_phase_profile

        cfg_fracs = planner_config.get("phase_load_fractions")
        kepler_cfg.phase_load_fractions = (
            cfg_fracs if isinstance(cfg_fracs, dict) else load_phase_fractions(planner_config)
        )
        cfg_profile = planner_config.get("phase_load_profile")
        kepler_cfg.phase_load_profile = (
            cast("dict[int, dict[str, float]]", cfg_profile)
            if isinstance(cfg_profile, dict)
            else load_phase_profile(planner_config)
        )

    return kepler_cfg


def kepler_result_to_dataframe(
    result: KeplerResult, capacity_kwh: float = 0.0, initial_soc_kwh: float = 0.0
) -> pd.DataFrame:
    """
    Convert KeplerResult to a DataFrame suitable for logging/comparison.
    Matches the column structure expected by the UI.
    """
    records: list[dict[str, Any]] = []
    prev_soc_kwh = initial_soc_kwh

    for s in result.slots:
        # A partial slot 0 was planned over the time left in it: kW = kWh / that.
        duration_h = s.duration_h or (s.end_time - s.start_time).total_seconds() / 3600.0
        if duration_h <= 0:
            duration_h = 0.25

        charge_kw = s.charge_kwh / duration_h
        discharge_kw = s.discharge_kwh / duration_h

        action = "Hold"
        if charge_kw > 0.01:
            action = "Charge"
        elif discharge_kw > 0.01:
            action = "Export" if s.grid_export_kwh > 0.01 else "Discharge"

        entry_soc_kwh = prev_soc_kwh
        entry_soc_percent = (entry_soc_kwh / capacity_kwh * 100.0) if capacity_kwh > 0 else 0.0
        prev_soc_kwh = s.soc_kwh

        records.append(  # type: ignore[arg-type]
            {
                "start_time": s.start_time,
                "end_time": s.end_time,
                "kepler_charge_kwh": s.charge_kwh,
                "kepler_discharge_kwh": s.discharge_kwh,
                "kepler_import_kwh": s.grid_import_kwh,
                "kepler_export_kwh": s.grid_export_kwh,
                "kepler_soc_kwh": s.soc_kwh,
                "kepler_cost_sek": s.cost_sek,
                "planned_cost_sek": (s.grid_import_kwh * s.import_price_sek_kwh)
                - (s.grid_export_kwh * s.export_price_sek_kwh),
                "battery_charge_kw": charge_kw,
                "battery_discharge_kw": discharge_kw,
                "discharge_kw": discharge_kw,  # Alias for simulation.py compatibility
                "charge_kw": min(s.charge_kwh, s.grid_import_kwh) / duration_h,
                "projected_soc_kwh": s.soc_kwh,
                "projected_soc_percent": (
                    (s.soc_kwh / capacity_kwh * 100.0) if capacity_kwh > 0 else 0.0
                ),
                "_entry_soc_percent": entry_soc_percent,
                "action": action,
                "grid_import_kw": s.grid_import_kwh / duration_h,
                "grid_export_kw": s.grid_export_kwh / duration_h,
                "import_kwh": s.grid_import_kwh,
                "export_kwh": s.grid_export_kwh,
                "water_heating_kw": s.water_heat_kw,  # Aggregate (backward compat)
                "water_heaters": s.water_heater_results,  # Per-device: heater_id -> kW
                # Spa bathing: heater_id -> end-of-slot predicted degC ({} without bathing)
                "water_heater_temp_c": s.water_heater_temp_c,
                "water_heating_boost": s.water_heating_boost,  # Per-device: heater_id -> bool
                "custom_entity_active": s.custom_entity_active,  # First sink (backward compat)
                "sinks": s.sink_states,  # Per-sink ladder: sink_id -> active
                "water_from_grid_kwh": 0.0,
                "water_from_pv_kwh": 0.0,
                "water_from_battery_kwh": 0.0,
                "ev_charging_kw": s.ev_charge_kw,  # Aggregate EV charging power (backward compat)
                "ev_chargers": s.ev_charger_results,  # Per-device: charger_id -> kW
                "deferrable_load_kw": s.deferrable_load_kw,  # Aggregate deferrable-load power
                "deferrable_loads": s.deferrable_load_results,  # Per-device: load_id -> kW
                "projected_battery_cost": 0.0,
            }
        )

    df = pd.DataFrame(records)  # type: ignore[arg-type]
    if not df.empty:
        df.set_index("start_time", inplace=True)
    return df
