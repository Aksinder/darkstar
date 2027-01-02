"""
Kepler MILP Solver

Mixed-Integer Linear Programming solver for optimal battery scheduling.
Migrated from backend/kepler/solver.py during Rev K13 modularization.
"""

import logging
import os
import re
from collections import defaultdict
from datetime import timedelta  # Rev WH2
from pathlib import Path
from typing import Any, cast

import pulp  # type: ignore[import,no-redef]

from planner.errors import PlannerError, PlannerErrorCode

from .bathing import (
    BATHING_TRIPWIRE_C,
    BathingModel,
    avoidable_shortfall_c,
    build_bathing_model,
    build_report,
    map_windows,
    validate_bathing_spec,
)
from .types import (
    BathingReport,
    BathingSpec,
    DeferrableLoadInput,
    EVChargerInput,
    ExcessPVSinkSpec,
    KeplerConfig,
    KeplerInput,
    KeplerResult,
    KeplerResultSlot,
    WaterHeaterInput,
    planned_slot_hours,
)

logger = logging.getLogger("darkstar.kepler")

# Solver wall-clock budget (seconds). Replans run every 15 min, so a long solve is
# affordable; a silently time-boxed one is not (see the CBC-first comment at the
# solve call — GLPK at its old 30 s ceiling shipped garbage plans labeled Optimal).
# 120→240 (2026-07-22): the degenerate summer water-heating MILP straddles 120 s on
# the 2-vCPU box (heavy-tailed B&B; the 2026-07-15 seven-hour SOLVER_TIMEOUT freeze) —
# 240 s gives the strong solver headroom and still fits the 15-min cadence even with
# the CBC fallback chained after it (worst case ~8 min). Scheduler backoff already
# tolerates 240 ([60, 120, 240, 300]).
SOLVER_TIME_LIMIT_S = 240

# Below-minimum recovery window (ported from upstream 8a234bb0). An initial SoC at
# most MIN_SOC_RECOVERY_MAX_DEFICIT_PERCENT points below min_soc becomes the lower
# bound for states earlier than start + MIN_SOC_RECOVERY_HOURS, so the deficit is
# refilled at the cheapest time in that window instead of in slot 0 at any price
# (live 2026-10-05: 7 kW grid-charge bursts on every replan below the floor).
# Deeper deficits still refill immediately.
MIN_SOC_RECOVERY_HOURS = 6.0
MIN_SOC_RECOVERY_MAX_DEFICIT_PERCENT = 5.0
_RECOVERY_EPS = 1e-6

# Simultaneous import + export (flagged by planner/plan_validator.py). A meter nets
# one slot's flows, so importing and exporting in the same slot is physically
# meaningless and confuses the executor. Two cases:
#  * Tie (effective export price == import price, e.g. the adapter's
#    export=import fallback when no export column exists): the LP is indifferent.
#    A tiny cost on GROSS grid flow breaks the tie with no new variables. 1e-4
#    SEK/kWh = 0.01 öre: ~0.01 SEK on a day with 100 kWh of grid flow.
#  * Inverted (effective export price > import price): a real but fictional
#    arbitrage loop (import X, export X). Happens only at deep negative spot (VAT
#    is applied to import spot but not export spot, so 0.25*spot eats the ~1 SEK
#    fee spread below roughly -4 SEK/kWh), with export_includes_spot false at
#    negative spot, or with a large export premium. The epsilon cannot stop a
#    strictly profitable loop, so ONLY those slots get a grid-direction binary.
#    Prices are constants at build time, so normally zero binaries are added.
GRID_FLOW_EPSILON_SEK_PER_KWH = 1e-4


def min_soc_floor_kwh(
    slot_hours: list[float],
    initial_soc_kwh: float,
    min_soc_kwh: float,
    capacity_kwh: float,
) -> list[float]:
    """Per-state SoC lower bound for states 0..T.

    Inside the recovery window the floor is the initial SoC (never drain further,
    refill by price); outside it, and always for the terminal state, min_soc.
    The window is anchored at the first slot on every solve, so it is stateless.
    """
    T = len(slot_hours)
    max_deficit_kwh = capacity_kwh * MIN_SOC_RECOVERY_MAX_DEFICIT_PERCENT / 100.0
    recovery = min_soc_kwh - max_deficit_kwh - _RECOVERY_EPS <= initial_soc_kwh < min_soc_kwh
    if not recovery:
        return [min_soc_kwh] * (T + 1)

    floors: list[float] = []
    elapsed_h = 0.0
    for k in range(T + 1):
        in_window = k < T and elapsed_h < MIN_SOC_RECOVERY_HOURS - _RECOVERY_EPS
        floors.append(initial_soc_kwh if in_window else min_soc_kwh)
        if k < T:
            elapsed_h += slot_hours[k]
    return floors


def ev_charge_efficiency(charger: Any) -> float:
    """Grid -> car efficiency to plan with; anything outside (0, 1] means 1.0 (legacy)."""
    eff = float(getattr(charger, "charge_efficiency", 1.0) or 1.0)
    return eff if 0.0 < eff <= 1.0 else 1.0


def ev_departure_need_grid_kwh(charger: Any, target_soc_percent: float) -> float:
    """Grid kWh needed to lift the car from its current SoC to ``target_soc_percent``.

    (target - current) x capacity / charge_efficiency, clamped to [0, the grid energy
    that fills the car to 100 %].
    """
    cap = float(charger.battery_capacity_kwh or 0.0)
    target = min(100.0, float(target_soc_percent))
    delivered = max(0.0, (target - float(charger.current_soc_percent)) / 100.0 * cap)
    return delivered / ev_charge_efficiency(charger)


# pulp is untyped; pin the one solution-status constant the guard relies on.
_LP_SOLUTION_OPTIMAL: int = int(pulp.constants.LpSolutionOptimal)  # type: ignore[reportUnknownMemberType]

# Excess-PV sink ladder: rung i earns reward * (1 - i * EPS) per kWh. Small enough
# never to flip a real economic decision (2% of the 0.5 SEK/kWh default), large
# enough that a PROVEN-optimal solve fills earlier rungs first under scarce
# surplus. NOTE: the adjacent-rung differential (~0.01 SEK/kWh at the 0.5 default
# reward) is far below the gapRel=0.01 stop and any time-boxed incumbent gap, so
# rung ordering is best-effort on early-stopped solves — a within-gap "Optimal"
# may permute rungs. Soft by design — no hard chain constraints (the executor-side
# comfort floor can veto a rung at runtime; a hard chain would then wrongly
# starve the rungs below it).
SINK_PRIORITY_EPSILON = 0.02


def solve_is_time_boxed(
    is_optimal: bool,
    sol_status: int,
    used_solver: str,
    solve_duration_s: float,
    limit_s: float = SOLVER_TIME_LIMIT_S,
) -> bool:
    """True when an "Optimal" label is really an unproven time-boxed incumbent.

    PuLP maps CBC's "Stopped on time - objective value X" (time limit hit with an
    incumbent whose optimality gap was NEVER proven <= gapRel) to LpStatusOptimal
    (pulp/apis/coin_api.py, the explicit NotSolved->Optimal promotion). The honest
    discriminator is prob.sol_status: it stays LpSolutionIntegerFeasible (2) for a
    time-boxed incumbent and is LpSolutionOptimal (1) only when CBC itself said
    "Optimal" (including "within gap tolerance"). Empirically verified: a 2s-limited
    solve with a 52,594% gap still reports LpStatus "Optimal" — sol_status is the
    only tell.

    HiGHS (in-process highspy, pulp 3.3.2 apis/highs_api.py status_dict) follows the
    SAME convention, verified empirically: kTimeLimit WITH an incumbent maps to
    (LpStatusOptimal, LpSolutionIntegerFeasible); kTimeLimit with NO incumbent trips
    the +inf-objective minimization check in highs_api and maps to (LpStatusNotSolved,
    LpSolutionNoSolutionFound); a gapRel stop reports kOptimal -> (Optimal, Optimal),
    indistinguishable from exact optimal — same as CBC's gapRel convention. So both
    "cbc" and "highs" use the sol_status test.

    GLPK's wrapper synthesizes sol_status from the status (always looks proven), so
    for that path only the wall clock can tell — and solvers exit just UNDER their
    limit (119.939s of 120), so compare against 95% of the budget.
    """
    if not is_optimal:
        return False
    if used_solver in ("cbc", "highs"):
        return sol_status != _LP_SOLUTION_OPTIMAL
    return solve_duration_s >= 0.95 * limit_s


def _phase_fraction_list(fractions: dict[str, float] | None) -> list[float] | None:
    """Normalise a {"A":..,"B":..,"C":..} split to a list summing to 1, or None."""
    if not fractions:
        return None
    vals = [max(0.0, float(v)) for v in fractions.values()]
    total = sum(vals)
    if total <= 0:
        return None
    return [v / total for v in vals]


def _phase_fraction_items(
    fractions: dict[str, float] | None,
) -> tuple[list[str], list[float] | None]:
    """Phase keys (upper-cased, e.g. "A") alongside _phase_fraction_list's values."""
    vals = _phase_fraction_list(fractions)
    if vals is None or not fractions:
        return [], None
    return [str(k).strip().upper() for k in fractions], vals


def add_water_flow(
    prob: Any,
    name: str,
    unit_heat: list[Any],
    spacing_units: list[int],
    window_ages: list[list[int]],
    block_penalty: float,
) -> tuple[list[Any], Any]:
    """Arc-flow form of one heater's start / spacing / block-overshoot rules.

    (water_heating.flow_formulation; the idea is upstream eafd3c81, rebuilt on the
    fork's own decision grid.) One unit of flow walks through the water decision
    units — hour groups with hourly_blocks, slots otherwise — over the states

      N      never heated since plan start
      F(k)   off for k units since the last heat, saturating at the longest lookback
      O(l)   on, l units into the block, saturating at the longest block window

    ``unit_heat[u]`` is the water_heat binary deciding unit u; it is tied to the
    flow into the on-states, so once water_heat is integral the flow is a single
    path and every arc is 0/1 without being declared integer.

    ``spacing_units[u]``: a block may start in unit u only from N or from
    F(k >= spacing_units[u]) — the hard spacing rule, with the caller's wall-clock
    lookback counted in units (0 = no spacing).

    ``window_ages[u]``: one entry per block-cap window ENDING in unit u, holding the
    block age (in units, at u) from which that window lies entirely inside the
    block. Entering unit u at age l costs block_penalty per entry <= l — exactly
    the old one-overshoot-per-fully-ON-window, mixed grid included.

    Returns (per-unit start expression, total overshoot cost expression). The LP
    relaxation is far tighter than start binaries + big-M spacing + window rows:
    it cannot run a heater at a fraction in every slot to dodge start and
    overshoot costs.
    """
    lp_sum: Any = pulp.lpSum  # type: ignore[reportUnknownMemberType]
    n_units = len(unit_heat)
    k_max = max(1, max(spacing_units, default=0))
    a_max = max(1, max((a for ages in window_ages for a in ages), default=1))
    starts: list[Any] = []
    cost_terms: list[Any] = []
    # Arcs INTO each state of a layer; states are ("N", 0), ("F", k), ("O", l).
    prev_in: dict[tuple[str, int], list[Any]] = {}
    for u in range(n_units):
        cur_in: dict[tuple[str, int], list[Any]] = {}

        def arc(src: str, dst: tuple[str, int], u: int = u, into: Any = cur_in) -> Any:
            var: Any = pulp.LpVariable(  # type: ignore[reportUnknownMemberType]
                f"wflow_{name}_{u}_{src}_{dst[0]}{dst[1]}", lowBound=0.0, upBound=1.0
            )
            into.setdefault(dst, []).append(var)
            return var  # type: ignore[reportUnknownVariableType]

        start_arcs: list[Any] = []
        if u == 0:
            # A heat in unit 0 counts as a start, as water_start[0] == water_heat[0] did.
            start_arcs.append(arc("S", ("O", 1)))
            prob += arc("S", ("N", 0)) + start_arcs[0] == 1  # type: ignore[operator]
        for (kind, n), inflow in prev_in.items():
            out: list[Any]
            if kind == "N":
                start_arcs.append(arc("N0", ("O", 1)))
                out = [arc("N0", ("N", 0)), start_arcs[-1]]
            elif kind == "F":
                out = [arc(f"F{n}", ("F", min(n + 1, k_max)))]
                if n >= spacing_units[u]:
                    start_arcs.append(arc(f"F{n}", ("O", 1)))
                    out.append(start_arcs[-1])
            else:
                out = [arc(f"O{n}", ("O", min(n + 1, a_max))), arc(f"O{n}", ("F", 1))]
            prob += lp_sum(inflow) == lp_sum(out)  # type: ignore[operator]  # conservation
        on_arcs: list[Any] = []
        for (kind, n), inflow in cur_in.items():
            if kind != "O":
                continue
            on_arcs.extend(inflow)
            over: int = sum(1 for a in window_ages[u] if a <= n)
            if over:
                cost_terms.append((block_penalty * over) * lp_sum(inflow))
        prob += unit_heat[u] == lp_sum(on_arcs)  # type: ignore[operator]
        starts.append(lp_sum(start_arcs))
        prev_in = cur_in
    return starts, lp_sum(cost_terms)  # type: ignore[reportUnknownVariableType]


def solver_dump_dir() -> Path:
    """Directory holding solver instance dumps (failed solves and opt-in OK ones)."""
    # Env-overridable so the test suite (whose solver tests intentionally fail
    # solves) never writes into — or evicts real incident dumps from — the
    # production data/ directory. tests/planner/conftest.py points this at tmp.
    return Path(os.environ.get("DARKSTAR_SOLVER_DUMP_DIR", "data/solver_dumps"))


# Keep only this many failed-solve dumps; each is a few hundred KB.
_SOLVER_DUMP_KEEP = 5
# Filename prefixes: failed solves, and successful ones (kepler.solver.dump_all_instances).
_DUMP_PREFIX_FAIL = "kepler_fail"
_DUMP_PREFIX_OK = "kepler_ok"
_DUMP_STAMP_RE = re.compile(r"kepler_(?:fail|ok)_\d{8}T\d{6}")


def _dump_failed_solve_instance(
    input_data: KeplerInput,
    config: KeplerConfig,
    *,
    reason: str,
    status: str,
    sol_status: int,
    used_solver: str,
    solve_duration_s: float,
    chain_duration_s: float,
    extra: dict[str, Any] | None = None,
    prefix: str = _DUMP_PREFIX_FAIL,
    keep: int = _SOLVER_DUMP_KEEP,
) -> str | None:
    """Persist the exact solver input + outcome of a FAILED solve for offline replay.

    The 2026-07-15 SOLVER_TIMEOUT freeze could not be root-caused at the instance
    level because the failing KeplerInput was discarded with the error and the log
    ring had rotated. This dump is the missing evidence: re-running the artifact
    offline distinguishes a no-incumbent timeout from a comfort-violating incumbent
    and validates any solver-tuning fix against the REAL instance. Best-effort —
    a dump failure must never mask the PlannerError being raised.

    kepler.solver.dump_all_instances reuses it for SUCCESSFUL solves (prefix
    kepler_ok, its own retention) so real instances can be collected for A/B
    replays; the two prefixes never evict each other.
    """
    try:
        import dataclasses
        import json
        import time as _time

        dump_dir = solver_dump_dir()
        dump_dir.mkdir(parents=True, exist_ok=True)
        path = dump_dir / f"{prefix}_{_time.strftime('%Y%m%dT%H%M%S')}.json"
        payload: dict[str, Any] = {
            "reason": reason,
            "status": status,
            "sol_status": sol_status,
            "used_solver": used_solver,
            "solve_duration_s": round(solve_duration_s, 3),
            "chain_duration_s": round(chain_duration_s, 3),
            "time_limit_s": config.solver_time_limit_s or SOLVER_TIME_LIMIT_S,
            **(extra or {}),
            "config": dataclasses.asdict(config),
            "input": dataclasses.asdict(input_data),
        }
        path.write_text(json.dumps(payload, default=str))
        # Retention: newest `keep` only (name-sorted == time-sorted).
        # Only names this writer produces: a stray "<prefix>_notes.json" would sort last,
        # count as the newest and push a real dump out.
        stamped = [p for p in dump_dir.glob(f"{prefix}_*.json") if _DUMP_STAMP_RE.fullmatch(p.stem)]
        for old in sorted(stamped)[: -max(1, keep)]:
            old.unlink(missing_ok=True)
        if prefix == _DUMP_PREFIX_FAIL:
            logger.warning("Failed solve instance persisted to %s for offline replay", path)
        else:
            logger.info("Solve instance persisted to %s for offline replay", path)
        return str(path)
    except Exception as exc:
        logger.warning("Could not persist solve instance: %s", exc)
        return None


class KeplerSolver:
    def solve(self, input_data: KeplerInput, config: KeplerConfig) -> KeplerResult:
        """Solve the energy scheduling problem using MILP.

        Args:
            input_data: Input data containing slots, initial SoC, etc.
            config: Solver configuration parameters

        Returns:
            KeplerResult with optimized schedule slots and cost information
        """
        """
        Solve the energy scheduling problem using MILP.
        """
        slots = input_data.slots
        T = len(slots)
        if T == 0:
            return KeplerResult(
                slots=[],
                total_cost_sek=0.0,
                is_optimal=True,
                status_msg="No slots to schedule",
            )

        # Calculate slot duration in hours. full_slot_hours is the wall-clock slot
        # length; slot_hours is what each slot is PLANNED over: an in-progress slot 0
        # (input_data.first_slot_remaining_h, kepler.partial_first_slot) only has
        # the time left in it, so every flow, power limit and cost of that slot
        # uses the remaining duration and the reported kW is energy / remaining
        # time. The pipeline scales slot 0's PV/load forecast to the same share.
        full_slot_hours: list[float] = [
            (s.end_time - s.start_time).total_seconds() / 3600.0 for s in slots
        ]
        slot_hours: list[float] = list(full_slot_hours)
        if input_data.first_slot_remaining_h is not None:
            slot_hours[0] = planned_slot_hours(slots[:1], input_data.first_slot_remaining_h)[0]
        # Share of each slot that is still ahead (1.0 except a partial slot 0):
        # scales fixed per-slot energies (deferrable-load blocks) to that basis.
        slot_share: list[float] = [
            (h / fh) if fh > 0 else 1.0 for h, fh in zip(slot_hours, full_slot_hours, strict=True)
        ]

        # Problem Definition
        prob: Any = pulp.LpProblem("KeplerSchedule", pulp.LpMinimize)

        # Variables (all in kWh per slot)
        charge: dict[int, Any] = pulp.LpVariable.dicts("charge_kwh", range(T), lowBound=0.0)  # type: ignore[reportUnknownMemberType]
        discharge: dict[int, Any] = pulp.LpVariable.dicts("discharge_kwh", range(T), lowBound=0.0)  # type: ignore[reportUnknownMemberType]
        grid_import: dict[int, Any] = pulp.LpVariable.dicts("import_kwh", range(T), lowBound=0.0)  # type: ignore[reportUnknownMemberType]
        grid_export: dict[int, Any] = pulp.LpVariable.dicts("export_kwh", range(T), lowBound=0.0)  # type: ignore[reportUnknownMemberType]
        curtailment: dict[int, Any] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
            "curtailment_kwh", range(T), lowBound=0.0
        )
        load_shedding: dict[int, Any] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
            "load_shedding_kwh", range(T), lowBound=0.0
        )
        # DC-coupled PV charging (KeplerConfig.pv_charge_efficiency). charge_pv[t] is
        # the part of charge[t] that comes from the hybrid inverter's OWN DC strings
        # and is stored at pv_charge_efficiency; the rest of charge[t] (grid, or AC PV
        # from a separate inverter) keeps charge_efficiency. charge[t] stays the total
        # AC-equivalent charge everywhere else (energy balance, power limits, wear,
        # ramping, phase terms). Only built when it changes the model, so every site
        # without the setting solves the byte-identical problem as before.
        pv_split: bool = config.pv_charge_efficiency is not None and (
            config.pv_charge_efficiency != config.charge_efficiency
        )
        pv_charge_eff: float = (
            config.pv_charge_efficiency
            if config.pv_charge_efficiency is not None
            else config.charge_efficiency
        )
        charge_pv: dict[int, Any] = {}
        if pv_split:
            charge_pv = pulp.LpVariable.dicts("charge_pv_kwh", range(T), lowBound=0.0)  # type: ignore[reportUnknownMemberType]

        # Water heating as deferrable load (per-device)
        water_heaters: list[WaterHeaterInput] = config.water_heaters
        water_enabled: bool = len(water_heaters) > 0

        # Spa bathing times: heaters whose BathingSpec is valid get a continuous
        # temperature-state model (planner/solver/bathing.py) INSTEAD of the daily-kWh
        # floor, absorb cap, WTP credit and block-overshoot rows. An invalid spec
        # (non-finite numbers, bad ordering, naive/aware mismatch with the slots) is
        # dropped loudly and the heater stays legacy. Empty => byte-identical LP.
        bathing_active: dict[str, BathingSpec] = {}
        for heater in water_heaters:
            if heater.bathing is None:
                continue
            _bath_err = validate_bathing_spec(heater, slots)
            if _bath_err is not None:
                logger.error(
                    "Spa bathing spec for %s dropped (%s) - planning it in legacy daily-kWh mode",
                    heater.id,
                    _bath_err,
                )
                continue
            bathing_active[heater.id] = heater.bathing
        bathing_models: dict[str, BathingModel] = {}

        # Per-device indexed variables: water_heat[device_id][t], water_start[device_id][t]
        water_heat: dict[str, dict[int, Any]] = {}
        water_start: dict[str, dict[int, Any]] = {}
        # Per-device boost variables: water_boost[device_id][t]
        water_boost: dict[str, dict[int, Any]] = {}
        boost_enabled = config.excess_pv_sink == "water_heater_boost"
        if water_enabled:
            for heater in water_heaters:
                d = heater.id
                safe_d = d.replace("-", "_").replace(".", "_")
                water_heat[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                    f"water_heat_{safe_d}", range(T), cat="Binary"
                )
                if boost_enabled:
                    water_boost[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                        f"water_boost_{safe_d}", range(T), cat="Binary"
                    )
                needs_start = (
                    heater.min_spacing_hours > 0 or config.water_block_start_penalty_sek > 0
                )
                # Flow formulation: starts are arc flows (built with the water
                # constraints below), not binaries.
                if needs_start and not config.water_flow_formulation:
                    water_start[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                        f"water_start_{safe_d}", range(T), cat="Binary"
                    )

        # EV Charging as deferrable load (per-device, multi-charger support)
        # Only create variables for plugged-in chargers
        plugged_chargers: list[EVChargerInput] = [c for c in config.ev_chargers if c.plugged_in]
        ev_any_enabled: bool = len(plugged_chargers) > 0

        # Per-device indexed variables: ev_charge[device_id][t], ev_energy[device_id][t]
        # dict[charger_id -> dict[t -> lp_var]]
        ev_charge: dict[str, dict[int, Any]] = {}
        ev_energy: dict[str, dict[int, Any]] = {}
        # Per-device incentive bucket variables: ev_bucket_charged[device_id][bucket_idx]
        ev_bucket_charged: dict[str, dict[int, Any]] = {}

        for charger in plugged_chargers:
            d = charger.id
            safe_d = d.replace("-", "_").replace(".", "_")
            if charger.deadline:
                logger.info(
                    "EV %s: deadline constraint active at %s",
                    d,
                    charger.deadline.strftime("%Y-%m-%d %H:%M"),
                )
            else:
                logger.info("EV %s: no deadline constraint", d)

            ev_charge[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                f"ev_charge_{safe_d}", range(T), cat="Binary"
            )
            ev_energy[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                f"ev_energy_{safe_d}_kwh", range(T), lowBound=0.0
            )
            buckets = charger.incentive_buckets or []
            num_buckets = len(buckets)
            ev_bucket_charged[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                f"ev_bucket_{safe_d}", range(num_buckets), lowBound=0.0
            )

        # any_ev_charging[t]: auxiliary binary - 1 if ANY charger is active in slot t
        any_ev_charging: dict[int, Any]
        if ev_any_enabled:
            any_ev_charging = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                "any_ev_charging", range(T), cat="Binary"
            )
        else:
            any_ev_charging = dict.fromkeys(range(T), 0)

        # Deferrable household loads (dishwasher, washing machine, ...).
        # Each pending run is a single non-interruptible contiguous block that
        # must run exactly once within the horizon. We model only the START slot
        # as a binary; "running" in slot t is the linear expression
        # sum(start[s] for s in [t-N+1 .. t]) which is 0/1 because exactly one
        # start is chosen and the block is contiguous.
        defl_start: dict[str, dict[int, Any]] = {}
        defl_valid: dict[str, list[int]] = {}
        defl_n: dict[str, int] = {}
        defl_energy_per_slot: dict[str, float] = {}
        scheduled_defl: list[DeferrableLoadInput] = []
        for load in config.deferrable_loads:
            n = max(1, int(load.duration_slots))
            e_start = max(0, int(load.earliest_start_slot))
            last_start = T - n  # last slot index at which a full block still fits
            valid = list(range(e_start, last_start + 1))
            if n > T or not valid:
                logger.warning(
                    "Deferrable load %s: cannot fit (dur=%d slots, earliest=%d, T=%d) - skipping",
                    load.id,
                    n,
                    e_start,
                    T,
                )
                continue
            safe_d = load.id.replace("-", "_").replace(".", "_")
            defl_start[load.id] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                f"defl_start_{safe_d}", valid, cat="Binary"
            )
            defl_valid[load.id] = valid
            defl_n[load.id] = n
            defl_energy_per_slot[load.id] = load.energy_kwh / n
            scheduled_defl.append(load)
            # Run within the valid start window. A priority-bearing load (WTP layer
            # enabled) is OPTIONAL — at most once — so it can be skipped when no slot
            # is cheap enough for its reservation price; its urgency ramp pulls it in
            # before the deadline when running is worthwhile. Every other load keeps
            # the legacy mandatory run-once semantics (byte-identical when off).
            if config.load_priority_enabled and load.id in config.load_priorities:
                prob += pulp.lpSum(defl_start[load.id][t] for t in valid) <= 1
            else:
                prob += pulp.lpSum(defl_start[load.id][t] for t in valid) == 1

        def _defl_run_expr(load_id: str, t: int) -> Any:
            """Linear 0/1 expression: is deferrable load `load_id` running in slot t?"""
            n = defl_n[load_id]
            starts = defl_start[load_id]
            return pulp.lpSum(starts[s] for s in defl_valid[load_id] if 0 <= t - s < n)

        # SoC state variables (T+1 states for T slots)

        # SoC state variables (T+1 states for T slots)
        min_soc_kwh: float = config.capacity_kwh * config.min_soc_percent / 100.0
        max_soc_kwh: float = config.capacity_kwh * config.max_soc_percent / 100.0

        soc: dict[int, Any] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
            "soc_kwh", range(T + 1), lowBound=0.0, upBound=config.capacity_kwh
        )

        # Slack variables
        soc_violation: dict[int, Any] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
            "soc_violation_kwh", range(T + 1), lowBound=0.0
        )
        soc_overshoot: dict[int, Any] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
            "soc_overshoot_kwh", range(T + 1), lowBound=0.0
        )
        target_under_violation: Any = pulp.LpVariable(
            "target_under_violation_kwh", lowBound=0.0
        )  # Penalty for being BELOW target at end of horizon
        import_breach: dict[int, Any] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
            "import_breach_kwh", range(T), lowBound=0.0
        )
        ramp_up: dict[int, Any] = pulp.LpVariable.dicts("ramp_up_kwh", range(T), lowBound=0.0)  # type: ignore[reportUnknownMemberType]
        ramp_down: dict[int, Any] = pulp.LpVariable.dicts("ramp_down_kwh", range(T), lowBound=0.0)  # type: ignore[reportUnknownMemberType]

        # Export floor SoC constraint (gated on enable_export and export_floor_soc_percent)
        export_floor_active = config.enable_export and config.export_floor_soc_percent is not None
        is_exporting: dict[int, Any]
        export_floor_violation: dict[int, Any]
        export_floor_kwh: float = 0.0
        if export_floor_active:
            assert config.export_floor_soc_percent is not None
            export_floor_kwh = config.capacity_kwh * config.export_floor_soc_percent / 100.0
            is_exporting = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                "is_exporting", range(T), cat="Binary"
            )
            export_floor_violation = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                "export_floor_violation_kwh", range(T), lowBound=0.0
            )
        else:
            is_exporting = dict.fromkeys(range(T), 0)
            export_floor_violation = dict.fromkeys(range(T), 0)

        # Discomfort variable removed.
        # Per-device "Block Overshoot" variables (soft penalty for massive blocks)
        block_overshoot: dict[str, dict[int, Any]] = {}
        # (Flow formulation prices overshoot on its on-state arcs instead.)
        if water_enabled and not config.water_flow_formulation:
            for heater in water_heaters:
                d = heater.id
                if d in bathing_active:
                    continue  # bathing: no block-overshoot rows (see Constraint 2)
                safe_d = d.replace("-", "_").replace(".", "_")
                block_overshoot[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                    f"block_overshoot_{safe_d}", range(T), lowBound=0.0
                )

        # Per-device incentive bucket setup
        for charger in plugged_chargers:
            d = charger.id
            buckets = charger.incentive_buckets or []
            num_buckets = len(buckets)
            if num_buckets == 0:
                continue

            ev_capacity: float = charger.battery_capacity_kwh
            ev_current_kwh: float = ev_capacity * (charger.current_soc_percent / 100.0)

            prev_threshold_soc: float = 0.0
            accum_energy_cap: float = 0.0

            for i, b in enumerate(buckets):
                bucket_soc_range: float = b.threshold_soc - prev_threshold_soc
                bucket_capacity_kwh: float = max(0.0, ev_capacity * (bucket_soc_range / 100.0))

                already_full: float = max(
                    0.0, min(bucket_capacity_kwh, ev_current_kwh - accum_energy_cap)
                )
                remaining_cap: float = max(0.0, bucket_capacity_kwh - already_full)

                prob += ev_bucket_charged[d][i] <= remaining_cap

                prev_threshold_soc = b.threshold_soc
                accum_energy_cap += bucket_capacity_kwh

            # Energy DELIVERED into the car (grid x charge_efficiency) must equal the
            # sum of its buckets — bucket capacities are SoC spans, i.e. car-side kWh.
            prob += cast(
                "Any", ev_charge_efficiency(charger) * pulp.lpSum(ev_energy[d][t] for t in range(T))
            ) == pulp.lpSum(ev_bucket_charged[d][i] for i in range(num_buckets))

        # Soft departure energy targets (default none): one continuous shortfall slack
        # per target, no binaries. Grid energy charged in slots ending by the deadline
        # plus the slack covers the need; the slack is priced in the objective below.
        ev_departure_shortfall: list[tuple[Any, float]] = []
        for charger in plugged_chargers:
            d = charger.id
            safe_d = d.replace("-", "_").replace(".", "_")
            for k, tgt in enumerate(charger.departure_targets or []):
                penalty = float(tgt.shortfall_penalty_sek_per_kwh)
                need_kwh = ev_departure_need_grid_kwh(charger, tgt.target_soc_percent)
                window = [t for t in range(T) if slots[t].end_time <= tgt.deadline]
                if penalty <= 0.0 or need_kwh <= 1e-6 or not window:
                    continue
                short = pulp.LpVariable(
                    f"ev_departure_short_{safe_d}_{k}", lowBound=0.0, upBound=need_kwh
                )
                prob += pulp.lpSum(ev_energy[d][t] for t in window) + short >= need_kwh
                ev_departure_shortfall.append((short, penalty))
                logger.info(
                    "EV %s: departure target %.0f%% by %s = %.2f grid kWh (penalty %.2f SEK/kWh)",
                    d,
                    tgt.target_soc_percent,
                    tgt.deadline.strftime("%Y-%m-%d %H:%M"),
                    need_kwh,
                    penalty,
                )

        # EV start penalty (default off). Without it every slot is priced on its own,
        # so a session is split over price differences of a few öre — and each start
        # costs real delivery (wake-up + current ramp) that the plan never sees.
        # ev_start is continuous: the penalty pushes it down to exactly
        # max(0, on[t] - on[t-1]), so no extra binaries are needed. A car already
        # drawing power at planning time continues for free in slot 0.
        ev_start_vars: list[Any] = []
        if config.ev_start_penalty_sek > 0:
            for charger in plugged_chargers:
                d = charger.id
                safe_d = d.replace("-", "_").replace(".", "_")
                ev_start: dict[int, Any] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                    f"ev_start_{safe_d}", range(T), lowBound=0.0, upBound=1.0
                )
                for t in range(T):
                    previous_on: Any = ev_charge[d][t - 1] if t > 0 else int(charger.charging_now)
                    prob += pulp.lpSum([ev_start[t], previous_on]) >= ev_charge[d][t]
                    ev_start_vars.append(ev_start[t])

        # Per-device slack variables for daily minimum soft constraints
        water_min_kwh_violation: dict[str, dict[int, Any]] = {}
        # 2026-08-10 absorption-cap overage slack (SOFT cap — see the constraint below
        # for why hard failed review: hourly-block lattice vs slot-granular floors made
        # the comfort floor unreachable, and misaligned force_on went infeasible).
        water_absorb_overage: dict[str, dict[int, Any]] = {}
        if water_enabled:
            for heater in water_heaters:
                d = heater.id
                safe_d = d.replace("-", "_").replace(".", "_")
                water_min_kwh_violation[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                    f"water_min_kwh_violation_{safe_d}", range(100), lowBound=0.0
                )
                if heater.absorb_cap_kwh_per_day is not None and d not in bathing_active:
                    water_absorb_overage[d] = pulp.LpVariable.dicts(  # type: ignore[reportUnknownMemberType]
                        f"water_absorb_overage_{safe_d}", range(100), lowBound=0.0
                    )

        # Initial SoC Constraint
        initial_soc: float = max(0.0, min(config.capacity_kwh, input_data.initial_soc_kwh))
        prob += soc[0] == initial_soc

        # Per-state min-SoC lower bound with the below-minimum recovery window.
        floor_kwh: list[float] = min_soc_floor_kwh(
            slot_hours, initial_soc, min_soc_kwh, config.capacity_kwh
        )

        # Excess PV slot flags (pre-calculated from forecasts)
        excess_pv_flags: list[bool] = config.excess_pv_slots
        if excess_pv_flags and len(excess_pv_flags) != T:
            logger.warning(
                "Excess PV flags length (%d) != slot count (%d), ignoring", len(excess_pv_flags), T
            )
            excess_pv_flags = []
        if not excess_pv_flags:
            excess_pv_flags = [False] * T

        # PERF (hourly decision blocks): tie the water binaries together within each
        # wall-clock hour. The overnight cheap band and the midday PV plateau contain
        # dozens of near-identical 15-min slots, so branch-and-bound explores
        # thousands of near-equivalent schedules (the 1e-5 symmetry-breaker in the
        # objective is below CBC's tolerances and prunes nothing). Measured on the
        # live 107-slot model: 31.1s -> 3.8s (8.2x) for +0.03 SEK (~0.1%) objective
        # cost, identical water totals. Slots stay 15-min for battery/EV and for the
        # executor — water is simply constant within the hour. Boost groups split
        # additionally on the excess-PV flag so a flag edge inside an hour cannot
        # force the whole hour to zero (boost is hard-forced 0 on unflagged slots).
        if water_enabled and config.water_hourly_blocks and T > 0:
            _hour_of: list[Any] = [
                slots[t].start_time.replace(minute=0, second=0, microsecond=0) for t in range(T)
            ]
            _heat_groups: defaultdict[Any, list[int]] = defaultdict(list)
            _boost_groups: defaultdict[Any, list[int]] = defaultdict(list)
            for t in range(T):
                _heat_groups[_hour_of[t]].append(t)
                _boost_groups[(_hour_of[t], excess_pv_flags[t])].append(t)
            for d in water_heat:
                for _group in _heat_groups.values():
                    for t in _group[1:]:
                        prob += water_heat[d][t] == water_heat[d][_group[0]]  # type: ignore[operator]
            if boost_enabled:
                for d in water_boost:
                    for _group in _boost_groups.values():
                        for t in _group[1:]:
                            prob += water_boost[d][t] == water_boost[d][_group[0]]  # type: ignore[operator]

        # Prioritized excess-PV sink ladder (ordered: index = priority rung after the
        # water-heater boost). The configured list wins; when the adapter did not
        # populate it, synthesize a single rung from the legacy scalar custom-entity
        # fields so old callers/configs behave byte-identically.
        custom_entity_enabled = (
            config.excess_pv_sink == "custom_entity" or config.excess_pv_custom_entity_enabled
        )
        sinks: list[ExcessPVSinkSpec] = [s for s in config.excess_pv_sinks if s.enabled]
        # Synthesize only when NO ladder list was supplied at all. An all-disabled
        # ladder (observe-first rollout) must win the dual-read: the executor skips
        # disabled rungs and actuates nothing, so the planner must schedule nothing —
        # resurrecting the legacy rung here would make plan and reality diverge.
        if not config.excess_pv_sinks and custom_entity_enabled:
            sinks = [
                ExcessPVSinkSpec(
                    id="custom_entity",
                    power_kw=config.excess_pv_custom_entity_power_kw,
                    price_ceiling_sek_per_kwh=config.excess_pv_price_ceiling_sek_per_kwh,
                    enabled=True,
                )
            ]

        def _sink_price_ok(sink: ExcessPVSinkSpec, t: int) -> bool:
            # Optional per-rung price gate: only soak surplus locally when export
            # pays at or below the ceiling (incl. negative). Sell it otherwise.
            return (
                sink.price_ceiling_sek_per_kwh is None
                or slots[t].export_price_sek_kwh <= sink.price_ceiling_sek_per_kwh
            )

        # SoC threshold binary: 1 when battery SoC >= threshold% (gates all sink activation)
        any_sink_active = boost_enabled or bool(sinks)
        soc_above_threshold: dict[int, Any]
        if any_sink_active:
            # Sinks (boost/ladder) are hard-forced to 0 outside excess-PV slots, so
            # the gating binary is dead weight there — create it only where a sink
            # can actually fire (tonight's live model: 52 of 107 deleted). The
            # constant 0 elsewhere keeps the gate constraints trivially satisfied.
            soc_above_threshold = {
                t: (
                    pulp.LpVariable(  # type: ignore[reportUnknownMemberType]
                        f"soc_above_threshold_{t}", cat="Binary"
                    )
                    if excess_pv_flags[t]
                    else 0
                )
                for t in range(T)
            }
        else:
            soc_above_threshold = dict.fromkeys(range(T), 0)

        # Per-sink activation binaries, created ONLY on flagged + price-ok slots
        # (constant 0 elsewhere keeps the gates trivially satisfied and the model
        # small — this also fixes the old all-T custom_entity_active inefficiency).
        sink_active: dict[str, dict[int, Any]] = {}
        for sink in sinks:
            safe_sink = sink.id.replace("-", "_").replace(".", "_")
            sink_active[sink.id] = {
                t: (
                    pulp.LpVariable(  # type: ignore[reportUnknownMemberType]
                        f"sink_active_{safe_sink}_{t}", cat="Binary"
                    )
                    if excess_pv_flags[t] and _sink_price_ok(sink, t)
                    else 0
                )
                for t in range(T)
            }

        # Sink binaries are deliberately NOT hourly-blocked: build #9 solved the
        # live model with per-slot custom_entity binaries on ALL T slots, and the
        # flagged+price-ok restriction above already makes this model strictly
        # smaller. Hour-tying the sinks held the villavagn AC off until the hour
        # boundary when the SoC gate opened mid-hour (per-slot gate at the
        # soc_above_threshold constraint below is endogenous — it cannot key the
        # groups), a live-config behavior change vs build #9.

        # Objective Function Terms
        total_cost: list[Any] = []

        # Penalty constants
        # Near-hard: penalised below the per-state floor (min_soc, or the initial
        # SoC inside the recovery window). The BMS is the hard floor.
        MIN_SOC_PENALTY = 1000.0
        MAX_SOC_PENALTY = 1000.0  # Soft constraint - prefer to stay below max_soc
        EXPORT_FLOOR_PENALTY = 1000.0  # Soft constraint - don't export below floor
        BOOST_REWARD_SEK = config.excess_pv_reward_sek_per_kwh
        # Target penalty comes from config (derived from risk_appetite in pipeline)
        target_soc_penalty = config.target_soc_penalty_sek
        curtailment_penalty = config.curtailment_penalty_sek
        LOAD_SHEDDING_PENALTY = 10000.0
        IMPORT_BREACH_PENALTY = 5000.0
        inverted_grid_slots = 0

        for t in range(T):
            s: Any = slots[t]
            h: float = slot_hours[t]

            # Water heating load for this slot (kWh) — sum across all per-device heaters
            # Includes both normal and boost heating
            water_load_kwh: Any = (
                pulp.lpSum(
                    (
                        water_heat[heater.id][t]
                        + (water_boost[heater.id][t] if heater.id in water_boost else 0)
                    )
                    * heater.power_kw
                    * h
                    for heater in water_heaters
                )
                if water_enabled
                else 0
            )

            # Boost constrained to excess PV slots only, gated by SoC threshold
            if water_enabled and boost_enabled:
                for heater in water_heaters:
                    if heater.id not in water_boost:
                        continue
                    if not excess_pv_flags[t]:
                        prob += water_boost[heater.id][t] == 0
                    else:
                        prob += water_boost[heater.id][t] <= soc_above_threshold[t]
                        # 2026-08-10: heat and boost drive the SAME physical element —
                        # they can never both be on. Without this, the energy balance
                        # charged 2x power_kw in double-on slots (both binaries at 1)
                        # while result extraction reported power once: ~5 kWh/day of
                        # hidden phantom load the LP paid for but no one could see.
                        prob += (  # type: ignore[operator]
                            water_heat[heater.id][t] + water_boost[heater.id][t] <= 1
                        )
                        total_cost.append(
                            -BOOST_REWARD_SEK * water_boost[heater.id][t] * heater.power_kw * h
                        )

            # Sink ladder: gate each rung on the shared SoC threshold and pay a
            # soft priority-graded reward — rung i earns reward*(1 - i*EPS) per
            # kWh, so under scarce surplus the solver fills earlier rungs first
            # and under abundant surplus all rungs run. Off-flag / price-gated
            # slots hold constant-0 entries, so no gate constraint is needed there.
            for rung, sink in enumerate(sinks):
                sink_var: Any = sink_active[sink.id][t]
                if isinstance(sink_var, int):
                    continue
                prob += sink_var <= soc_above_threshold[t]
                sink_reward = BOOST_REWARD_SEK * (1.0 - rung * SINK_PRIORITY_EPSILON)
                total_cost.append(-sink_reward * sink_var * sink.power_kw * h)

            # SoC threshold gate (after soc[t] is defined via battery dynamics).
            # Placed here so soc[t] is available, then linked to boost/custom above.
            # M-free formulation: soc[t] >= threshold * b — b=1 forces SoC above the
            # threshold, b=0 is vacuous (soc >= 0). Tighter than the old
            # capacity-sized big-M, whose loose relaxation let fractional binaries
            # harvest the boost reward almost for free at the root node (a major
            # driver of CBC's weak bound / long solves). Only emitted for slots
            # where the gating binary exists (excess-PV flagged).
            if any_sink_active and excess_pv_flags[t]:
                threshold_kwh = config.capacity_kwh * config.excess_pv_soc_threshold_percent / 100.0
                prob += soc[t] >= threshold_kwh * soc_above_threshold[t]  # type: ignore[operator]

            # Per-device EV constraints
            for charger in plugged_chargers:
                d = charger.id
                # Energy coupling: binary ON/OFF at max power
                prob += ev_energy[d][t] == ev_charge[d][t] * charger.max_power_kw * h

                # Deadline constraint: zero charging after deadline
                if charger.deadline is not None and s.end_time > charger.deadline:
                    prob += ev_energy[d][t] == 0.0

                # Grid-only constraint: EV cannot charge from battery discharge
                prob += ev_energy[d][t] <= grid_import[t] + s.pv_kwh + 1e-6

            # any_ev_charging[t] linking constraints
            if ev_any_enabled:
                for charger in plugged_chargers:
                    d = charger.id
                    prob += any_ev_charging[t] >= ev_charge[d][t]
                prob += any_ev_charging[t] <= pulp.lpSum(ev_charge[d][t] for d in ev_charge)
                # Discharge blocking: block when any charger active
                M_discharge = config.max_discharge_power_kw * h
                prob += discharge[t] <= (1 - any_ev_charging[t]) * M_discharge

            # Total EV energy in this slot (sum across all plugged-in chargers)
            total_ev_energy_t: Any = (
                pulp.lpSum(ev_energy[d][t] for d in ev_energy) if ev_any_enabled else 0.0
            )

            # Energy Balance Constraint (water, EV, and sink-ladder loads added to demand side)
            sink_load_kwh: Any = (
                pulp.lpSum(sink_active[sk.id][t] * sk.power_kw * h for sk in sinks)
                if sinks
                else 0.0
            )

            # Deferrable household loads running this slot (energy split evenly
            # across the block's slots), added to the demand side.
            deferrable_load_kwh_t: Any = (
                pulp.lpSum(
                    _defl_run_expr(load.id, t) * defl_energy_per_slot[load.id] * slot_share[t]
                    for load in scheduled_defl
                )
                if scheduled_defl
                else 0.0
            )

            prob += (
                s.load_kwh
                + water_load_kwh
                + total_ev_energy_t
                + sink_load_kwh
                + deferrable_load_kwh_t
                + charge[t]
                + grid_export[t]
                + curtailment[t]
                == s.pv_kwh + discharge[t] + grid_import[t] + load_shedding[t]
            )
            # Curtailment can only discard PV. Without this bound the balance lets
            # it absorb imported or discharged energy ("import and dump" at
            # negative prices); found by the independent plan validator.
            prob += curtailment[t] <= max(0.0, s.pv_kwh)

            # DC PV charge bounds (pv_split only). Both keep charge_pv = 0 feasible
            # WITHOUT restricting any other variable, so the split is a pure
            # relaxation of the legacy model (never a worse plan):
            #  * part of the total charge;
            #  * at most the hybrid inverter's share of the PV that is NOT curtailed:
            #    charge_pv <= frac * (pv - curtailment), i.e. curtailment is assumed
            #    to hit both inverters pro rata. This implies charge_pv <= frac * pv
            #    and charge_pv + curtailment <= pv, so curtailed PV is never also
            #    stored and the DC credit can only ever land on real (uncurtailed)
            #    PV — never on grid import or battery discharge. (A stricter
            #    "hybrid strings curtailed first" bound, frac*pv - curtailment, would
            #    cap curtailment itself at the hybrid share when charge_pv = 0, and
            #    its max(0, .) form needs a binary per slot.)
            if pv_split:
                hybrid_frac = (
                    config.hybrid_pv_fraction if config.hybrid_pv_fraction is not None else 1.0
                )
                prob += charge_pv[t] <= charge[t]
                prob += charge_pv[t] <= hybrid_frac * (max(0.0, s.pv_kwh) - curtailment[t])

            # Per-device block start detection (task 2.7)
            if water_enabled:
                for heater in water_heaters:
                    d = heater.id
                    if d in water_start:
                        if t == 0:
                            prob += water_start[d][t] == water_heat[d][t]
                        else:
                            prob += water_start[d][t] >= water_heat[d][t] - water_heat[d][t - 1]

            # Per-device mid-block locking (task 2.8)
            if water_enabled:
                for heater in water_heaters:
                    d = heater.id
                    if heater.force_on_slots:
                        for t_idx in heater.force_on_slots:
                            if 0 <= t_idx < T:
                                prob += water_heat[d][t_idx] == 1

            # Battery Dynamics Constraint
            stored_in: Any = charge[t] * config.charge_efficiency
            if pv_split:
                cpv_t: Any = charge_pv[t]
                stored_in = (charge[t] - cpv_t) * config.charge_efficiency + cpv_t * pv_charge_eff
            prob += soc[t + 1] == soc[t] + stored_in - discharge[t] / (
                config.discharge_efficiency if config.discharge_efficiency > 0 else 1.0
            )

            # Power Limits
            max_chg_kwh: float = config.max_charge_power_kw * h
            max_dis_kwh: float = config.max_discharge_power_kw * h

            prob += charge[t] <= max_chg_kwh
            prob += discharge[t] <= max_dis_kwh

            if config.max_export_power_kw is not None:
                prob += grid_export[t] <= config.max_export_power_kw * h

            if config.max_import_power_kw is not None:
                prob += grid_import[t] <= config.max_import_power_kw * h

            # Shared-feed ceilings. The solver sees ONE net node, so without this it
            # co-schedules loads that share a sub-panel whose capacity their sum
            # exceeds — measured at the reference site: spa 7.8 A + villavagn tank 6.7 A on the
            # same villavagn L2, 14.2 A against a 10 A guard. A POWER bound (kW), not
            # energy, so no *h: the feed limits instantaneous draw, not the slot total.
            for _grp in config.load_groups:
                _terms: list[Any] = []
                for _m in _grp.members:
                    if _m in water_heat:
                        _wh = next((x for x in water_heaters if x.id == _m), None)
                        if _wh is not None:
                            _terms.append(water_heat[_m][t] * _wh.power_kw)
                            if _m in water_boost:
                                _terms.append(water_boost[_m][t] * _wh.power_kw)
                    elif _m in ev_charge:
                        _ev = next((x for x in plugged_chargers if x.id == _m), None)
                        if _ev is not None:
                            _terms.append(ev_charge[_m][t] * _ev.max_power_kw)
                if _terms:
                    prob += pulp.lpSum(_terms) <= _grp.max_power_kw  # type: ignore[operator]

            # Inverter AC output limit: battery discharge shares the hybrid inverter's AC bus
            # with that inverter's OWN PV. On a multi-inverter site, PV on a separate
            # AC-coupled inverter (e.g. Fronius) does NOT consume the hybrid inverter's
            # headroom, so subtract only the hybrid inverter's share of PV
            # (hybrid_pv_fraction); None => all PV (legacy single-inverter behaviour).
            if config.max_inverter_ac_kw is not None:
                inverter_ac_kwh = config.max_inverter_ac_kw * h
                hybrid_pv_kwh = s.pv_kwh * (
                    config.hybrid_pv_fraction if config.hybrid_pv_fraction is not None else 1.0
                )
                # Conservative when charge_pv > 0: PV stored DC->DC never reaches the
                # AC bus, so the real headroom is larger. Deliberately left as is (a
                # charge_pv term here would couple charge and discharge in one slot).
                prob += discharge[t] <= max(0.0, inverter_ac_kwh - hybrid_pv_kwh)

            # Soft Grid Import Limit
            if config.grid_import_limit_kw is not None:
                limit_kwh: float = config.grid_import_limit_kw * h
                prob += grid_import[t] <= limit_kwh + import_breach[t]

            # Rev E4: Strict Export Toggle
            if not config.enable_export:
                prob += grid_export[t] == 0
            elif (
                s.import_price_sek_kwh
                - (s.export_price_sek_kwh - config.export_threshold_sek_per_kwh)
                + 2.0 * GRID_FLOW_EPSILON_SEK_PER_KWH
                <= 0.0
            ):
                # Inverted slot: an import->export loop would be profitable, so the
                # epsilon below cannot prevent it. Pick one grid direction.
                grid_dir_export: Any = pulp.LpVariable(f"grid_dir_export_{t}", cat="Binary")
                m_exp = (
                    config.max_export_power_kw * h
                    if config.max_export_power_kw is not None
                    else max(0.0, s.pv_kwh) + max_dis_kwh
                )
                m_imp = (
                    config.max_import_power_kw * h
                    if config.max_import_power_kw is not None
                    else 1000.0 * h
                )
                prob += grid_export[t] <= m_exp * grid_dir_export
                prob += grid_import[t] <= m_imp * (1 - grid_dir_export)
                inverted_grid_slots += 1

            # Export floor SoC constraint (big-M formulation)
            if export_floor_active:
                M_export = (
                    config.max_export_power_kw
                    if config.max_export_power_kw is not None
                    else config.max_discharge_power_kw
                ) * h
                prob += grid_export[t] <= M_export * is_exporting[t]
                prob += soc[t + 1] >= (
                    export_floor_kwh * is_exporting[t]
                    + floor_kwh[t + 1] * (1 - is_exporting[t])
                    - export_floor_violation[t]
                )

            # Ramping Constraints
            # In kW (net energy / planned hours): identical to the old energy-delta
            # form on a uniform grid, but a short in-progress slot 0 (or a coarse-tail
            # boundary) no longer reads as a phantom power step.
            if t > 0:
                prob += (charge[t] - discharge[t]) / h - (
                    charge[t - 1] - discharge[t - 1]
                ) / slot_hours[t - 1] == ramp_up[t] - ramp_down[t]
            else:
                prob += ramp_up[t] == 0
                prob += ramp_down[t] == 0

            # Objective Terms
            # Wear cost modeling: Apply 50% of config value per action (charge OR discharge)
            # so that a full cycle (charge + discharge) costs exactly config.wear_cost_sek_per_kwh
            slot_wear_cost: Any = (charge[t] + discharge[t]) * config.wear_cost_sek_per_kwh * 0.5
            slot_import_cost: Any = grid_import[t] * s.import_price_sek_kwh
            effective_export_price: float = (
                s.export_price_sek_kwh - config.export_threshold_sek_per_kwh
            )
            slot_export_revenue: Any = grid_export[t] * effective_export_price
            # Tie-breaker against simultaneous import+export (see
            # GRID_FLOW_EPSILON_SEK_PER_KWH). Objective only: reported cost unchanged.
            slot_grid_flow_cost: Any = (
                grid_import[t] + grid_export[t]
            ) * GRID_FLOW_EPSILON_SEK_PER_KWH
            slot_ramping_cost: Any = (ramp_up[t] + ramp_down[t]) * config.ramping_cost_sek_per_kw
            slot_curtailment_cost: Any = curtailment[t] * curtailment_penalty
            slot_shedding_cost: Any = load_shedding[t] * LOAD_SHEDDING_PENALTY
            slot_import_breach_cost: Any = import_breach[t] * IMPORT_BREACH_PENALTY

            # NOTE: Rev K20 stored_energy_cost was removed - it incorrectly made
            # charging unprofitable by adding cost on discharge without offsetting
            # credit on charge. The terminal_value and wear_cost are sufficient
            # for arbitrage decisions.

            slot_ev_cost: float = 0.0  # EV incentive handled in aggregate objective below

            total_cost.append(
                slot_import_cost
                - slot_export_revenue
                + slot_grid_flow_cost
                + slot_wear_cost
                + slot_ramping_cost
                + slot_curtailment_cost
                + slot_shedding_cost
                + slot_import_breach_cost
                + slot_ev_cost
            )

            # Soft Min/Max SoC Constraints
            prob += soc[t] >= floor_kwh[t] - soc_violation[t]
            prob += soc[t] <= max_soc_kwh + soc_overshoot[t]

        if inverted_grid_slots:
            logger.info(
                "Kepler: %d slot(s) with export price >= import price; grid-direction "
                "binary added to stop a fictional import->export loop",
                inverted_grid_slots,
            )

        # Terminal constraints
        prob += soc[T] >= floor_kwh[T] - soc_violation[T]
        prob += soc[T] <= max_soc_kwh + soc_overshoot[T]

        # Deferrable-load deadline penalty (tardiness). A run that starts at slot
        # s finishes at s+N-1; slots beyond the deadline are penalised. Because
        # the lateness of each candidate start is a constant, this stays linear.
        for load in scheduled_defl:
            # A priority-bearing load prices its deadline via the WTP urgency ramp
            # (added below), so skip the legacy tardiness penalty to avoid double-counting.
            if config.load_priority_enabled and load.id in config.load_priorities:
                continue
            n = defl_n[load.id]
            deadline = load.deadline_slot if load.deadline_slot is not None else (T - 1)
            penalty = (
                config.deferrable_hard_deadline_penalty_sek
                if load.deadline_hard
                else config.deferrable_soft_deadline_penalty_sek
            )
            if penalty > 0:
                total_cost.append(
                    penalty
                    * pulp.lpSum(
                        defl_start[load.id][s] * max(0, (s + n - 1) - deadline)
                        for s in defl_valid[load.id]
                    )
                )

        # Load-priority WTP credit (flag-gated). For each priority-bearing deferrable
        # load, running it in slot t earns a credit = WTP(t) * energy_slot, where
        # WTP(t) = base + rank_epsilon + urgency(t); urgency ramps linearly from 0 at
        # the earliest start to urgency_wtp at the deadline. The credit is granted ONLY
        # when the load actually runs (multiplied by the linear run indicator), never
        # for exporting/curtailing, so it cannot distort those decisions. The solver
        # runs the load iff WTP(t) >= the marginal price — WTP is a reservation price.
        # All coefficients are Python constants, so the term is strictly linear (no new
        # variables, no MILP growth).
        if config.load_priority_enabled:
            for load in scheduled_defl:
                lp = config.load_priorities.get(load.id)
                if lp is None:
                    continue
                e_slot = defl_energy_per_slot[load.id]
                earliest = max(0, int(load.earliest_start_slot))
                deadline = load.deadline_slot if load.deadline_slot is not None else (T - 1)
                span = max(1, deadline - earliest)
                base = lp.base_wtp_sek_per_kwh + lp.rank_epsilon_sek_per_kwh
                for t in range(T):
                    ramp = min(1.0, max(0.0, (t - earliest) / span))
                    wtp_t = base + lp.urgency_wtp_sek_per_kwh * ramp
                    if wtp_t == 0.0:
                        continue
                    total_cost.append(-wtp_t * e_slot * _defl_run_expr(load.id, t))

        # Deferrable-load phase balancing (optional): penalise two same-phase
        # loads running concurrently, so large single-phase appliances spread out.
        if config.deferrable_phase_penalty_sek > 0 and len(scheduled_defl) >= 2:
            phase_groups: defaultdict[str, list[DeferrableLoadInput]] = defaultdict(list)
            for load in scheduled_defl:
                if load.phase:
                    phase_groups[str(load.phase)].append(load)
            for phase, loads in phase_groups.items():
                if len(loads) < 2:
                    continue
                safe_p = phase.replace("-", "_").replace(".", "_")
                for t in range(T):
                    overlap: Any = pulp.LpVariable(  # type: ignore[reportUnknownMemberType]
                        f"defl_phase_over_{safe_p}_{t}", lowBound=0
                    )
                    prob += overlap >= (  # type: ignore[operator]
                        pulp.lpSum(_defl_run_expr(load.id, t) for load in loads) - 1
                    )
                    total_cost.append(config.deferrable_phase_penalty_sek * overlap)

        # Phase-aware FUSE RELIEF (flag-gated, default OFF). Not an economics term:
        # Swedish settlement meters net all three phases momentarily (STAFS 2022:9),
        # so per-phase import costs nothing on the invoice — the original form of
        # this term priced it at the import price anyway, which double-charged
        # ordinary net import (every all-phases-in-deficit slot summed to exactly
        # the net import, re-priced on top of slot_import_cost above).
        #
        # What imbalance DOES burn is main-fuse headroom, in amps. Under balanced
        # inverter supply (pv + discharge - charge)/n, the heavy phase still draws
        # max(0, load*f_p - supply/n) from the grid; extra discharge shaves real
        # current off it. So we price only the portion ABOVE phase_relief_start_a,
        # at phase_relief_sek_per_a_h — zero for a comfortably balanced house, and
        # a steep incentive to discharge when one phase nears the fuse. Each pi var
        # is minimised (positive objective coeff) so it settles at its true
        # max(0, ...) lower bound. Charge is subtracted from supply so the solver
        # cannot fake phase coverage via a free charge+discharge cycle.
        if config.phase_aware_enabled and (
            config.phase_load_profile or config.phase_load_fractions
        ):
            # Per-device phase allocation: planned EV / water-heater energy lands
            # 1/len(phases) on each listed phase, evenly when a device has none.
            # Only once SOME device (or a phase-known fixed load) declares phases —
            # without any, the rows stay exactly the base-load-only form. Pure
            # coefficients on existing variables: no new rows, no new vars.
            phase_devices_on: bool = (
                any(wh.phases for wh in water_heaters)
                or any(c.phases for c in plugged_chargers)
                or any(sl.phased_load_kwh for sl in slots)
            )
            static_keys, static_fracs = _phase_fraction_items(config.phase_load_fractions)
            # Volts -> kV, so A * kV * h = kWh. 230 V reproduces the old 0.23 exactly.
            kv_pa: float = (config.phase_nominal_voltage_v or 230.0) / 1000.0
            for t in range(T):
                s_pa: Any = slots[t]
                keys: list[str] = static_keys
                fracs: list[float] | None = None
                if config.phase_load_profile is not None:
                    keys, fracs = _phase_fraction_items(
                        config.phase_load_profile.get(s_pa.start_time.hour)
                    )
                if fracs is None:
                    keys, fracs = static_keys, static_fracs
                if not fracs:
                    continue
                n_ph = len(fracs)
                # Planned hours (partial slot 0 = remaining time), the same basis
                # as slot 0's scaled load/pv: the full slot length would hand slot 0
                # a full-slot ampere allowance against a fraction of its energy.
                h_pa: float = slot_hours[t]
                if h_pa <= 0.0:
                    continue
                # kWh a phase may draw this slot before the penalty starts: A * V * h.
                relief_kwh: float = config.phase_relief_start_a * kv_pa * h_pa
                # SEK per kWh above the threshold, from SEK per ampere-hour.
                relief_price: float = config.phase_relief_sek_per_a_h / kv_pa
                # Real balanced supply to the house = PV + battery discharge - battery
                # charge (charging consumes from the AC bus).
                supply_pa: Any = s_pa.pv_kwh + discharge[t] - charge[t]
                # (planned kWh expression, its most kWh this slot, its phases) for
                # every controllable device.
                dev_pa: list[tuple[Any, float, list[str]]] = []
                base_pa: float = s_pa.load_kwh
                known_pa: dict[str, float] = {}
                if phase_devices_on:
                    for wh in water_heaters:
                        wh_on: Any = water_heat[wh.id][t]
                        if wh.id in water_boost:
                            wh_on = wh_on + water_boost[wh.id][t]
                        e_wh = wh.power_kw * slot_hours[t]
                        dev_pa.append((wh_on * e_wh, e_wh, wh.phases))
                    for c in plugged_chargers:
                        dev_pa.append(
                            (ev_energy[c.id][t], c.max_power_kw * slot_hours[t], c.phases)
                        )
                    known_pa = {
                        str(k).upper(): float(v)
                        for k, v in cast("dict[str, Any]", s_pa.phased_load_kwh or {}).items()
                    }
                    base_pa = max(0.0, s_pa.load_kwh - sum(known_pa.values()))
                for k, f in enumerate(fracs):
                    key = keys[k]
                    dev_terms: list[Any] = []
                    # Upper bound of this phase's draw above the threshold (every
                    # device at full power, battery charging flat out, no discharge).
                    ub_pa: float = (
                        base_pa * f
                        + known_pa.get(key, 0.0)
                        - (s_pa.pv_kwh - config.max_charge_power_kw * slot_hours[t]) / n_ph
                        - relief_kwh
                    )
                    for expr, e_max, phs in dev_pa:
                        hits = [p for p in phs if p in keys]
                        share = (1.0 / len(hits) if key in hits else 0.0) if hits else 1.0 / n_ph
                        if share > 0.0:
                            dev_terms.append(expr * share)
                            ub_pa += e_max * share
                    # A row that cannot bind even at full device power keeps pi at 0
                    # either way; leaving the binaries out of it is exact and keeps
                    # them from coupling into rows that never matter (solve time).
                    if ub_pa <= 1e-9:
                        dev_terms = []
                    pi: Any = pulp.LpVariable(  # type: ignore[reportUnknownMemberType]
                        f"phase_over_{t}_{k}", lowBound=0.0
                    )
                    prob += (  # type: ignore[operator]
                        pi
                        >= base_pa * f
                        + known_pa.get(key, 0.0)
                        + pulp.lpSum(dev_terms)
                        - supply_pa / n_ph
                        - relief_kwh
                    )
                    total_cost.append(pi * relief_price)

        # Terminal SoC Target (BIDIRECTIONAL soft constraint)
        # Penalize both being UNDER target (risk) AND OVER target (missed discharge opportunity)
        target_soc_kwh: float = (
            config.target_soc_kwh if config.target_soc_kwh is not None else min_soc_kwh
        )

        # Terminal SoC Target (BIDIRECTIONAL soft constraint)
        # Penalize both being UNDER target (risk) AND OVER target (missed discharge opportunity)
        target_soc_kwh = config.target_soc_kwh if config.target_soc_kwh is not None else min_soc_kwh

        if config.target_soc_kwh is not None:
            # Under target: soc[T] >= target - under_violation
            prob += soc[T] >= target_soc_kwh - target_under_violation

            # Penalize UNDER target (important)
            total_cost.append(target_soc_penalty * target_under_violation)
        else:
            # If no target, we don't care where we end up (within min_soc limits)
            pass

        # Improvement B: continuous stored-energy value (Predbat-inspired).
        # Reward energy remaining at the END of the horizon at its expected forward
        # worth. Applied to soc[T] ONLY -> symmetric (no discharge penalty without an
        # offsetting charge credit), so unlike the removed K20 stored_energy_cost it
        # cannot distort mid-horizon cycling. Lets the planner hold cheaply-charged
        # energy for a genuinely more expensive period without a hard floor forcing
        # grid top-ups. Wear cost still discourages pointless churn.
        if config.battery_value_sek_per_kwh > 0:
            total_cost.append(-config.battery_value_sek_per_kwh * soc[T])

        # Unseen-price-day reserve: concave piecewise credit for energy above min_soc
        # at the horizon end (values non-increasing, so the LP fills the most
        # valuable segment first without binaries). soc_violation[T] keeps the row
        # feasible when soc[T] dips below min_soc; it costs 1000 SEK/kWh, far above
        # any segment value, so it is never inflated to earn credit.
        if config.terminal_value_segments:
            seg_terms: list[Any] = []
            seg_vars: list[Any] = []
            for k, (seg_kwh, seg_value) in enumerate(config.terminal_value_segments):
                if seg_kwh <= 0 or seg_value <= 0:
                    continue
                x = pulp.LpVariable(f"terminal_seg_{k}", lowBound=0.0, upBound=float(seg_kwh))
                seg_vars.append(x)
                seg_terms.append(float(seg_value) * x)
            if seg_vars:
                prob += pulp.lpSum(seg_vars) + min_soc_kwh <= soc[T] + soc_violation[T]
                total_cost.append(-pulp.lpSum(seg_terms))

        # EV departure targets: each grid kWh still missing at departure costs its penalty.
        for short, penalty in ev_departure_shortfall:
            total_cost.append(penalty * short)

        # EV start penalty: a fixed cost per charging start (see ev_start_vars above).
        for start_var in ev_start_vars:
            total_cost.append(config.ev_start_penalty_sek * start_var)

        # Rev // F51: Removed legacy EV target SoC constraint.
        # Replaced by Incentive Buckets in the objective function.

        # Water Heating Constraints — per-device (tasks 2.4-2.6)
        gap_violation_penalty: float = 0.0
        sorted_days: list[Any] = []  # Initialize to avoid unbound error
        # Build #16: collected per-slot anchor REWARD terms (negative cost) for heaters
        # whose previous-plan position survives the price-gate below. Added to the
        # objective next to the symmetry breaker. Empty => no anchor active.
        anchor_reward_terms: list[Any] = []
        if water_enabled:
            # Per-slot wall-clock accounting. The coarse tail makes the grid
            # non-uniform (15-min head + hourly tail); a single averaged slot
            # length credited fine slots 1.48x what they deliver and coarse
            # hours 2.7x less, stretched the 4 h spacing to 10 h on the tail,
            # and squeezed the block window in the head (live 2026-08-26).
            # H[k] = wall-clock hours from slot 0 up to (not incl.) slot k.
            H: list[float] = [0.0]
            for _h in slot_hours:
                H.append(H[-1] + _h)
            # Nominal slot length: a short in-progress slot 0 is not a grid quantum.
            h_unit: float = min(full_slot_hours) if full_slot_hours else 0.25

            # Flow formulation (water_heating.flow_formulation): one layer per water
            # DECISION unit — the hour group when hourly_blocks ties the slots of a
            # wall-clock hour together, the slot otherwise (coarse-tail slots are
            # hourly already). unit_of[t] = index of the unit holding slot t.
            unit_first: list[int] = []
            unit_of: list[int] = []
            if config.water_flow_formulation:
                for t in range(T):
                    same_hour: bool = (
                        config.water_hourly_blocks
                        and t > 0
                        and slots[t].start_time.replace(minute=0, second=0, microsecond=0)
                        == slots[t - 1].start_time.replace(minute=0, second=0, microsecond=0)
                    )
                    if not same_hour:
                        unit_first.append(t)
                    unit_of.append(len(unit_first) - 1)

            # Soft-cap overage price: just above the boost reward so reward-farming
            # beyond the cap nets negative per kWh, yet orders of magnitude below the
            # reliability floor (15-1000 SEK/kWh) and the WTP credits — comfort and
            # force_on run over the cap for pennies, phantom booking cannot.
            absorb_overage_penalty: float = max(0.05, config.excess_pv_reward_sek_per_kwh * 1.2)

            # Build day → slot indices map (shared across all devices, global deferral)
            slots_by_day: defaultdict[Any, list[int]] = defaultdict(list)
            defer_hours: float = config.defer_up_to_hours
            for t in range(T):
                dt: Any = slots[t].start_time
                bucket_date: Any = dt.date()
                if defer_hours > 0 and dt.hour < defer_hours:
                    bucket_date = bucket_date - timedelta(days=1)
                slots_by_day[bucket_date].append(t)
            sorted_days = sorted(slots_by_day.keys())

            for heater in water_heaters:
                d = heater.id

                # Constraint 1: Per-device, per-day daily minimum (task 2.4)
                for i, day in enumerate(sorted_days):
                    day_slot_indices: list[int] = slots_by_day[day]
                    bucket_floor: float = heater.min_kwh_per_day
                    if i == 0:
                        # Floor deferral: the pipeline may hand bucket 0 a lower gross
                        # target. Clamped so it can only lower, never raise.
                        if heater.first_bucket_min_kwh is not None:
                            bucket_floor = min(bucket_floor, max(0.0, heater.first_bucket_min_kwh))
                        # First day: deduct per-device heated-today progress
                        day_min_kwh: float = max(0.0, bucket_floor - heater.heated_today_kwh)
                    else:
                        day_min_kwh = bucket_floor
                    if d in bathing_active:
                        # Bathing: the temperature model replaces the daily floor
                        # (and with it the WTP credit, gated on day_min_kwh > 0).
                        day_min_kwh = 0.0

                    if day_min_kwh > 0:
                        prob += (  # type: ignore[operator]
                            heater.power_kw
                            * pulp.lpSum(water_heat[d][t] * slot_hours[t] for t in day_slot_indices)
                            >= day_min_kwh - water_min_kwh_violation[d][i]
                        )

                    # 2026-08-10 absorption cap (SOFT): what the PLAN may book into this
                    # tank per day-bucket (heat + boost together) without paying overage.
                    # The solver has no tank model, and the boost reward (>= export price
                    # everywhere) otherwise pays it to "consume" 30+ kWh/day into tanks
                    # whose measured intake is ~4-5 kWh — phantom load that ate the whole
                    # modeled PV surplus, so the battery never charged.
                    #
                    # WHY SOFT (a hard cap failed adversarial review three ways):
                    #  - hourly_blocks quantizes heat to 4-slot hour groups, so a hard cap
                    #    raised to a slot-granular floor FORBIDS the next attainable group
                    #    and the comfort floor becomes unreachable at almost every replan;
                    #  - force_on slots misaligned with hour groups went hard INFEASIBLE
                    #    (no plan at all);
                    #  - a hard cap deleted boost outright instead of grounding it.
                    # The overage penalty is set just above the boost reward: farming the
                    # reward beyond the cap is unprofitable by construction (net < 0 per
                    # kWh), while the comfort floor (15-1000 SEK/kWh) and force_on run
                    # straight over it for pennies. The executor still commands the
                    # element in every planned slot and the hardware thermostat remains
                    # the physical guard.
                    #
                    # The DEMAND RATCHET lives in the adapter: cap includes
                    # absorbed_today x margin, so a big-draw day (measured absorption
                    # above trailing) EXPANDS the cap and boost turns profitable again
                    # within it — the tank's own measured intake is the probe, and the
                    # thermostat terminates the feedback loop physically.
                    if (
                        heater.absorb_cap_kwh_per_day is not None
                        and d in water_absorb_overage
                        and d not in bathing_active
                    ):
                        # Subtract measured same-bucket absorption from bucket 0 ONLY
                        # when the stats were measured in THIS bucket: a solve that
                        # crosses the 10:00 boundary must not charge the new day with
                        # the old day's absorption. None => legacy always-subtract.
                        stats_match_bucket: bool = (
                            heater.absorbed_bucket_date is None
                            or heater.absorbed_bucket_date == str(day)
                        )
                        if i == 0 and stats_match_bucket:
                            # First bucket: subtract the UNCLAMPED measured absorption
                            # (heated_today_kwh is clamped to min_kwh for the floor and
                            # would leave this too generous after a boost-heavy morning).
                            cap_remaining: float = max(
                                0.0,
                                heater.absorb_cap_kwh_per_day - heater.absorbed_today_kwh,
                            )
                        else:
                            cap_remaining = heater.absorb_cap_kwh_per_day
                        overage: Any = water_absorb_overage[d][i]
                        prob += (  # type: ignore[operator]
                            heater.power_kw
                            * pulp.lpSum(  # type: ignore[reportUnknownMemberType]
                                (water_heat[d][t] + (water_boost[d][t] if d in water_boost else 0))
                                * slot_hours[t]
                                for t in day_slot_indices
                            )
                            <= cap_remaining + overage
                        )
                        total_cost.append(absorb_overage_penalty * overage)

                    # Load-priority WTP credit (increment 2): a priority-bearing heater
                    # earns a credit for meeting its daily comfort need (min_kwh_per_day)
                    # at its reservation price, SATIATED at the need (served <= need) so it
                    # never over-heats. The legacy reliability penalty is suppressed for
                    # these heaters (in the objective below), so a low-priority heater
                    # (e.g. spa) skips when energy costs more than its WTP, while a
                    # high-WTP heater fills its need whenever the marginal price allows.
                    # served = min(heated, need); the credit is linear (no integer vars).
                    if (
                        config.load_priority_enabled
                        and d in config.load_priorities
                        and day_min_kwh > 0
                    ):
                        lp = config.load_priorities[d]
                        wtp_d = lp.base_wtp_sek_per_kwh + lp.rank_epsilon_sek_per_kwh
                        if wtp_d != 0.0:
                            safe_dp = d.replace("-", "_").replace(".", "_")
                            served: Any = pulp.LpVariable(  # type: ignore[reportUnknownMemberType]
                                f"wtp_served_{safe_dp}_{i}", lowBound=0.0
                            )
                            # served = min(heated, need): capped at the daily comfort need
                            # (satiation) and at the energy actually heated.
                            prob += served <= day_min_kwh  # type: ignore[operator]
                            prob += served <= (  # type: ignore[operator]
                                heater.power_kw
                                * pulp.lpSum(
                                    water_heat[d][t] * slot_hours[t] for t in day_slot_indices
                                )
                            )
                            total_cost.append(-wtp_d * served)

                # Constraint 2: Per-device soft block breaker (task 2.5).
                # Hours-based on the (possibly mixed) grid: for each start t, find
                # the smallest window whose wall-clock span EXCEEDS max_block_hours
                # and cap the ON-hours inside it (in h_unit quanta) at the span
                # budget. On a uniform grid this reduces exactly to the old
                # "max_block_slots+1 window <= max_block_slots" form, including
                # the floor-quantization of non-divisible max_block_hours.
                # Flow formulation: per unit, the block age from which each window
                # ending there is entirely ON (see add_water_flow).
                window_ages: list[list[int]] = [[] for _ in unit_first]
                # Bathing: no block-overshoot rows — a 5 h pre-bath heat is
                # legitimate and temp_max is the physical cap. Spacing and the
                # start penalty stay.
                if config.water_block_penalty_sek > 0 and d not in bathing_active:
                    eff_block_h: float = max(config.max_block_hours, h_unit)
                    e: int = 0
                    for t in range(T):
                        if e < t:
                            e = t
                        while e < T and H[e + 1] - H[t] <= eff_block_h:
                            e += 1
                        if e >= T:
                            break  # tail windows never exceed the span; same drop as before
                        # Count-based cap: the window [t, e] is the SMALLEST whose
                        # wall-clock span exceeds max_block_hours, so the only
                        # illegal pattern inside it is ALL slots ON (a contiguous
                        # run longer than the allowance). Cap the count at
                        # window-size-minus-one; every legal pattern fits exactly.
                        # An hours-weighted budget was tried first and brute-force
                        # review proved it charged legal boundary-straddling
                        # blocks ~12 SEK of phantom overshoot — enough to push
                        # heating into pricier hours and re-create the block walk.
                        # Uniform grids: byte-identical to the pre-2026-08-26
                        # max_block_slots formulation.
                        if config.water_flow_formulation:
                            window_ages[unit_of[e]].append(unit_of[e] - unit_of[t] + 1)
                            continue
                        prob += (  # type: ignore[operator]
                            pulp.lpSum(water_heat[d][j] for j in range(t, e + 1))
                            <= (e - t) + block_overshoot[d][t]
                        )

                # Constraint 3: Per-device hard spacing constraint (task 2.6).
                # Wall-clock lookback: a start at t requires every slot whose END
                # lies within min_spacing_hours before t's start to be OFF. On a
                # uniform grid with spacing a multiple of the slot length (every
                # production config) this is byte-equivalent to the old
                # slot-counted window; on the coarse tail the old count of 10
                # slots spanned 10 HOURS instead of the intended 4.
                spacing_units: list[int] = [0] * len(unit_first)
                if heater.min_spacing_hours > 0 and (
                    d in water_start or config.water_flow_formulation
                ):
                    lookbacks: list[list[int]] = []
                    lo: int = 0
                    for t in range(T):
                        while lo < t and H[t] - H[lo + 1] >= heater.min_spacing_hours:
                            lo += 1
                        lookbacks.append(list(range(lo, t)))
                    if config.water_flow_formulation:
                        # The same lookback, counted in units: a block starting in
                        # unit u needs every unit the lookback of its first slot
                        # touches to be OFF.
                        spacing_units = [
                            unit_of[t] - unit_of[lookbacks[t][0]] if lookbacks[t] else 0
                            for t in unit_first
                        ]
                    M: int = max(1, max((len(j) for j in lookbacks), default=1))
                    for t in range(1, T):
                        if config.water_flow_formulation:
                            break  # spacing is the F(k) start gate in the flow below
                        prob += (  # type: ignore[operator]
                            pulp.lpSum(water_heat[d][j] for j in lookbacks[t])
                            + water_start[d][t] * M  # type: ignore[operator]
                            <= M
                        )

                # Flow formulation: starts, spacing and overshoot for this heater in
                # one graph. water_start becomes the start-arc inflow (an expression
                # on the unit's first slot, 0 elsewhere) so the per-heater start
                # penalty waiver in the objective applies unchanged.
                if config.water_flow_formulation and (
                    heater.min_spacing_hours > 0
                    or config.water_block_start_penalty_sek > 0
                    or config.water_block_penalty_sek > 0
                ):
                    flow_starts, flow_overshoot_cost = add_water_flow(
                        prob,
                        d.replace("-", "_").replace(".", "_"),
                        [water_heat[d][t] for t in unit_first],
                        spacing_units,
                        window_ages,
                        config.water_block_penalty_sek,
                    )
                    total_cost.append(flow_overshoot_cost)
                    if heater.min_spacing_hours > 0 or config.water_block_start_penalty_sek > 0:
                        water_start[d] = dict.fromkeys(range(T), 0)
                        for u, t in enumerate(unit_first):
                            water_start[d][t] = flow_starts[u]

            # Spa bathing: temperature recursion driven by the heater's existing
            # binaries (heat + boost, the same expression its energy is priced by in
            # the balance). Continuous variables and soft rows only.
            for heater in water_heaters:
                d = heater.id
                if d not in bathing_active:
                    continue
                _spec = bathing_active[d]
                _on_terms: list[Any] = [
                    water_heat[d][t] + (water_boost[d][t] if d in water_boost else 0)
                    for t in range(T)
                ]
                _wmap = map_windows(_spec, slots, slot_hours)
                bathing_models[d] = build_bathing_model(
                    prob, heater, _spec, _on_terms, slot_hours, _wmap, total_cost
                )
                logger.info(
                    "Spa bathing model active for %s: T0=%.1f amb=%.1f C=%.3f k=%.4f "
                    "ready=%.1f floor=%.1f max=%.1f, %d window(s), ready states %s, "
                    "%d hold slot(s)",
                    d,
                    _spec.initial_temp_c,
                    _spec.ambient_c,
                    _spec.heat_capacity_kwh_per_c,
                    _spec.cooling_k_per_h,
                    _spec.ready_temp_c,
                    _spec.eco_floor_c,
                    _spec.temp_max_c,
                    len(_spec.windows),
                    _wmap.ready_state,
                    len(_wmap.hold_slots),
                )

            # Build #16: price-gated previous-plan anchor (the plan-stability root fix).
            # For each heater carrying an anchor (its previous-plan ON slots, already
            # wall-clock-mapped to this future_df by the pipeline), reward keeping the
            # block where it was — UNLESS a genuinely cheaper position exists.
            #
            # WHY it stops the walk: on a flat/degenerate price band many block positions
            # are within the solver's gapRel tolerance, so the time-boxed incumbent lands
            # on a different wall-clock hour each replan (the 1e-5 symmetry-breaker is
            # ~3000x too small to bite). The öre-scale anchor makes "stay put" strictly
            # cheaper among those tied positions, so the block holds.
            #
            # WHY it still relocates on a real price change: the PRICE-GATE below is
            # computed in Python from the import-price vector (deterministic, immune to
            # the 120s time-box). If the n cheapest slots beat the anchored slots by MORE
            # than the total bonus on offer, the anchor is DROPPED entirely for that
            # heater and the block moves freely.
            #
            # COLD-SHOWER SAFETY: this only ever adds a REWARD to water_heat[d][t]==1 at a
            # subset of slots. It cannot reduce the daily-minimum sum, so it NEVER lowers
            # day_min / touches the floor (kepler.py day_min_kwh above). It is strictly
            # below the WTP credit and reliability penalty, so real economics dominate.
            anchor_bonus: float = config.water_anchor_bonus_sek_per_slot
            if anchor_bonus > 0:
                # PV-AWARE effective cost of heating one slot's worth of energy at t:
                # PV surplus (pv - load) is consumed first at its opportunity cost (the
                # export price forgone), the remainder is grid import. This mirrors how
                # the objective actually prices a heating slot, so the gate does NOT
                # mis-judge the midday PV plateau — where import price is high but heating
                # is essentially free from surplus — as "expensive" and wrongly drop the
                # anchor there (that plateau is the DOMINANT walk regime). Deterministic
                # (pure Python), so immune to the 120s HiGHS time-box.
                def _slot_heat_cost(t: int, kwh: float) -> float:
                    surplus = max(0.0, slots[t].pv_kwh - slots[t].load_kwh)
                    pv_used = min(surplus, kwh)
                    grid = kwh - pv_used
                    return (
                        pv_used * slots[t].export_price_sek_kwh
                        + grid * slots[t].import_price_sek_kwh
                    )

                for heater in water_heaters:
                    d = heater.id
                    if not heater.anchor_on_slots:
                        continue
                    anchor_in: list[int] = sorted(t for t in heater.anchor_on_slots if 0 <= t < T)
                    if not anchor_in:
                        continue
                    # Per-slot energies: a coarse tail slot carries 4x a fine
                    # slot's energy, so both the anchored cost and the comparison
                    # must be energy-matched, not slot-count-matched.
                    slot_kwh_a: list[float] = [heater.power_kw * slot_hours[t] for t in range(T)]
                    unit_sorted: list[tuple[float, float]] = sorted(
                        (
                            (_slot_heat_cost(t, slot_kwh_a[t]) / slot_kwh_a[t], slot_kwh_a[t])
                            for t in range(T)
                            if slot_kwh_a[t] > 0
                        ),
                    )
                    # Gate each CONTIGUOUS block independently: one relocatable block
                    # must not drop the anchor for the others (nor couple a cross-day pair).
                    blocks: list[list[int]] = []
                    block: list[int] = [anchor_in[0]]
                    for t in anchor_in[1:]:
                        if t == block[-1] + 1:
                            block.append(t)
                        else:
                            blocks.append(block)
                            block = [t]
                    blocks.append(block)
                    for blk in blocks:
                        k = len(blk)
                        anchored_cost = sum(_slot_heat_cost(t, slot_kwh_a[t]) for t in blk)
                        block_energy: float = sum(slot_kwh_a[t] for t in blk)
                        # Energy-matched cheapest alternative: greedily take the
                        # cheapest unit-cost slots until the block's energy is
                        # covered, pro-rating the final slot. On a uniform grid
                        # this takes exactly k whole slots — identical to the old
                        # "k cheapest slot costs" comparison.
                        cheapest_cost = 0.0
                        remaining: float = block_energy
                        for unit_cost, kwh_avail in unit_sorted:
                            if remaining <= 1e-12:
                                break
                            take = min(kwh_avail, remaining)
                            cheapest_cost += unit_cost * take
                            remaining -= take
                        bonus_total = anchor_bonus * k
                        if anchored_cost - cheapest_cost > bonus_total:
                            logger.info(
                                "Plan-stability anchor DROPPED for %s block@slot%d: "
                                "anchored=%.3f vs cheapest=%.3f SEK (delta > bonus %.3f) "
                                "— price moved, block free to relocate",
                                d,
                                blk[0],
                                anchored_cost,
                                cheapest_cost,
                                bonus_total,
                            )
                            continue
                        # KEEP: reward staying ON at the anchored slots (negative cost).
                        anchor_reward_terms.append(
                            -anchor_bonus * pulp.lpSum(water_heat[d][t] for t in blk)
                        )
                        logger.info(
                            "Plan-stability anchor KEPT for %s block@slot%d: %d slots, "
                            "bonus %.3f/slot (anchored=%.3f vs cheapest=%.3f SEK)",
                            d,
                            blk[0],
                            k,
                            anchor_bonus,
                            anchored_cost,
                            cheapest_cost,
                        )

        # Effekttariff: monthly peak demand charge on the hourly-mean grid import
        # (timmedelvärde). One peak variable PER CALENDAR MONTH in the horizon: the
        # current month's is floored at the month-to-date baseline (staying under the
        # existing peak is free), later months start from zero (their billing resets).
        # The billed mean always divides by the FULL hour: the in-progress hour gets
        # its already-elapsed import injected as a constant (mid-hour replans would
        # otherwise both miss real peaks and hallucinate phantom ones), and a trailing
        # partial hour under-counts only its unknown remainder — which the next replan
        # re-prices with that import as elapsed/planned.
        peak_cost_term: Any = 0.0
        if config.peak_power_cost_sek_per_kw > 0.0 and T > 0:
            hour_slot_indices: dict[Any, list[int]] = defaultdict(list)
            for t in range(T):
                hour_slot_indices[
                    input_data.slots[t].start_time.replace(minute=0, second=0, microsecond=0)
                ].append(t)
            first_hour_key: Any = min(hour_slot_indices)
            months: dict[tuple[int, int], list[Any]] = defaultdict(list)
            for hour_key in hour_slot_indices:
                months[(hour_key.year, hour_key.month)].append(hour_key)
            horizon_month: tuple[int, int] = (first_hour_key.year, first_hour_key.month)
            peak_terms: list[Any] = []
            for month_key in sorted(months):
                month_baseline_kw: float = (
                    max(0.0, config.peak_power_baseline_kw) if month_key == horizon_month else 0.0
                )
                month_peak_kw: Any = pulp.LpVariable(
                    f"peak_import_kw_{month_key[0]}_{month_key[1]:02d}",
                    lowBound=month_baseline_kw,
                )
                for hour_key in months[month_key]:
                    hour_import: Any = pulp.lpSum(
                        grid_import[t] for t in hour_slot_indices[hour_key]
                    )
                    if hour_key == first_hour_key:
                        hour_import = hour_import + max(0.0, config.peak_hour_elapsed_import_kwh)
                    # full-hour billed mean: kWh in the clock hour <= peak_kw * 1h
                    prob += hour_import <= month_peak_kw  # type: ignore[operator]
                peak_terms.append(
                    config.peak_power_cost_sek_per_kw * (month_peak_kw - month_baseline_kw)
                )
            peak_cost_term = pulp.lpSum(peak_terms)

        # Terminal SoC Target (BIDIRECTIONAL soft constraint)
        # - min_soc violation: HARD penalty (1000 SEK/kWh)
        # - target violation: SOFT penalty (from config, derived from risk_appetite)
        #   * UNDER target: Risk penalty (configurable)
        #   * OVER target: Opportunity cost penalty (same as under)
        # - gap violation: SOFT comfort penalty (Rev K18)
        prob += (  # type: ignore[operator]
            pulp.lpSum(total_cost)
            + peak_cost_term
            + MIN_SOC_PENALTY * pulp.lpSum(soc_violation)
            + MAX_SOC_PENALTY * pulp.lpSum(soc_overshoot)
            + (
                EXPORT_FLOOR_PENALTY * pulp.lpSum(export_floor_violation[t] for t in range(T))
                if export_floor_active
                else 0.0
            )
            + gap_violation_penalty  # Deprecated in K16 (0.0)
            # Per-device block overshoot penalty (task 2.9)
            + (
                pulp.lpSum(block_overshoot[d][t] for d in block_overshoot for t in range(T))
                * config.water_block_penalty_sek
                if water_enabled
                else 0.0
            )
            # Per-device block start penalty (task 2.9)
            + (
                pulp.lpSum(
                    water_start[d][t]
                    # A STATIC-WTP heater prices its worth purely via its per-kWh credit;
                    # the flat block-start penalty (~3 SEK at comfort L3) exceeds a low
                    # tier's ENTIRE daily credit (0.4 WTP x 6 kWh = 2.4 SEK), silently
                    # turning "heats when energy is cheap/surplus" into "never heats".
                    # Waive it for those heaters — their WTP threshold already gates
                    # starts. Dynamic-percentile heaters keep it (consolidation within
                    # the cheap band is exactly what the penalty is for) — UNLESS they
                    # may skip a day. A may_skip_day heater has no reliability floor to
                    # force the need in, so its whole reason to heat is the WTP credit,
                    # and a flat 3 SEK start outweighs that credit whenever the margin
                    # is under ~0.75 SEK/kWh on a 4 kWh need. Live 2026-09-14: the spa
                    # (P30 WTP 2.0, may_skip_day) got no planned block for 48 h, then
                    # sat at 26 C while 10 kW exported at 1.77 — the same solver with
                    # the start waived heats 3.6 kWh in those surplus slots.
                    for d in water_start
                    if not (
                        config.load_priority_enabled
                        and d in config.load_priorities
                        and (
                            config.load_priorities[d].dynamic_percentile is None
                            or config.load_priorities[d].may_skip_day
                        )
                    )
                    for t in range(T)
                )
                * config.water_block_start_penalty_sek
                if water_enabled and water_start and config.water_block_start_penalty_sek > 0
                else 0.0
            )
            # Per-device symmetry breaker (task 2.9)
            + (
                pulp.lpSum(water_heat[d][t] * (t * 1e-5) for d in water_heat for t in range(T))
                if water_enabled
                else 0.0
            )
            # Build #16: price-gated previous-plan anchor reward (negative cost). Öre-scale
            # "stay put" bonus that beats the flat-band ties the 1e-5 term is too weak to
            # settle; already price-gated per heater above, so a genuine price change has
            # dropped it. Never touches the daily-minimum floor (reward-only).
            + (pulp.lpSum(anchor_reward_terms) if anchor_reward_terms else 0.0)
            # Per-device reliability penalties (task 2.9). A bathing heater needs no
            # mirror edit here: it has no floor row, so its violation vars stay 0.
            + (
                pulp.lpSum(
                    water_min_kwh_violation[d][i]
                    # A STATIC-WTP priority heater prices its comfort need purely via the WTP
                    # credit, so it's excluded from the legacy reliability penalty — that's
                    # what lets a low-priority heater (e.g. spa) skip a day when energy costs
                    # more than its WTP. A DYNAMIC-percentile heater (e.g. the VVB) KEEPS the
                    # reliability floor: its cap always leaves a cheap band each day, so the
                    # floor forces it to meet the daily minimum *in that cheap band* and it can
                    # never silently defer-forever / skip a day. (Belt-and-suspenders: the cap
                    # steers to the cheapest hours, the floor guarantees it actually heats.)
                    # may_skip_day breaks that coupling: a load can now track the market with a
                    # percentile AND still sit out a whole expensive period. Without it, giving
                    # the spa a percentile silently removed its right to skip and the floor
                    # forced 4 kWh into the 3.6 SEK evening peak (observed 2026-08-18).
                    for d in water_min_kwh_violation
                    if not (
                        config.load_priority_enabled
                        and d in config.load_priorities
                        and (
                            config.load_priorities[d].dynamic_percentile is None
                            or config.load_priorities[d].may_skip_day
                        )
                    )
                    for i in range(len(sorted_days))
                )
                * config.water_reliability_penalty_sek
                if water_enabled
                else 0.0
            )
            # Per-device incentive bucket values: subtract from objective (negative cost = gain)
            - (
                pulp.lpSum(
                    ev_bucket_charged[charger.id][i] * charger.incentive_buckets[i].value_sek
                    for charger in plugged_chargers
                    for i in range(len(charger.incentive_buckets or []))
                )
                if ev_any_enabled
                else 0.0
            )
        )

        # Solve — HiGHS first, CBC fallback, GLPK last resort
        import time

        build_start: float = time.time()
        # Solver setup is fast, but let's track the overhead of calling the solver command
        # Note: pulp.LpProblem construction happened above, so 'build_time' here is mostly
        # just the overhead of writing the LP file in prob.solve()

        # Effective solver budget/gap: kepler.solver config when set, else the

        # module defaults. Dumps record the effective value.

        _limit_s: float = config.solver_time_limit_s or SOLVER_TIME_LIMIT_S

        _gap_rel: float = config.solver_gap_rel or 0.01

        used_solver: str = "highs"
        # Per-attempt timer: solve_is_time_boxed, the SOLVER_TIMEOUT mapping and the
        # degraded-quality WARNING all reason about the solver that produced
        # prob.status, so they must see the LAST attempt's duration — not the
        # cumulative chain (a slow HiGHS malfunction followed by a fast proven GLPK
        # solve must not be labeled time-boxed). Reset AFTER constructing each
        # solver command: on hosts without highspy the exception comes from
        # pulp.HiGHS(...) itself and construction must not count against the clock.
        attempt_start: float = build_start
        try:
            # HiGHS FIRST (in-process highspy). Measured on the live 107-slot model:
            # proves optimality in ~13.6s SINGLE-threaded where CBC needs 12 threads
            # for 15.7s and can't prove in 120s on one thread — decisive on the
            # 2-vCPU production VM. `threads` is deliberately OMITTED: it makes no
            # measured difference for the HiGHS MIP search here, and HiGHS's
            # process-global scheduler returns kNotset (-> NotSolved) if a later
            # solve in the same process passes a DIFFERENT thread count.
            # Missing highspy => prob.solve raises PulpSolverError -> CBC below.
            _extra_opts: dict[str, Any] = dict(config.solver_highs_options or {})
            for _reserved in ("msg", "timeLimit", "gapRel", "threads"):
                if _reserved in _extra_opts:
                    # A collision raises TypeError inside this try, which the
                    # no-highspy except would swallow — silently demoting every
                    # solve to CBC. Use time_limit_s/gap_rel for these instead.
                    logger.warning(
                        "kepler.solver.highs_options: dropping reserved key %r "
                        "(use time_limit_s/gap_rel)",
                        _reserved,
                    )
                    _extra_opts.pop(_reserved)
            solver_cmd: Any = pulp.HiGHS(  # type: ignore[reportUnknownMemberType]
                msg=False,
                timeLimit=_limit_s,
                gapRel=_gap_rel,
                **_extra_opts,
            )
            attempt_start = time.time()
            prob.solve(solver_cmd)  # type: ignore[reportUnknownMemberType]
            _highs_duration: float = time.time() - attempt_start
            # Any NotSolved falls through to CBC — prob.solve does NOT raise for it.
            # A FAST NotSolved is a solver malfunction (e.g. the global-scheduler
            # thread mismatch, a load error). A SLOW NotSolved is a real no-incumbent
            # timeout; before 2026-07-22 it skipped the fallback and went straight to
            # the SOLVER_TIMEOUT mapping — the 2026-07-15 freeze ran 7 h on a stale
            # plan that way. CBC is the weaker solver on this box, so it is a safety
            # net, not a rescue: its incumbent still passes the comfort-floor
            # tripwire below, so worst case remains "keep the previous plan", never
            # a garbage plan shipped.
            if prob.status == pulp.LpStatusNotSolved:  # type: ignore[reportUnknownMemberType]
                if _highs_duration < 0.9 * _limit_s:
                    raise RuntimeError(
                        f"HiGHS returned NotSolved in {_highs_duration:.1f}s "
                        f"(<0.9x budget) — treating as solver malfunction"
                    )
                logger.warning(
                    "HiGHS found NO incumbent within its %ds budget (%.1fs) — "
                    "retrying with CBC as a safety net",
                    _limit_s,
                    _highs_duration,
                )
                raise RuntimeError(
                    f"HiGHS no-incumbent timeout ({_highs_duration:.1f}s of "
                    f"{_limit_s}s) — retrying with CBC"
                )
        except Exception as highs_exc:
            # Expected on hosts without highspy — INFO, not WARNING.
            logger.info("HiGHS unavailable or failed (%s) — solving with CBC", highs_exc)
            used_solver = "cbc"
            try:
                # CBC before GLPK. GLPK-first caused the 2026-07-05 cold-tank
                # incident: on the grown model (~3.4k vars) GLPK hit its 30 s
                # ceiling every single run and returned an incumbent with ZERO
                # water heating while reporting "Optimal" — silently shipping
                # garbage plans. pulp's bundled CBC is a far stronger MILP solver.
                # GLPK stays as the last resort for images where the bundled CBC
                # binary can't run.
                # Generous limit: we replan every 15 min — a 2-min solve is
                # acceptable, a silently-degraded plan is not. gapRel lets CBC stop
                # at a proven 1%-of-optimal bound instead of chasing the last
                # epsilon. threads: the bundled CBC honors it (measured 4.3x with
                # 8 threads); on a 1-2 vCPU box it is harmless.
                solver_cmd = pulp.PULP_CBC_CMD(
                    msg=False,
                    timeLimit=_limit_s,
                    gapRel=_gap_rel,
                    threads=max(1, os.cpu_count() or 1),
                )
                attempt_start = time.time()
                prob.solve(solver_cmd)  # type: ignore[reportUnknownMemberType]
            except Exception:
                used_solver = "glpk"
                solver_cmd = pulp.GLPK_CMD(msg=False, timeLimit=_limit_s)
                attempt_start = time.time()
                prob.solve(solver_cmd)  # type: ignore[reportUnknownMemberType]

        solve_end: float = time.time()

        # Extract Results
        status: str = pulp.LpStatus[prob.status]  # type: ignore[index]
        is_optimal: bool = status == "Optimal"

        # Log Performance Metrics
        # solve_duration covers ONLY the final solver attempt (the one that produced
        # prob.status); total_duration covers the whole fallback chain including the
        # LP-write overhead inside prob.solve().
        solve_duration: float = solve_end - attempt_start
        total_duration: float = solve_end - build_start
        # Count stats
        var_count: int = len(prob.variables())  # type: ignore[reportUnknownMemberType,arg-type]
        const_count: int = len(prob.constraints)  # type: ignore[reportUnknownMemberType,arg-type]

        # A solve that consumed (almost) the whole time budget returned whatever
        # incumbent it had — possibly far from optimal — even when the status reads
        # "Optimal" (GLPK notoriously does this). Never let that pass silently: the
        # 2026-07-05 incident shipped zero-water plans for hours this way.
        if solve_duration >= 0.9 * _limit_s:
            logger.warning(
                "Kepler solve consumed %.1fs of its %ds budget — plan quality may be "
                "degraded (status: %s). Consider a stronger solver or smaller model.",
                solve_duration,
                _limit_s,
                status,
            )

        # "Optimal" from PuLP does NOT mean proven optimal (see solve_is_time_boxed).
        # A time-boxed incumbent may be arbitrarily bad — the trivial "heat nothing"
        # plan is always feasible and is what both the 2026-07-05 GLPK incident and
        # early CBC incumbents ship. Domain tripwire: a sane plan never violates the
        # water comfort floors (they carry water_reliability_penalty_sek ~1000/kWh),
        # so an incumbent that does is garbage — reject it and keep the last good
        # plan rather than shipping cold showers. An incumbent that PASSES the
        # tripwire is economically slightly degraded (~1-3 SEK/day measured) but
        # qualitatively sound: ship it, honestly labeled.
        # getattr: sol_status is standard PuLP, but test doubles / exotic wrappers
        # may lack it — default to "proven" (old behavior) rather than false-flag.
        _sol_status: int = int(getattr(prob, "sol_status", _LP_SOLUTION_OPTIMAL))  # type: ignore[arg-type]
        # Spa bathing heaters whose time-boxed incumbent misses a window by more
        # than physics alone forces (see below): flagged on the BathingReport.
        bathing_unproven_c: dict[str, float] = {}
        if solve_is_time_boxed(is_optimal, _sol_status, used_solver, solve_duration, _limit_s):  # type: ignore[arg-type]
            floor_violation_kwh: float = 0.0
            for d in water_min_kwh_violation:
                if (
                    config.load_priority_enabled
                    and d in config.load_priorities
                    and (
                        config.load_priorities[d].dynamic_percentile is None
                        or config.load_priorities[d].may_skip_day
                    )
                ):
                    # Static-WTP and may_skip_day heaters may legitimately skip a
                    # day. MUST mirror the objective's exemption at the reliability
                    # penalty exactly: 2026-08-26 the tripwire lacked may_skip_day,
                    # so the spa's correctly-skipped 4 kWh floor in two later day
                    # buckets read as an 8 kWh comfort violation and five valid
                    # time-boxed plans were thrown away between 04:25 and 05:35.
                    continue
                # A bathing heater needs no mirror edit: it has no floor row, so its
                # violation vars are unconstrained and stay 0.
                for i in range(len(sorted_days)):
                    _v: Any = pulp.value(water_min_kwh_violation[d][i])  # type: ignore[arg-type]
                    if _v is not None:
                        floor_violation_kwh += max(0.0, float(_v))  # type: ignore[arg-type]
            if floor_violation_kwh > 0.5:
                logger.error(
                    "Kepler returned a time-boxed incumbent that violates the water "
                    "comfort floors by %.2f kWh — rejecting the plan (executor keeps "
                    "the previous one).",
                    floor_violation_kwh,
                )
                _dump_path = _dump_failed_solve_instance(
                    input_data,
                    config,
                    reason="tripwire_comfort_floor_violation",
                    status=str(status),  # type: ignore[reportUnknownArgumentType]
                    sol_status=_sol_status,
                    used_solver=used_solver,
                    solve_duration_s=solve_duration,
                    chain_duration_s=total_duration,
                    extra={"floor_violation_kwh": round(floor_violation_kwh, 2)},
                )
                raise PlannerError(
                    code=PlannerErrorCode.SOLVER_TIMEOUT,
                    details={
                        "solver_status": status,
                        "solve_duration_s": round(solve_duration, 3),
                        "chain_duration_s": round(total_duration, 3),
                        "reason": "time-boxed incumbent violates water comfort floors",
                        "floor_violation_kwh": round(floor_violation_kwh, 2),
                        "dump_path": _dump_path,
                    },
                )
            # Spa bathing: a time-boxed incumbent that misses a bath by more than
            # pure physics forces is FLAGGED, never rejected. Comfort is soft here,
            # and "unavoidable" (element on from now, alone) ignores the model's own
            # hard limits — a load-group cap, a co-member's force_on or its 1000
            # SEK/kWh floor — so a proven-optimal shortfall can read as "avoidable";
            # rejecting kept the previous plan on every replan until the window
            # passed (2026-11-16 review, e1/e2/e4 repros). The water comfort-floor
            # tripwire above stays the only plan-rejecting check.
            for _bd, _bm in bathing_models.items():
                _avoidable = avoidable_shortfall_c(build_report(_bm, slot_hours))
                if _avoidable > BATHING_TRIPWIRE_C:
                    bathing_unproven_c[_bd] = round(_avoidable, 2)
                    logger.warning(
                        "Kepler time-boxed incumbent misses a %s bath by %.2f degC more "
                        "than the element alone forces (gap unproven; a load-group cap "
                        "or co-member may force it) - shipping it flagged",
                        _bd,
                        _avoidable,
                    )
            status = f"{status} (time-boxed incumbent, gap unproven)"
            logger.warning(
                "Kepler hit its %ds budget and returned an UNPROVEN incumbent "
                "(passed the comfort-floor tripwire). Shipping it labeled '%s'; "
                "objective may be a few SEK/day off optimal.",
                _limit_s,
                status,
            )

        if not is_optimal:
            # Next to the dump directory (data/ in production), never the working
            # directory (the repo root in tests and dev runs).
            _debug_lp: Path = solver_dump_dir().parent / "kepler_debug.lp"
            try:
                _debug_lp.parent.mkdir(parents=True, exist_ok=True)
                prob.writeLP(str(_debug_lp))  # type: ignore[reportUnknownMemberType]
                logger.warning("Solver failed: %s. LP written to %s", str(status), _debug_lp)  # type: ignore[reportUnknownArgumentType]
            except OSError as exc:
                logger.warning("Solver failed: %s. Could not write debug LP: %s", str(status), exc)  # type: ignore[reportUnknownArgumentType]

            # Persist the exact failing instance BEFORE it is discarded with the
            # error, so it can be replayed offline (see _dump_failed_solve_instance).
            _fail_dump_path = _dump_failed_solve_instance(
                input_data,
                config,
                reason="not_optimal",
                status=str(status),  # type: ignore[reportUnknownArgumentType]
                sol_status=_sol_status,
                used_solver=used_solver,
                solve_duration_s=solve_duration,
                chain_duration_s=total_duration,
                extra={"var_count": var_count, "const_count": const_count},
            )

            # Map PuLP status to structured PlannerError. solve_duration_s is the
            # final attempt only; chain_duration_s is the whole fallback chain.
            details = {
                "solver_status": str(status),
                "solve_duration_s": round(solve_duration, 3),
                "chain_duration_s": round(total_duration, 3),
                "dump_path": _fail_dump_path,
            }
            if prob.status == pulp.LpStatusInfeasible:  # type: ignore[reportUnknownMemberType,reportAttributeAccessIssue]
                raise PlannerError(code=PlannerErrorCode.SOLVER_INFEASIBLE, details=details)
            elif solve_duration >= 0.95 * _limit_s:
                # Solvers check the clock between nodes and exit just UNDER the
                # limit (119.939s of 120) — a >= limit comparison never fires.
                raise PlannerError(code=PlannerErrorCode.SOLVER_TIMEOUT, details=details)
            elif prob.status == pulp.LpStatusUndefined:  # type: ignore[reportUnknownMemberType,reportAttributeAccessIssue]
                raise PlannerError(code=PlannerErrorCode.SOLVER_UNDEFINED, details=details)
            else:
                # A fast NotSolved that survived the whole fallback chain used to
                # slip through here and return a KeplerResult with EMPTY slots
                # (empirically reproduced) — the executor would happily act on a
                # plan that schedules nothing. Fail loud instead. Unconditional
                # else: also catches LpStatusUnbounded and any future status, so
                # no non-optimal outcome can ship an empty plan silently
                # (details carries solver_status for diagnosis).
                raise PlannerError(code=PlannerErrorCode.SOLVER_UNDEFINED, details=details)  # type: ignore[reportUnknownArgumentType]

        result_slots: list[KeplerResultSlot] = []
        final_total_cost: float = 0.0

        if is_optimal:
            for t in range(T):
                s: Any = slots[t]
                h: float = slot_hours[t]

                c_val: float | None = pulp.value(charge[t])  # type: ignore[assignment]
                d_val: float | None = pulp.value(discharge[t])  # type: ignore[assignment]
                i_val: float | None = pulp.value(grid_import[t])  # type: ignore[assignment]
                e_val: float | None = pulp.value(grid_export[t])  # type: ignore[assignment]
                soc_val: float | None = pulp.value(soc[t + 1])  # type: ignore[assignment]
                cpv_raw: float | None = 0.0
                if pv_split:
                    cpv_raw = pulp.value(charge_pv[t])  # type: ignore[assignment]
                cpv_val: float = max(0.0, float(cpv_raw)) if cpv_raw is not None else 0.0
                if c_val is not None:
                    cpv_val = min(cpv_val, max(0.0, c_val))  # strip solver noise above charge

                # Per-device water heating results (task 2.10)
                water_heater_results: dict[str, float] = {}
                total_water_kw: float = 0.0
                water_heating_boost: dict[str, bool] = {}
                if water_enabled:
                    for heater in water_heaters:
                        d_wh = heater.id
                        w_val: float | None = pulp.value(water_heat[d_wh][t])  # type: ignore[assignment]
                        b_val: float | None = (
                            pulp.value(water_boost[d_wh][t])  # type: ignore[assignment]
                            if d_wh in water_boost
                            else None
                        )
                        device_kw: float = (
                            heater.power_kw if w_val is not None and w_val > 0.5 else 0.0
                        )
                        # Boost is active when boost variable is on (even if normal is also on)
                        is_boost: bool = b_val is not None and b_val > 0.5
                        if is_boost:
                            device_kw = heater.power_kw
                            water_heating_boost[d_wh] = True
                        water_heater_results[d_wh] = device_kw
                        total_water_kw += device_kw
                w_kw: float = total_water_kw  # aggregate (backward compat)
                # Spa bathing: end-of-slot predicted temperature per bathing heater.
                water_heater_temp_c: dict[str, float] = {}
                for _bd, _bm in bathing_models.items():
                    _tv: float | None = pulp.value(_bm.temp[t + 1])  # type: ignore[assignment]
                    if _tv is not None:
                        water_heater_temp_c[_bd] = float(_tv)

                # Per-device EV charging results
                ev_charger_results: dict[str, float] = {}
                total_ev_kw: float = 0.0
                for charger in plugged_chargers:
                    d = charger.id
                    ev_val: float | None = pulp.value(ev_energy[d][t])  # type: ignore[assignment]
                    device_kw: float = ev_val / h if ev_val is not None and h > 0 else 0.0
                    ev_charger_results[d] = device_kw
                    total_ev_kw += device_kw
                ev_kw = total_ev_kw

                # Per-device deferrable-load results
                deferrable_load_results: dict[str, float] = {}
                total_defl_kw: float = 0.0
                for load in scheduled_defl:
                    run_val: float | None = pulp.value(_defl_run_expr(load.id, t))  # type: ignore[assignment]
                    device_kw = (
                        defl_energy_per_slot[load.id] * slot_share[t] / h
                        if run_val is not None and run_val > 0.5 and h > 0
                        else 0.0
                    )
                    deferrable_load_results[load.id] = device_kw
                    total_defl_kw += device_kw

                # Per-sink ladder results (first sink mirrored into the legacy
                # custom_entity_active flag for old consumers).
                sink_states: dict[str, bool] = {}
                for sink in sinks:
                    _sink_var: Any = sink_active[sink.id][t]
                    if isinstance(_sink_var, int):
                        sink_states[sink.id] = False
                    else:
                        _sink_val: float | None = pulp.value(_sink_var)  # type: ignore[assignment]
                        sink_states[sink.id] = _sink_val is not None and _sink_val > 0.5

                wear: float = (
                    (c_val + d_val) * config.wear_cost_sek_per_kwh * 0.5
                    if c_val is not None and d_val is not None
                    else 0.0
                )
                cost: float = (
                    (i_val * s.import_price_sek_kwh) - (e_val * s.export_price_sek_kwh) + wear
                    if i_val is not None and e_val is not None
                    else 0.0
                )
                final_total_cost += cost

                result_slots.append(
                    KeplerResultSlot(
                        start_time=s.start_time,
                        end_time=s.end_time,
                        charge_kwh=c_val,  # type: ignore[arg-type]
                        charge_pv_kwh=cpv_val,
                        discharge_kwh=d_val,  # type: ignore[arg-type]
                        grid_import_kwh=i_val,  # type: ignore[arg-type]
                        grid_export_kwh=e_val,  # type: ignore[arg-type]
                        soc_kwh=soc_val,  # type: ignore[arg-type]
                        cost_sek=cost,
                        import_price_sek_kwh=s.import_price_sek_kwh,
                        export_price_sek_kwh=s.export_price_sek_kwh,
                        water_heat_kw=w_kw,
                        water_heater_results=water_heater_results,
                        water_heating_boost=water_heating_boost,
                        custom_entity_active=(
                            sink_states.get(sinks[0].id, False) if sinks else False
                        ),
                        sink_states=sink_states,
                        ev_charge_kw=ev_kw,
                        ev_charger_results=ev_charger_results,
                        deferrable_load_kw=total_defl_kw,
                        deferrable_load_results=deferrable_load_results,
                        # Only a partial slot 0 differs from its wall-clock
                        # length; None keeps every other slot (and the coarse-tail
                        # split, which re-times members) on start/end arithmetic.
                        duration_h=h if h != full_slot_hours[t] else None,
                        is_optimal=True,
                        water_heater_temp_c=water_heater_temp_c,
                    )
                )

            # Update the log with correct cost (since we calculated it in the loop)
            logger_perf = logging.getLogger("darkstar.performance")
            logger_perf.setLevel(logging.INFO)  # Ensure we see it
            logger_perf.info(
                "Kepler Solved: %d slots in %.3fs via %s (Vars: %d, Const: %d) | Cost: %.2f SEK",
                T,
                total_duration,
                used_solver,
                var_count,
                const_count,
                final_total_cost,
            )
            for short, _penalty in ev_departure_shortfall:
                _short_val = pulp.value(short) or 0.0  # type: ignore[arg-type]
                if _short_val > 1e-3:
                    logger.info(
                        "EV departure target short by %.2f grid kWh (%s)", _short_val, short.name
                    )

        bathing_reports: dict[str, BathingReport] = {}
        if is_optimal:
            for _bd, _bm in bathing_models.items():
                _rep = build_report(_bm, slot_hours)
                _rep.incumbent_unproven_shortfall_c = bathing_unproven_c.get(_bd)
                bathing_reports[_bd] = _rep
                logger.info(
                    "Spa bathing %s: ready T %s, shortfall %s (unavoidable %s), "
                    "hold %.2f degC-h, floor %.2f degC-h, overshoot %.2f degC",
                    _bd,
                    [None if v is None else round(v, 2) for v in _rep.window_ready_temp_c],
                    [None if v is None else round(v, 2) for v in _rep.window_shortfall_c],
                    [None if v is None else round(v, 2) for v in _rep.unavoidable_shortfall_c],
                    _rep.hold_shortfall_c_h,
                    _rep.floor_shortfall_c_h,
                    _rep.overshoot_c,
                )

        objective_cost: float | None = None
        if is_optimal:
            try:
                from typing import cast as _cast

                _obj_val = _cast("float | None", pulp.value(prob.objective))  # type: ignore[arg-type]
                objective_cost = float(_obj_val) if _obj_val is not None else None
            except (TypeError, ValueError):
                objective_cost = None

        # Opt-in instance collection (kepler.solver.dump_all_instances): keep the
        # newest N SUCCESSFUL instances too, so formulation/solver changes can be
        # A/B replayed on real data (failure dumps alone are the pathological tail).
        if is_optimal and config.solver_dump_all_instances > 0:
            _dump_failed_solve_instance(
                input_data,
                config,
                reason="ok",
                status=str(status),  # type: ignore[reportUnknownArgumentType]
                sol_status=_sol_status,
                used_solver=used_solver,
                solve_duration_s=solve_duration,
                chain_duration_s=total_duration,
                extra={
                    "var_count": var_count,
                    "const_count": const_count,
                    "objective_cost_sek": objective_cost,
                },
                prefix=_DUMP_PREFIX_OK,
                keep=config.solver_dump_all_instances,
            )

        return KeplerResult(
            slots=result_slots,
            total_cost_sek=final_total_cost,
            is_optimal=is_optimal,
            status_msg=status,
            objective_cost_sek=objective_cost,
            bathing_reports=bathing_reports,
        )
