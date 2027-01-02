"""
Kepler Solver Types

Type definitions for the Kepler MILP solver input/output.
Migrated from backend/kepler/types.py for the new planner package.
"""

from dataclasses import dataclass, field
from datetime import datetime

# Floor for the in-progress slot 0's planned duration (one minute). Keeps the
# model well-conditioned in the last seconds of a slot: kW = kWh / hours, and the
# ramp term divides by it. Upstream (ccb47c07) floors at 1 us; one minute bounds
# the 1/h coefficients at 60 while erring by at most a minute of headroom.
MIN_FIRST_SLOT_H = 1.0 / 60.0


@dataclass
class IncentiveBucket:
    """EV incentive bucket based on SoC threshold."""

    threshold_soc: float
    value_sek: float


@dataclass
class LoadGroup:
    """A shared supply that several controllable loads sit behind.

    The solver optimises against ONE net node and knows nothing about sub-panels, so
    it will happily co-schedule two loads that share a feed the sum of their power
    exceeds. Measured at the reference site: the spa (7.8 A) and the villavagn tank (6.7 A) both
    sit on the villavagn's L2 and together hit 14.2 A against a 10 A guard.

    members are device ids drawn from BOTH water_heaters and ev_chargers, so a group
    can cover a mixed feed. An unknown id is ignored (a heater may be disabled or
    absent this run) — silently, because a group is a safety bound, and one missing
    member must not drop the constraint for the rest.
    """

    id: str
    max_power_kw: float
    members: list[str] = field(default_factory=lambda: [])


@dataclass
class BathWindow:
    """One bathing window for a spa heater (spa bathing times, WP1).

    tz-aware in production (load_windows guarantees it); all-naive is accepted in
    tests. Kepler drops the whole BathingSpec when the awareness differs from the
    slots' (never a TypeError on comparison).
    """

    start: datetime  # window start
    end: datetime
    ready_by: datetime  # = start - ready_margin; the temperature target moment


@dataclass
class BathingSpec:
    """Temperature-state model for a spa heater (replaces daily-kWh economics).

    When set on a WaterHeaterInput (and valid), kepler adds a continuous Newtonian
    temperature recursion driven by the heater's existing binaries:
        T[t+1] = a*T[t] + (1-a)*ambient + (1-a)/(k*C)*P*on[t],   a = exp(-k*h_t)
    with soft (slack-priced) ready, in-window hold, eco-floor and temp_max rows. No
    new integer variables. The spa's daily kWh floor, absorb cap, WTP credit and
    block-overshoot rows are skipped for that heater.
    """

    initial_temp_c: float  # measured NOW (state 0 of the recursion)
    ambient_c: float  # scalar
    heat_capacity_kwh_per_c: float  # C
    cooling_k_per_h: float  # k
    ready_temp_c: float
    eco_floor_c: float
    temp_max_c: float
    windows: list[BathWindow] = field(default_factory=lambda: [])
    ready_shortfall_sek_per_c: float = 5.0  # per degC at ready_by
    hold_shortfall_sek_per_c_h: float = 5.0  # per degC-hour in window
    floor_shortfall_sek_per_c_h: float = 2.0  # per degC-hour below eco floor
    hold_tolerance_c: float = 1.0
    overshoot_penalty_sek_per_c: float = 10.0  # soft cap above temp_max_c


@dataclass
class WaterHeaterInput:
    """Per-device water heater input for the Kepler MILP solver."""

    id: str
    power_kw: float
    min_kwh_per_day: float
    max_hours_between_heating: float
    min_spacing_hours: float
    force_on_slots: list[int] | None = None
    heated_today_kwh: float = 0.0
    # Build #16 plan-stability anchor: the solver-slot indices where THIS heater was
    # planned ON in the previous schedule, mapped to the CURRENT future_df by
    # wall-clock time (so the same clock hour maps to the correct new index every
    # replan). Rewards keeping the block where it was (see
    # water_anchor_bonus_sek_per_slot) to kill the degenerate-tie "block walk" on
    # flat price bands. None/empty => no anchor (first plan, or the price-gate in the
    # pipeline dropped it because a genuinely cheaper position exists). NEVER feeds the
    # daily-minimum floor — it only settles ties among equally-cheap positions.
    anchor_on_slots: list[int] | None = None
    # 2026-08-10 absorption cap: the most energy the PLAN may book into this tank per
    # day-bucket (heat + boost together). This is NOT a comfort limit and NOT a lid on
    # opportunistic top-ups — the executor still commands the element during every
    # planned surplus slot and the tank's own thermostat remains the physical guard.
    # It exists because the solver has no tank model: with an uncapped boost reward
    # (1.0 SEK/kWh > export everywhere) the LP happily "consumed" 30+ kWh/day into a
    # 195+40 L tank pair whose real absorption is ~4-5 kWh/day, and that phantom load
    # ate the entire modeled PV surplus — so the battery never charged and nights ran
    # on imports. None => no cap (fail-open to pre-2026-08 behavior).
    absorb_cap_kwh_per_day: float | None = None
    # UNCLAMPED measured kWh absorbed so far in the CURRENT day-bucket, for cap
    # accounting only. Distinct from heated_today_kwh, which is deliberately clamped
    # to [0, min_kwh_per_day] for the cold-shower-safe reliability floor: after a
    # boost-heavy morning the clamped value under-reports absorption and would leave
    # the first bucket's cap too generous.
    absorbed_today_kwh: float = 0.0
    # ISO date of the day-bucket absorbed_today_kwh was measured in. The solver only
    # subtracts it from bucket 0 when the dates MATCH: stats are fetched at
    # initial-state time, and a solve that crosses the 10:00 bucket boundary would
    # otherwise charge the NEW day with the OLD day's absorption (over-tight cap for
    # one cycle). None => legacy behavior (always subtract).
    absorbed_bucket_date: str | None = None
    # GROSS floor for the FIRST day-bucket only (same units as min_kwh_per_day: kepler
    # still subtracts heated_today_kwh). None => min_kwh_per_day applies, as always.
    # Set by the pipeline's floor deferral (planner/water_floor_deferral.py) when a
    # small end-of-bucket residual may wait for the next bucket. Clamped to
    # [0, min_kwh_per_day] in the solver, so it can only ever LOWER bucket 0 and can
    # never touch a later bucket.
    first_bucket_min_kwh: float | None = None
    # Grid phases this heater draws on, normalised to "A"/"B"/"C" (config:
    # water_heaters[].phase_map). Only read by the fuse-relief rows: planned energy is
    # split 1/len(phases) onto each listed phase. EMPTY = unknown => even split.
    phases: list[str] = field(default_factory=lambda: [])
    # Spa bathing times: temperature-state model. None => legacy daily-kWh mode,
    # byte-identical LP. Attached by the pipeline after config_to_kepler_config.
    bathing: BathingSpec | None = None


@dataclass
class EVDepartureTarget:
    """Soft "energy in the car by departure" goal for one EV (default: none).

    The solver adds ONE continuous shortfall slack per target (no binaries):
    grid energy charged in slots that END by ``deadline`` plus the slack must cover
    ``(target_soc - current_soc) x capacity / charge_efficiency``. Each kWh of slack
    costs ``shortfall_penalty_sek_per_kwh`` — read it as "the most I will pay per
    grid kWh to have the car at target by then". It coexists with penalty_levels:
    the ladder still caps how much the car may take in total, so a target above the
    top band can only be partly met (the remainder is a constant penalty).
    """

    deadline: datetime
    target_soc_percent: float
    shortfall_penalty_sek_per_kwh: float


@dataclass
class EVChargerInput:
    """Per-device EV charger input for the Kepler MILP solver."""

    id: str
    max_power_kw: float
    battery_capacity_kwh: float
    current_soc_percent: float
    plugged_in: bool
    deadline: datetime | None
    incentive_buckets: list[IncentiveBucket] = field(default_factory=lambda: [])
    # Grid -> car efficiency (charger + on-board losses). Energy delivered INTO the
    # car is grid energy x this, so SoC goals (incentive buckets, departure targets)
    # need more grid energy than their SoC span. 1.0 = legacy (no losses modelled).
    charge_efficiency: float = 1.0
    departure_targets: list[EVDepartureTarget] = field(default_factory=lambda: [])
    # Grid phases this charger draws on, normalised to "A"/"B"/"C" (config:
    # ev_chargers[].phase_map, else the same-id executor.ev_surplus charger's
    # phase_map). Only read by the fuse-relief rows. EMPTY = unknown => even split.
    phases: list[str] = field(default_factory=lambda: [])
    # True when the car is drawing power at planning time, so carrying on in the
    # first slot is not priced as a new charging start (ev_start_penalty_sek).
    charging_now: bool = False


@dataclass
class DeferrableLoadInput:
    """Per-device deferrable household load (dishwasher, washing machine, ...).

    Represents a single *pending* run: a non-interruptible, contiguous block of
    ``duration_slots`` slots that must run once within the planning horizon,
    consuming ``energy_kwh`` total, ideally finishing by ``deadline_slot``.
    Only loads with a pending run should appear in the solver input.
    """

    id: str
    energy_kwh: float
    duration_slots: int
    earliest_start_slot: int = 0
    # Finish-by slot index (inclusive). None = end of horizon.
    deadline_slot: int | None = None
    # True => deadline strongly enforced (high tardiness penalty); False => soft
    # "cheapest within window" (moderate penalty, economics may run late).
    deadline_hard: bool = True
    # Optional grid phase ("A"/"B"/"C") for phase-balancing (see phase penalty).
    phase: str | None = None


@dataclass
class ExcessPVSinkSpec:
    """One rung of the prioritized excess-PV sink ladder (solver view).

    Ladder order (the list index in ``KeplerConfig.excess_pv_sinks``) is the
    priority: earlier rungs earn a slightly higher per-kWh reward, so under
    scarce surplus the solver fills them first. Only the fields the MILP needs
    live here — entity/actuation details stay executor-side.
    """

    id: str
    power_kw: float = 1.0
    # Optional export-price ceiling (SEK/kWh): the rung may only activate in slots
    # where export_price <= ceiling (incl. negative) — soak surplus locally only
    # when exporting pays little or nothing. None => no price gate.
    price_ceiling_sek_per_kwh: float | None = None
    enabled: bool = False


@dataclass
class LoadPriority:
    """Resolved per-load willingness-to-pay (WTP) parameters.

    Already merged from tier defaults + intra-tier rank + per-load overrides by the
    adapter, so the solver consumes pure numbers. The WTP is a reservation price
    (SEK/kWh): the load is worth running in a slot when its WTP for that slot meets
    or exceeds the slot's marginal energy price. ``base_wtp`` is the floor value at
    zero urgency; ``urgency_wtp`` is the additional WTP fully ramped in by the
    deadline/comfort gap (linear ramp), so a load tolerates progressively more
    expensive energy as its window closes. ``rank_epsilon`` is a tiny signed
    tiebreak (lower rank => slightly higher WTP) that breaks intra-tier ties
    deterministically without perturbing real economics.
    """

    tier_rank: int = 0
    base_wtp_sek_per_kwh: float = 0.0
    urgency_wtp_sek_per_kwh: float = 0.0
    rank_epsilon_sek_per_kwh: float = 0.0
    # Optional DYNAMIC cap: when set (0-100), base_wtp_sek_per_kwh is recomputed each plan
    # as this percentile of the rolling 24 h import-price distribution, instead of a fixed
    # SEK value. This keeps the load heating in the *relatively* cheapest hours on any day
    # (cheap, expensive, or flat) so it never starves on a uniformly-expensive day, while
    # still refusing that day's most expensive hours. None => use the static base value.
    dynamic_percentile: float | None = None
    # How many hours that percentile spans. None = 24. Clipped to the plan horizon,
    # which is all the planner has: unlike the executor it cannot look BACKWARDS, so a
    # longer ask simply uses the whole horizon (~31 h once tomorrow is published).
    # A comfort load that should sit out an expensive stretch wants more than a day —
    # at 24 h it merely picks the cheapest hours of an expensive day.
    dynamic_window_hours: float | None = None
    # May this load sit out a whole expensive PERIOD, not just place its need in the
    # cheap hours of each day? Exempts it from the reliability floor.
    #
    # Until now that permission was an accident of "dynamic_percentile is None": a
    # static-WTP load skipped, a percentile load did not. Setting a percentile on the
    # spa therefore silently REMOVED its right to skip, and the 15 SEK/kWh floor then
    # forced 4 kWh into the only hours left in the calendar day — the 3.6 SEK evening
    # peak, bought from the grid (observed 2026-08-18). The two properties are
    # independent and are now expressed independently.
    may_skip_day: bool = False


@dataclass
class KeplerConfig:
    """Configuration for the Kepler MILP solver."""

    capacity_kwh: float
    min_soc_percent: float
    max_soc_percent: float
    max_charge_power_kw: float
    max_discharge_power_kw: float
    charge_efficiency: float
    discharge_efficiency: float
    wear_cost_sek_per_kwh: float
    # Optional export limits (if any)
    max_export_power_kw: float | None = None
    max_import_power_kw: float | None = None
    max_inverter_ac_kw: float | None = (
        None  # Inverter AC output limit (PV + battery discharge combined)
    )
    # Fraction (0..1) of total PV that flows through the BATTERY (hybrid) inverter, used to size
    # the max_inverter_ac_kw discharge headroom. On a multi-inverter site only the hybrid
    # inverter's own PV competes with battery discharge for its AC bus; PV on a separate
    # AC-coupled inverter (e.g. Fronius) does not. None => treat all PV as on the hybrid
    # inverter (legacy single-inverter behaviour).
    hybrid_pv_fraction: float | None = None
    # Efficiency (0..1] for storing PV from the hybrid inverter's OWN DC strings. That
    # energy goes DC->DC into the battery without the inverter's AC->DC stage, so it
    # is stored more efficiently than grid/AC charging (charge_efficiency). When set
    # (and different from charge_efficiency) Kepler splits each slot's charge into a
    # DC-PV part (charge_pv, bounded by the hybrid share of PV, see hybrid_pv_fraction)
    # charged at this efficiency and the remainder at charge_efficiency. None =>
    # legacy single-efficiency model (all charge at charge_efficiency).
    pv_charge_efficiency: float | None = None
    target_soc_kwh: float | None = None  # Minimum SoC at end of horizon
    target_soc_penalty_sek: float = 0.0  # Set by pipeline (Safety Floor penalty)
    curtailment_penalty_sek: float = 0.0  # Penalty for wasting available solar power
    ev_start_penalty_sek: float = 0.0  # Cost per EV charging start (0 = disabled)
    ramping_cost_sek_per_kw: float = 0.0  # Penalty for power changes
    export_threshold_sek_per_kwh: float = 0.0  # Min spread to export
    grid_import_limit_kw: float | None = None  # Soft constraint
    # Effekttariff (monthly peak demand charge). When cost > 0 the solver adds a peak
    # variable over each clock-hour's MEAN grid import (Swedish "timmedelvärde" — what
    # the DSO actually bills) and pays cost_sek_per_kw for raising it above the
    # month-to-date baseline. Staying under the existing monthly peak is free, matching
    # how a demand tariff prices only new peaks.
    peak_power_cost_sek_per_kw: float = 0.0
    peak_power_baseline_kw: float = 0.0
    # kWh already imported in the in-progress clock hour BEFORE the horizon starts
    # (mid-hour replans). Injected into that hour's peak constraint so the billed
    # full-hour mean is priced correctly — without it a mid-hour replan both misses
    # real peaks (elapsed burst + planned import) and hallucinates phantom ones
    # (planned kWh divided by the covered fraction instead of the full hour).
    peak_hour_elapsed_import_kwh: float = 0.0
    # Per-device water heater inputs (replaces scalar water fields)
    water_heaters: list[WaterHeaterInput] = field(default_factory=lambda: [])
    # Shared-feed power ceilings (sub-panel / breaker groups). See LoadGroup.
    load_groups: list[LoadGroup] = field(default_factory=lambda: [])

    # Global water heating settings (apply to all heaters)
    water_heating_max_gap_hours: float = 0.0  # Threshold for gap penalty (0 = disabled)
    water_comfort_penalty_sek: float = 0.50  # Penalty per hour beyond gap threshold (deprecated)
    water_block_penalty_sek: float = 0.0  # Penalty per slot for overshooting block window
    water_reliability_penalty_sek: float = 0.0  # Penalty per day for missing daily minimum
    max_block_hours: float = 2.0  # Rev K24: Dynamic window size per comfort level (global)
    water_spacing_penalty_sek: float = (
        0.20  # DEPRECATED (PERF1): No longer used. Spacing is now a hard constraint per device.
    )
    water_block_start_penalty_sek: float = 0.0  # Penalty per block start (global)
    defer_up_to_hours: float = 0.0  # Allow heating until N hours into next day (global)
    # Build #16 plan-stability anchor bonus (SEK per solver slot). When > 0, each
    # water slot that was ON in the previous schedule (WaterHeaterInput.anchor_on_slots)
    # earns this bonus for staying ON — making "stay put" the tie-winner among
    # economically-equal block positions. Öre-scale by design: ABOVE the 1e-5
    # symmetry-breaker (so it actually bites, unlike that term) yet WELL BELOW the WTP
    # credit / reliability penalty (so real economics always dominate). The pipeline
    # ALSO price-gates the anchor (drops it when a candidate position beats the anchored
    # one by more than the total bonus), so a genuine price change still relocates a
    # not-yet-started block. 0.0 = disabled (unit-test default); the production adapter
    # turns it on.
    water_anchor_bonus_sek_per_slot: float = 0.0
    # PERF: tie water heat/boost binaries together within each wall-clock hour.
    # Kills the temporal near-symmetry (overnight cheap band, midday PV plateau)
    # that makes branch-and-bound explode — measured 8x faster solves for ~0.1%
    # objective cost on the live model. Off by default so unit tests keep exact
    # sub-hour semantics; the production adapter turns it on.
    water_hourly_blocks: bool = False
    # Arc-flow formulation of the per-heater start / spacing / block-overshoot rules
    # (water_heating.flow_formulation; see kepler.add_water_flow). Same cost for
    # every water pattern as the default rows, with a far tighter LP relaxation:
    # water_start and block_overshoot become flows on a small state graph built on
    # the water decision grid (hour groups with water_hourly_blocks). Off = the
    # model is exactly the pre-flag one.
    water_flow_formulation: bool = False

    # Rev E4: Export Toggle
    enable_export: bool = True  # If False, enforce 0 export

    # Export SoC Floor: minimum SoC required to allow grid export
    export_floor_soc_percent: float | None = None

    # EV Charging as deferrable load (per-device, multi-charger support)
    ev_chargers: list[EVChargerInput] = field(
        default_factory=lambda: []
    )  # Per-device EV charger inputs

    # Excess PV dispatch
    excess_pv_slots: list[bool] = field(
        default_factory=lambda: []
    )  # Per-slot flags: True if excess PV available
    excess_pv_sink: str = "disabled"  # water_heater_boost | custom_entity | disabled
    excess_pv_reward_sek_per_kwh: float = 0.5  # Reward for using excess PV at sink vs exporting
    excess_pv_soc_threshold_percent: float = 95.0  # Battery SoC % required before sink activates
    excess_pv_custom_entity_power_kw: float = 1.0  # Estimated power of custom entity (kW)
    # Independent opt-in for the custom-entity sink. When True it activates regardless
    # of excess_pv_sink, so it can coexist with the water_heater_boost sink (one `sink`
    # string can't select both). sink == "custom_entity" still implies this.
    excess_pv_custom_entity_enabled: bool = False
    # Optional export-price ceiling (SEK/kWh) for the custom-entity sink. When set, the
    # sink may only activate in slots where export_price <= ceiling — i.e. soak surplus
    # locally only when grid export pays little or nothing (incl. negative prices), and
    # sell it otherwise. None => no price gate (legacy behaviour). This is what makes the
    # villavagn-AC cooling sink fire on "low or minus price" rather than on any surplus.
    excess_pv_price_ceiling_sek_per_kwh: float | None = None
    # Prioritized excess-PV sink ladder (ordered: index = priority rung after the
    # water-heater boost). When non-empty this replaces the legacy scalar
    # custom-entity fields above; when empty the solver synthesizes a single rung
    # from them so old callers/configs behave byte-identically.
    excess_pv_sinks: list[ExcessPVSinkSpec] = field(default_factory=lambda: [])

    # Deferrable household loads (dishwasher, washing machine, ...)
    deferrable_loads: list[DeferrableLoadInput] = field(default_factory=lambda: [])
    # Tardiness penalty (SEK per slot finished after the deadline).
    deferrable_soft_deadline_penalty_sek: float = 30.0  # for soft "cheapest within X h"
    deferrable_hard_deadline_penalty_sek: float = 1000.0  # for hard "done by HH:MM"
    # Soft penalty (SEK per slot) for two deferrable loads running on the same
    # phase at the same time (0 = phase-balancing disabled).
    deferrable_phase_penalty_sek: float = 0.0

    # ---- Load priority / willingness-to-pay (WTP) layer (flag-gated, default OFF) ----
    # A unified tier+rank+time->WTP reservation-price model. When enabled, a load
    # that has a LoadPriority entry is run by the planner only while its WTP for the
    # slot meets the marginal energy price (cheap/surplus) — low-priority loads
    # (e.g. spa) defer or skip under scarcity, high-priority loads keep running, and
    # a linear urgency ramp pulls a load in before its deadline. When disabled (or
    # for any load without an entry) behaviour is byte-identical to before.
    load_priority_enabled: bool = False
    # Map of load id -> resolved LoadPriority. Empty => no WTP applied to any load.
    load_priorities: dict[str, LoadPriority] = field(default_factory=lambda: {})

    # ---- Phase-aware FUSE RELIEF (flag-gated, default OFF) ----
    # Repurposed 2026-08-20 (owner: "phase_aware borde bara vara ett verktyg for att
    # hjalpa till att fixa snedbelastning"). The original term priced per-phase import
    # at the import price, as if each phase were billed separately. Swedish settlement
    # meters net all three phases momentarily (STAFS 2022:9 2 kap. 7 §, confirmed by
    # Energimarknadsinspektionen), so that cost does not exist on the invoice here —
    # and the term double-priced ordinary net import on top of the objective's own
    # import cost, taxing night arbitrage charging and cheap-hour loads for nothing.
    #
    # What IS real about imbalance is the main fuse: a chronically heavy phase burns
    # headroom in AMPS regardless of billing. Extra balanced discharge shaves real
    # current off the heavy phase (supply/3 each). So the term now prices only the
    # heavy phase's grid current ABOVE a relief threshold, in SEK per ampere-hour —
    # zero when every phase is comfortably inside the fuse, steep enough to buy
    # discharge when one approaches it. No import-price coupling at all.
    #
    # Base load is split by the learned profile (phase_load_fractions/profile).
    # Solver-scheduled loads (EV per charger, water heaters incl. spa) enter the
    # same rows once ANY device declares phases (phase_map): 1/len(phases) on each
    # listed phase, an even split for devices without one. So relief can come from
    # MOVING a single-phase load off its phase's tight hours, not only discharge.
    # No device with phases => rows identical to the base-load-only form.
    phase_aware_enabled: bool = False
    # Start penalizing when a phase's grid draw exceeds this many amperes (~230 V).
    # Default 20 A leaves 5 A of margin on a 25 A main fuse.
    phase_relief_start_a: float = 20.0
    # Penalty per ampere-hour above the threshold. 2.0 makes ~1 kWh of extra
    # discharge (≈1.45 A off the heavy phase for an hour) worth ~2.9 SEK of relief —
    # comfortably above wear + terminal value, so the solver acts near the fuse and
    # only there.
    phase_relief_sek_per_a_h: float = 2.0
    # Line-to-neutral voltage converting amps <-> kWh in the relief rows
    # (load_balancing.nominal_voltage_v, else system.grid.nominal_voltage_v).
    phase_nominal_voltage_v: float = 230.0
    phase_load_fractions: dict[str, float] | None = None
    phase_load_profile: dict[int, dict[str, float]] | None = None

    # Improvement B (Predbat-inspired): continuous stored-energy value (SEK/kWh).
    # Rewards energy left in the battery at the END of the horizon at its expected
    # forward worth, applied to soc[T] ONLY. This is a terminal credit (symmetric:
    # no discharge cost without an offsetting charge credit), so unlike the removed
    # K20 term it cannot distort mid-horizon cycling. It softens the hard terminal
    # SoC floor: the floor stays as a low hard-safety reserve while this term makes
    # the economic "how much extra to keep" decision continuously. 0 = disabled.
    battery_value_sek_per_kwh: float = 0.0

    # Unseen-price-day reserve (kepler.unseen_price_reserve, opt-in; upstream
    # 894d6596 adapted). A concave piecewise terminal credit ON TOP of
    # battery_value: [(stored_kwh, extra_sek_per_kwh), ...] with non-increasing
    # values, sized from the ML price forecast for the 24 h after the horizon
    # (planner/strategy/unseen_price_reserve.py). Credits energy above min_soc at
    # soc[T]; continuous variables only. Empty = disabled.
    terminal_value_segments: list[tuple[float, float]] = field(default_factory=lambda: [])

    # Solver runtime knobs (kepler.solver: block in config.yaml). 0/None = the
    # module defaults (240 s / 0.01), so old dumps and configs are unchanged.
    solver_time_limit_s: float = 0.0
    solver_gap_rel: float = 0.0
    solver_highs_options: dict[str, float | int | bool | str] | None = None
    # kepler.solver.dump_all_instances: keep the newest N SUCCESSFUL solve instances
    # in data/solver_dumps/ (kepler_ok_*.json, same format as the failure dumps) for
    # offline A/B replay. 0 = off.
    solver_dump_all_instances: int = 0

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Rev F39: Validate battery configuration
        if self.capacity_kwh > 0:
            if self.max_charge_power_kw <= 0:
                raise ValueError(
                    f"Battery capacity is {self.capacity_kwh} kWh but max_charge_power_kw is {self.max_charge_power_kw}. Battery cannot charge!"
                )
            if self.max_discharge_power_kw <= 0:
                raise ValueError(
                    f"Battery capacity is {self.capacity_kwh} kWh but max_discharge_power_kw is {self.max_discharge_power_kw}. Battery cannot discharge!"
                )

        # Log actual values for debugging
        import logging

        logger = logging.getLogger("darkstar.kepler.config")
        logger.info(
            f"Kepler Config: capacity={self.capacity_kwh}kWh, charge={self.max_charge_power_kw}kW, discharge={self.max_discharge_power_kw}kW"
        )


@dataclass
class KeplerInputSlot:
    """Input data for a single time slot."""

    start_time: datetime
    end_time: datetime
    load_kwh: float
    pv_kwh: float
    import_price_sek_kwh: float
    export_price_sek_kwh: float
    # Part of load_kwh whose grid phase is KNOWN (fixed loads planned outside the
    # MILP with a phase_map, e.g. cyclic pumps): {"A": kWh, ...}. The fuse-relief
    # rows split only the remainder by the learned profile. None = nothing known.
    phased_load_kwh: dict[str, float] | None = None


@dataclass
class KeplerInput:
    """Complete input for a solver run."""

    slots: list[KeplerInputSlot]
    initial_soc_kwh: float
    # Hours left in slot 0 when planning starts mid-slot (kepler.partial_first_slot).
    # Every flow, limit and cost of slot 0 is planned over this one duration, and
    # the pipeline scales slot 0's PV/load forecast to the same share. None = the
    # full slot is available (legacy / boundary plan).
    first_slot_remaining_h: float | None = None


@dataclass
class KeplerResultSlot:
    """Solver output for a single time slot."""

    start_time: datetime
    end_time: datetime
    charge_kwh: float
    discharge_kwh: float
    grid_import_kwh: float
    grid_export_kwh: float
    soc_kwh: float
    cost_sek: float
    # Part of charge_kwh that is the hybrid inverter's own DC PV, stored at
    # KeplerConfig.pv_charge_efficiency (the rest at charge_efficiency). Always
    # 0.0 when the split is not modelled (pv_charge_efficiency unset).
    charge_pv_kwh: float = 0.0
    import_price_sek_kwh: float = 0.0
    export_price_sek_kwh: float = 0.0
    water_heat_kw: float = 0.0  # Aggregate water heating power (backward compat)
    water_heater_results: dict[str, float] = field(
        default_factory=lambda: {}
    )  # Per-device: heater_id -> kW
    ev_charge_kw: float = 0.0  # Aggregate EV charging power in this slot (backward compat)
    ev_charger_results: dict[str, float] = field(
        default_factory=lambda: {}
    )  # Per-device: charger_id -> kW
    water_heating_boost: dict[str, bool] = field(
        default_factory=lambda: {}
    )  # Per-device: heater_id -> boost active
    custom_entity_active: bool = False  # First-sink activation (backward compat mirror)
    sink_states: dict[str, bool] = field(
        default_factory=lambda: {}
    )  # Per-sink: sink_id -> active this slot
    deferrable_load_kw: float = 0.0  # Aggregate deferrable-load power this slot
    deferrable_load_results: dict[str, float] = field(
        default_factory=lambda: {}
    )  # Per-device: load_id -> kW
    # Hours the solver planned this slot over: the time left in an in-progress
    # slot 0, else the slot length. kW = kWh / duration_h. None = slot length.
    duration_h: float | None = None
    is_optimal: bool = True
    # Spa bathing: end-of-slot predicted temperature (degC) per bathing heater.
    water_heater_temp_c: dict[str, float] = field(default_factory=lambda: {})


@dataclass
class BathingReport:
    """Post-solve summary of a bathing heater's plan (one per active BathingSpec)."""

    heater_id: str
    # Predicted T at ready_by per BathingSpec.windows[i]; None = no target (dropped,
    # in progress or beyond the horizon).
    window_ready_temp_c: list[float | None]
    window_shortfall_c: list[float | None]  # ready slack per window; None = no target
    hold_shortfall_c_h: float = 0.0
    floor_shortfall_c_h: float = 0.0
    overshoot_c: float = 0.0
    # max(0, ready - max_reachable_temp_c(...)) from now to ready_by (pure Python).
    unavoidable_shortfall_c: list[float | None] = field(default_factory=lambda: [])
    # Set (degC) when the plan is a time-boxed incumbent whose worst ready shortfall
    # exceeds the element-alone unavoidable part by more than BATHING_TRIPWIRE_C:
    # it ships (comfort is soft), but nobody proved the shortfall is forced. None
    # when proven optimal or within tolerance.
    incumbent_unproven_shortfall_c: float | None = None


@dataclass
class KeplerResult:
    """Complete solver output."""

    slots: list[KeplerResultSlot]
    total_cost_sek: float
    is_optimal: bool
    status_msg: str
    solve_time_ms: float = 0.0
    # The FULL objective value the solver actually minimized (energy cost PLUS every
    # penalty/credit: deadlines, water comfort/reliability, WTP credits, peak charge,
    # slacks...). total_cost_sek is the energy-only recomputation (import - export +
    # wear); when the two diverge materially, penalty constants — not prices — shaped
    # the plan. Surfacing both makes that wedge visible instead of certifying
    # "optimal" against an objective the user never sees.
    objective_cost_sek: float | None = None
    # Spa bathing: heater_id -> report, only for heaters with an active BathingSpec.
    bathing_reports: dict[str, BathingReport] = field(default_factory=lambda: {})


def planned_slot_hours(
    slots: list[KeplerInputSlot], first_slot_remaining_h: float | None = None
) -> list[float]:
    """Per-slot planning durations (hours) — the ONE basis for kWh <-> kW.

    The wall-clock length of each slot, except that an in-progress slot 0 only
    has the time left in it (clamped to [MIN_FIRST_SLOT_H, slot length]). Kepler,
    the battery-only fallback and the plan validator all derive limits and
    balances from this list, so they cannot disagree about slot 0.
    """
    hours = [max((s.end_time - s.start_time).total_seconds() / 3600.0, 0.0) for s in slots]
    if hours and first_slot_remaining_h is not None and hours[0] > 0:
        hours[0] = min(hours[0], max(MIN_FIRST_SLOT_H, float(first_slot_remaining_h)))
    return hours
