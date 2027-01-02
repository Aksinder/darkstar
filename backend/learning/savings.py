"""No-battery counterfactual savings — the "did Darkstar actually earn money?" metric.

For every recorded slot we compare what the house ACTUALLY paid on the grid with what
the SAME house would have paid with the battery layer switched off:

    actual   = import_kwh * import_price - export_kwh * export_price
    house    = load_kwh + water_kwh + ev_charging_kwh + cyclic_kwh
    baseline = max(house - pv, 0) * import_price - max(pv - house, 0) * export_price

i.e. the baseline is a plain PV house: PV serves load first, any surplus exports, any
deficit imports — no battery arbitrage, no stored-solar time shifting. Note that
``SlotObservation.load_kwh`` is BASE load (the recorder subtracts water-heater and EV
energy before storing), so the counterfactual house must add those columns back to
consume the same whole-house energy the real house did. Since 2026-08-21 the recorder
also subtracts cyclic loads (pool pump, filter: config ``cyclic_loads``), so they are
added back too -- see ``house_kwh`` and ``attach_cyclic_kwh``.

Honesty notes (what this measures and what it does not):
- It measures the value of the BATTERY layer (arbitrage + stored-solar self-consumption)
  against the realized load/PV profile. Loads that Darkstar time-shifted (VVB, EV,
  appliances) appear at their shifted time in BOTH worlds, so scheduling value of
  load-shifting is NOT captured here — this is a floor, not the full story
  (see backend/learning/savings_loadshift.py for the load-shift streams).
- Slots without a recorded import price cannot be valued and are skipped; the summary
  reports coverage so a thin day can't masquerade as a bad day, and
  ``excluded_by_reason`` says how many slots each cause (``unpriced``,
  ``grid_unmeasured``) cost. ``degraded_by_flag`` counts the VALUED slots that carry
  a recorder data-quality flag (see ``DEGRADED_FLAGS``); those are still valued.
- It values grid CASH only. Energy still sitting in the battery at a window edge is not
  valued at all, so a partial window cut mid-cycle understates a charging day and
  overstates a draining one. ``compute_stored_energy_delta`` quantifies exactly that
  edge effect. It is applied to the TODAY sensor only and deliberately NOT folded into
  the 30-day figure, because over 30 days the effect self-cancels: measured over
  2026-08-03..09-02 the term is +2.87 SEK against +323.21 SEK of savings (0.9%), while
  on a single day it reaches +7.47 SEK and flips 2026-09-01 from -5.08 to +2.39.

INVARIANT — ``compute_savings`` is an exact per-slot sum and is therefore ADDITIVE over
any partition of slots: savings(A) + savings(B) == savings(A + B) for disjoint A, B
(measured residual 9e-13 SEK over 28 daily partitions). Do NOT "fix" the day boundary by
introducing a window-level term here — a window-weighted price is not additive, and that
is precisely the bug an earlier design of this feature would have shipped. The
inventory term lives in its own function, applied by the publisher to one window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True)
class SavingsSummary:
    """Aggregated actual-vs-baseline grid cost over a set of observed slots."""

    actual_cost_sek: float
    baseline_cost_sek: float
    savings_sek: float  # baseline - actual (positive = Darkstar saved money)
    n_slots: int  # observations considered
    n_priced_slots: int  # observations that carried an import price (valued)
    n_unpriced_slots: int = 0  # skipped: no import price
    n_grid_unmeasured_slots: int = 0  # skipped: priced, but the grid meter was unread
    # Valued slots per recorder quality flag (DEGRADED_FLAGS); a slot with two flags
    # counts under both.
    degraded_by_flag: dict[str, int] = field(default_factory=lambda: dict[str, int]())

    @property
    def coverage(self) -> float:
        """Fraction of slots that could be valued (0..1)."""
        return self.n_priced_slots / self.n_slots if self.n_slots else 0.0

    @property
    def excluded_by_reason(self) -> dict[str, int]:
        """Why slots were not valued: reason code -> slots (zero counts omitted)."""
        counts = {
            "unpriced": self.n_unpriced_slots,
            "grid_unmeasured": self.n_grid_unmeasured_slots,
        }
        return {reason: n for reason, n in counts.items() if n}


@dataclass(frozen=True)
class StoredEnergyDelta:
    """Value of the energy the battery GAINED (or lost) across a window.

    This is the edge term compute_savings cannot see: it books grid cash, so energy
    that entered the battery inside the window and has not come out yet reads as pure
    cost. Positive value_sek = the window ended holding energy that has already been
    paid for and will be earned back later.
    """

    net_stored_kwh: float  # efficiency-adjusted, slot-netted; + = ended holding more
    basis_sek_kwh: float | None  # source-cost of what went in; None when undeterminable
    value_sek: float  # net_stored_kwh * basis_sek_kwh, or 0.0 when basis is None
    charge_kwh: float  # netted inflow = the basis denominator
    n_slots: int  # observations considered
    n_battery_slots: int  # observations where BOTH flow columns were measured

    @property
    def battery_coverage(self) -> float:
        """Fraction of slots carrying real battery telemetry (0..1)."""
        return self.n_battery_slots / self.n_slots if self.n_slots else 0.0


def house_kwh(row: Mapping[str, Any]) -> float:
    """Whole-house consumption of one observation row.

    load_kwh is BASE load: the recorder subtracts water heaters, EV and (since
    2026-08-21) cyclic loads, because the planner models each of them separately.
    Money is paid on all of it, so every money consumer must add them back. Missing
    values count as 0 -- for cyclic_kwh run ``attach_cyclic_kwh`` first so legacy
    rows (column NULL) get their stored per-device value instead.
    """
    return (
        float(row.get("load_kwh") or 0.0)
        + float(row.get("water_kwh") or 0.0)
        + float(row.get("ev_charging_kwh") or 0.0)
        + float(row.get("cyclic_kwh") or 0.0)
    )


def cyclic_load_ids(config: Mapping[str, Any]) -> set[str]:
    """Device ids under which the recorder stores cyclic-load energy (enabled or not:
    a load disabled today may still have been recorded in the window)."""
    out: set[str] = set()
    for item in cast(
        "list[dict[str, Any] | list[Any] | str | float | None]",
        config.get("cyclic_loads", []) or [],
    ):
        if isinstance(item, dict) and item.get("id"):
            out.add(str(item["id"]))  # type: ignore[reportUnknownArgumentType]
    return out


# Writers that rebuilt load_kwh WITHOUT subtracting cyclic loads before
# slot_observations.cyclic_kwh existed: the balance rescue (until 05573b01,
# 2026-11-01) and the statistics repair (until bc8e7313, 2026-11-01).
_LEGACY_NO_CYCLIC_SUBTRACTION = ('"load_rescued"', '"repaired"')


def attach_cyclic_kwh(
    rows: Sequence[dict[str, Any]],
    device_rows: Sequence[Mapping[str, Any]],
    cyclic_ids: set[str],
) -> None:
    """Fill ``cyclic_kwh`` IN PLACE on legacy rows (column NULL) from slot_device_energy.

    Rows that carry the column are left alone -- it records exactly what the writer
    subtracted. A legacy row's cyclic energy is taken from the recorder's per-device
    rows (same slot_start string, written in the same transaction), but ONLY when
    the row's load came from the recorder's normal isolation path, which has
    subtracted cyclic loads since 2026-08-21. Rescued or repaired legacy rows get 0:
    those writers did not subtract it then, so adding it back would double-count.
    Known residual: a row rescued between the 2026-11-01 rescue fix and this column
    shipping did subtract it and is under-counted by the pump energy of that slot.
    """
    if not cyclic_ids:
        for row in rows:
            if row.get("cyclic_kwh") is None:
                row["cyclic_kwh"] = 0.0
        return
    per_slot: dict[str, float] = {}
    for dev in device_rows:
        if str(dev.get("device_id")) in cyclic_ids:
            key = str(dev.get("slot_start"))
            per_slot[key] = per_slot.get(key, 0.0) + float(dev.get("kwh") or 0.0)
    for row in rows:
        if row.get("cyclic_kwh") is not None:
            continue
        flags = row.get("quality_flags")
        if isinstance(flags, str) and any(k in flags for k in _LEGACY_NO_CYCLIC_SUBTRACTION):
            row["cyclic_kwh"] = 0.0
            continue
        row["cyclic_kwh"] = per_slot.get(str(row.get("slot_start")), 0.0)


def _grid_unmeasured(row: Mapping[str, Any]) -> bool:
    """True for a row the recorder wrote while the grid meter was unreadable."""
    flags = row.get("quality_flags")
    return isinstance(flags, str) and '"grid_unmeasured": true' in flags


# Recorder flags that leave a slot VALUED but mark one of its inputs as not a slot
# measurement. The *_unmeasured device flags keep the whole-house total intact (the
# device's energy stays in load_kwh); base_load_clamped means house_kwh exceeds the
# metered load, load_spike_zeroed that an energy column was zeroed as a spike.
DEGRADED_FLAGS = (
    "water_unmeasured",
    "pv_unmeasured",
    "ev_unmeasured",
    "base_load_clamped",
    "load_spike_zeroed",
)


def _degraded_flags(row: Mapping[str, Any]) -> list[str]:
    flags = row.get("quality_flags")
    if not isinstance(flags, str):
        return []
    return [key for key in DEGRADED_FLAGS if f'"{key}":' in flags]


def compute_savings(rows: Sequence[Mapping[str, Any]]) -> SavingsSummary:
    """Compute the no-battery counterfactual over observation rows.

    Rows need: import_kwh, export_kwh, pv_kwh, load_kwh, import_price_sek_kwh
    (export_price_sek_kwh optional, treated as 0 when absent — conservative for
    the baseline's export revenue and the actual's alike). load_kwh is BASE load,
    so water_kwh, ev_charging_kwh and cyclic_kwh (0 when absent) are added back to
    reconstruct the whole-house load the baseline house must serve.
    """
    actual = 0.0
    baseline = 0.0
    n_priced = 0
    n_unpriced = 0
    n_grid_unmeasured = 0
    degraded: dict[str, int] = {}
    for row in rows:
        import_price = row.get("import_price_sek_kwh")
        if import_price is None:
            n_unpriced += 1
            continue
        if _grid_unmeasured(row):
            n_grid_unmeasured += 1
            continue  # zero import here means "not read", not "bought nothing"
        for flag in _degraded_flags(row):
            degraded[flag] = degraded.get(flag, 0) + 1
        p_imp = float(import_price)
        p_exp = float(row.get("export_price_sek_kwh") or 0.0)
        imp = float(row.get("import_kwh") or 0.0)
        exp = float(row.get("export_kwh") or 0.0)
        pv = float(row.get("pv_kwh") or 0.0)
        # Whole-house load: load_kwh is base load (recorder subtracts water, EV, cyclic).
        load = house_kwh(row)

        actual += imp * p_imp - exp * p_exp
        net = load - pv
        baseline += max(net, 0.0) * p_imp - max(-net, 0.0) * p_exp
        n_priced += 1

    return SavingsSummary(
        actual_cost_sek=round(actual, 4),
        baseline_cost_sek=round(baseline, 4),
        savings_sek=round(baseline - actual, 4),
        n_slots=len(rows),
        n_priced_slots=n_priced,
        n_unpriced_slots=n_unpriced,
        n_grid_unmeasured_slots=n_grid_unmeasured,
        degraded_by_flag=degraded,
    )


def compute_stored_energy_delta(
    rows: Sequence[Mapping[str, Any]],
    *,
    roundtrip_efficiency: float = 0.95,
    basis_rows: Sequence[Mapping[str, Any]] | None = None,
) -> StoredEnergyDelta:
    """Value the energy the battery gained across a window, at what it cost to store.

    Why each clause is here -- every one answers a measurement, not a guess:

    EFFICIENCY. The raw flow difference sum(charge) - sum(discharge) is NOT the energy
    the battery gained; it also contains the round-trip loss. Over 2026-08-04..09-01 the
    raw difference is +28.49 kWh while the battery's own SoC moved +58.5 points, which
    on this site's measured ~15.5 kWh is +9.07 kWh. Crediting the raw difference would
    book roughly two thirds of it as savings that never existed. Applying the efficiency
    to the charge leg reconciles the two: 0.95 * 370.13 - 341.64 = +9.98 kWh, against
    +9.07 measured. (Capacity is measured, not assumed: a slot-level regression of SoC
    change on the two flow columns gives 15.25 kWh from the discharge leg and 15.69 from
    the charge leg. Note config.default.yaml:50 declares 34.2 kWh, which is wrong for
    this site -- and the reason this function takes the FLOW route and never touches a
    capacity constant.)

    SLOT NETTING. 216 real slots carry both a charge and a discharge. Netting per slot
    keeps energy that merely passed through out of the basis denominator.

    SOURCE PRICING. Energy charged from PV surplus displaced an EXPORT; energy charged
    from the grid displaced nothing -- its alternative was simply not buying, at the
    IMPORT price. Pricing both at a single export rate misprices grid-charged arbitrage.

    NO PRICE GATE. Unlike compute_savings, this loop must NOT skip unpriced slots: the
    energy physically moved whether or not a price was recorded, and dropping it would
    silently break the correspondence between this term and the battery's real content.
    An unpriced slot contributes to net_stored_kwh but not to the basis.

    NULL IS NOT ZERO. A slot whose flow columns were never recorded is skipped, never
    coalesced to 0.0. The NULLs are anti-correlated with charging (they cluster in the
    recorder's daylight gaps), so coalescing would fabricate a large phantom debit while
    priced coverage still read 1.000. ``battery_coverage`` makes such a window visible.

    ``basis_rows`` supplies a fallback basis for the dominant degenerate case: a window
    cut early in the morning has discharged overnight but not yet charged, so it has no
    inflow of its own to price. Recursion is depth-1 only.
    """
    eta = float(roundtrip_efficiency)
    net = 0.0
    num = 0.0
    den = 0.0
    n_batt = 0

    for row in rows:
        raw_charge = row.get("batt_charge_kwh")
        raw_discharge = row.get("batt_discharge_kwh")
        if raw_charge is None or raw_discharge is None:
            continue  # not measured -- never coalesce to 0.0
        n_batt += 1
        charge = float(raw_charge)
        discharge = float(raw_discharge)
        inflow = max(charge - discharge, 0.0)
        outflow = max(discharge - charge, 0.0)
        net += eta * inflow - outflow

        if inflow <= 0.0:
            continue
        raw_p_imp = row.get("import_price_sek_kwh")
        raw_p_exp = row.get("export_price_sek_kwh")
        # Either price alone is enough to value the inflow; when only one is recorded it
        # stands in for both. With neither, the slot is basis-neutral: its energy still
        # counts in net_stored_kwh above, but it cannot price anything.
        if raw_p_exp is not None:
            p_exp = float(raw_p_exp)
            p_imp = float(raw_p_imp) if raw_p_imp is not None else p_exp
        elif raw_p_imp is not None:
            p_imp = float(raw_p_imp)
            p_exp = p_imp
        else:
            continue

        house = house_kwh(row)
        surplus = max(float(row.get("pv_kwh") or 0.0) - house, 0.0)
        from_pv = min(inflow, surplus)
        from_grid = inflow - from_pv
        num += from_pv * p_exp + from_grid * p_imp
        den += inflow

    basis: float | None
    if den > 1e-9:
        basis = num / den
    elif basis_rows is not None:
        basis = compute_stored_energy_delta(
            basis_rows, roundtrip_efficiency=eta, basis_rows=None
        ).basis_sek_kwh
    else:
        basis = None

    value = net * basis if basis is not None else 0.0

    return StoredEnergyDelta(
        net_stored_kwh=round(net, 6),
        basis_sek_kwh=basis,
        value_sek=round(value, 4),
        charge_kwh=round(den, 6),
        n_slots=len(rows),
        n_battery_slots=n_batt,
    )
