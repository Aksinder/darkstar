"""EV start penalty (kepler.ev_start_penalty_sek, default off).

Without it every slot is priced on its own, so a session is split over price
differences of a few öre. Each start costs real delivery (wake-up, current ramp)
that the plan never sees, so a fixed cost per start keeps charging in blocks.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import pairwise
from unittest.mock import AsyncMock, patch

import pytest
import yaml

import backend.core.ha_client as hac
from planner.solver.adapter import (
    build_ev_charger_inputs,
    config_to_kepler_config,
    ev_state_for_solver,
)
from planner.solver.kepler import KeplerSolver
from planner.solver.types import (
    EVChargerInput,
    IncentiveBucket,
    KeplerConfig,
    KeplerInput,
    KeplerInputSlot,
)

TZ = timezone(timedelta(hours=1))
START = datetime(2026, 12, 19, 0, 0, tzinfo=TZ)


def _solve(
    prices: list[float],
    *,
    slots_needed: int,
    penalty: float,
    charging_now: bool = False,
) -> list[bool]:
    slots = [
        KeplerInputSlot(
            start_time=START + timedelta(minutes=15 * i),
            end_time=START + timedelta(minutes=15 * (i + 1)),
            load_kwh=0.0,
            pv_kwh=0.0,
            import_price_sek_kwh=price,
            export_price_sek_kwh=0.0,
        )
        for i, price in enumerate(prices)
    ]
    # 4 kW = 1 kWh per slot; the bucket holds exactly `slots_needed` kWh and is worth
    # far more than any price here, so the solver always charges that many slots.
    charger = EVChargerInput(
        id="tesla",
        max_power_kw=4.0,
        battery_capacity_kwh=100.0,
        current_soc_percent=50.0,
        plugged_in=True,
        deadline=None,
        incentive_buckets=[IncentiveBucket(threshold_soc=50.0 + slots_needed, value_sek=20.0)],
        charging_now=charging_now,
    )
    config = KeplerConfig(
        capacity_kwh=0.0,
        min_soc_percent=0.0,
        max_soc_percent=100.0,
        max_charge_power_kw=0.0,
        max_discharge_power_kw=0.0,
        charge_efficiency=1.0,
        discharge_efficiency=1.0,
        wear_cost_sek_per_kwh=0.0,
        max_import_power_kw=30.0,
        enable_export=False,
        ev_chargers=[charger],
        ev_start_penalty_sek=penalty,
    )
    result = KeplerSolver().solve(KeplerInput(slots=slots, initial_soc_kwh=0.0), config)
    assert result.is_optimal
    return [s.ev_charger_results.get("tesla", 0.0) > 0.1 for s in result.slots]


def _starts(plan: list[bool], charging_now: bool = False) -> int:
    return sum(b and not a for a, b in pairwise([charging_now, *plan]))


SAWTOOTH = [1.70, 1.80, 1.70, 1.80, 1.70, 1.80]


class TestSolver:
    def test_default_off_still_picks_the_cheapest_single_slots(self):
        plan = _solve(SAWTOOTH, slots_needed=3, penalty=0.0)
        assert plan == [True, False, True, False, True, False]

    def test_penalty_merges_small_price_differences_into_one_block(self):
        plan = _solve(SAWTOOTH, slots_needed=3, penalty=0.5)
        assert sum(plan) == 3
        assert _starts(plan) == 1

    def test_large_price_difference_still_splits_charging(self):
        plan = _solve([1.0, 5.0, 5.0, 1.0], slots_needed=2, penalty=0.5)
        assert plan == [True, False, False, True]

    def test_penalty_does_not_change_how_much_is_charged(self):
        assert sum(_solve(SAWTOOTH, slots_needed=4, penalty=0.5)) == 4

    def test_ongoing_session_continues_instead_of_restarting_later(self):
        prices = [1.80, 1.80, 1.70, 1.70]
        idle = _solve(prices, slots_needed=2, penalty=0.5)
        charging = _solve(prices, slots_needed=2, penalty=0.5, charging_now=True)
        assert idle == [False, False, True, True]
        assert charging == [True, True, False, False]
        assert _starts(charging, charging_now=True) == 0

    def test_ongoing_session_still_stops_when_waiting_pays_for_the_restart(self):
        plan = _solve([5.0, 5.0, 1.0, 1.0], slots_needed=2, penalty=0.5, charging_now=True)
        assert plan == [False, False, True, True]


class TestPlumbing:
    def test_state_and_adapter_carry_charging_now(self):
        cfg = [{"id": "tesla", "max_power_kw": 11.0, "battery_capacity_kwh": 60.0}]
        on = ev_state_for_solver({"plugged_in": True, "charging_now": True}, "tesla", None)
        unknown = ev_state_for_solver({"plugged_in": True}, "tesla", None)
        assert build_ev_charger_inputs(cfg, [on])[0].charging_now is True
        assert build_ev_charger_inputs(cfg, [unknown])[0].charging_now is False

    @pytest.mark.parametrize(("raw", "expected"), [(None, 0.0), (0.4, 0.4), (-1, 0.0)])
    def test_config_value_reaches_the_solver_and_never_goes_negative(self, raw, expected):
        planner_config: dict = {
            "system": {
                "battery": {
                    "capacity_kwh": 10.0,
                    "max_charge_a": 100.0,
                    "max_discharge_a": 100.0,
                    "nominal_voltage_v": 48.0,
                }
            },
            "executor": {"inverter": {"control_unit": "A"}},
            "kepler": {} if raw is None else {"ev_start_penalty_sek": raw},
        }
        assert config_to_kepler_config(planner_config).ev_start_penalty_sek == expected


async def _initial_state(tmp_path, *, penalty: float | None, power: dict | None):
    cfg: dict = {
        "system": {"battery": {"capacity_kwh": 10.0}, "has_ev_charger": True},
        "ev_chargers": [
            {
                "id": "tesla",
                "enabled": True,
                "soc_sensor": "sensor.ev_soc",
                "sensor": "sensor.ev_power",
            }
        ],
        "input_sensors": {"battery_soc": "sensor.batt_soc"},
    }
    if penalty is not None:
        cfg["kepler"] = {"ev_start_penalty_sek": penalty}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    states = {"sensor.batt_soc": {"state": "75.0"}, "sensor.ev_power": power}
    values = {"sensor.batt_soc": 75.0, "sensor.ev_soc": 60.0}
    entity_state = AsyncMock(side_effect=states.get)
    with (
        patch("backend.core.ha_client.get_ha_sensor_float", AsyncMock(side_effect=values.get)),
        patch("backend.core.ha_client.get_ha_entity_state", entity_state),
        patch("backend.core.ha_client.get_ha_bool", AsyncMock(return_value=False)),
        patch("backend.core.secrets.load_home_assistant_config", return_value={}),
    ):
        res = await hac.get_initial_state(str(path))
    read_power = any(c.args == ("sensor.ev_power",) for c in entity_state.await_args_list)
    return res["ev_charger_states"][0]["charging_now"], read_power


class TestChargingNowRead:
    @pytest.fixture(autouse=True)
    def _clean_hold(self):
        hac._LAST_GOOD_EV_SOC.clear()
        yield
        hac._LAST_GOOD_EV_SOC.clear()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("power", "expected"),
        [
            ({"state": "7.2", "attributes": {"unit_of_measurement": "kW"}}, True),
            ({"state": "7200", "attributes": {"unit_of_measurement": "W"}}, True),
            ({"state": "300", "attributes": {"unit_of_measurement": "W"}}, False),
            ({"state": "0", "attributes": {"unit_of_measurement": "kW"}}, False),
            ({"state": "unavailable", "attributes": {}}, False),
            (None, False),
        ],
    )
    async def test_power_sensor_decides_charging_now(self, tmp_path, power, expected):
        charging_now, read_power = await _initial_state(tmp_path, penalty=0.5, power=power)
        assert charging_now is expected
        assert read_power is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("penalty", [None, 0.0])
    async def test_power_sensor_is_not_read_while_the_penalty_is_off(self, tmp_path, penalty):
        charging_now, read_power = await _initial_state(
            tmp_path, penalty=penalty, power={"state": "7.2", "attributes": {}}
        )
        assert charging_now is False
        assert read_power is False
