"""Vacation rules shared by the planner and the executor (planner/vacation_rules.py)."""

from __future__ import annotations

from planner.vacation_rules import (
    anti_legionella_heaters,
    excluded_from_vacation,
    ha_vacation_from_input,
    partition_vacation_water_heaters,
    resolve_vacation_enabled,
    room_heaters_off,
)

ON = {"room_heaters_off": True}
HEATER = {"id": "kim_heater", "mode": "window"}


class TestRoomHeatersOff:
    def test_opt_in_and_away_switches_the_room_off(self):
        assert room_heaters_off(ON, True, HEATER) is True

    def test_home_keeps_the_calendar(self):
        assert room_heaters_off(ON, False, HEATER) is False

    def test_absent_key_is_todays_behaviour(self):
        assert room_heaters_off({}, True, HEATER) is False
        assert room_heaters_off(None, True, HEATER) is False

    def test_only_an_explicit_true_opts_in(self):
        assert room_heaters_off({"room_heaters_off": "yes"}, True, HEATER) is False

    def test_a_guest_room_is_excluded(self):
        assert room_heaters_off(ON, True, {**HEATER, "exclude_from_vacation": True}) is False

    def test_unknown_load_entry_follows_vacation(self):
        assert room_heaters_off(ON, True, None) is True


class TestAntiLegionella:
    def test_spa_opts_out_tanks_stay(self):
        heaters = [{"id": "main_tank"}, {"id": "spa", "anti_legionella": False}]
        assert [h["id"] for h in anti_legionella_heaters(heaters)] == ["main_tank"]

    def test_absent_keeps_the_cycle(self):
        assert anti_legionella_heaters([{"id": "a"}]) == [{"id": "a"}]

    def test_only_explicit_false_opts_out(self):
        assert anti_legionella_heaters([{"id": "a", "anti_legionella": 0}]) == [
            {"id": "a", "anti_legionella": 0}
        ]


class TestUnchangedHelpers:
    def test_partition_and_exclusion(self):
        heaters = [
            {"id": "main"},
            {"id": "villa", "exclude_from_vacation": True},
            {"id": "off", "enabled": False},
        ]
        excluded, included = partition_vacation_water_heaters(heaters)
        assert [h["id"] for h in excluded] == ["villa"]
        assert [h["id"] for h in included] == ["main"]
        assert excluded_from_vacation(None) is False

    def test_wired_entity_is_authoritative(self):
        assert resolve_vacation_enabled(True, False, True) is False
        assert resolve_vacation_enabled(True, False, False) is True


class TestHaVacationFromInput:
    """Regression: the HA boolean arrives in input_data["context"] (forecasts.py),
    but the planner read initial_state — so a wired boolean never reached it."""

    def test_context_carries_the_boolean(self):
        assert ha_vacation_from_input({"context": {"vacation_mode": True}}) is True

    def test_initial_state_still_counts(self):
        assert ha_vacation_from_input({"initial_state": {"vacation_mode": True}}) is True

    def test_off_or_missing_is_false(self):
        assert ha_vacation_from_input({"context": {"vacation_mode": False}}) is False
        assert ha_vacation_from_input({}) is False
        assert ha_vacation_from_input(None) is False

    def test_the_real_producer_feeds_it(self):
        """forecasts.py must keep writing the key where this reads it."""
        import inspect

        from backend.core import forecasts

        src = inspect.getsource(forecasts)
        assert '"vacation_mode": await ha_client.get_ha_bool(vacation_id)' in src
        assert '"context": context' in src
