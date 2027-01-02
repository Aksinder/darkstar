"""A bad load_priority entry is skipped with a warning; the rest keeps working."""

from datetime import UTC, datetime

import pytest

from planner.preflight import check_ev_chargers, check_ev_deadlines
from planner.solver.adapter import build_ev_charger_inputs, build_load_priorities


TIERS = {"comfort": {"base_wtp_sek_per_kwh": 0.4}}
GOOD = {"tier": "comfort"}


def _build(loads, tiers=TIERS, **extra):
    block = {"enabled": True, "tiers": tiers, "loads": loads, **extra}
    return build_load_priorities({"load_priority": block})


@pytest.mark.parametrize(
    "bad",
    [
        {"tier": ["comfort"]},
        "comfort",
        {"tier": "comfort", "rank": "x"},
        {"tier": "comfort", "base_wtp_sek_per_kwh": None},
        {"tier": "comfort", "base_wtp_sek_per_kwh": "cheap"},
    ],
)
def test_bad_load_is_skipped_and_the_others_survive(bad, caplog):
    enabled, p = _build({"bad": bad, "good": GOOD})
    assert enabled is True
    assert set(p) == {"good"}
    assert "bad" in caplog.text


@pytest.mark.parametrize("spec", [None, {}, {"rank": 1}, {"wtp_percentile": 150}])
def test_load_without_any_wtp_is_skipped(spec, caplog):
    """WTP 0 would also drop a heater's daily-minimum floor: it would never heat."""
    _, p = _build({"main_tank": spec})
    assert p == {}
    assert "main_tank" in caplog.text


@pytest.mark.parametrize(
    "spec",
    [{"base_wtp_sek_per_kwh": 0.0}, {"urgency_wtp_sek_per_kwh": 1.0}, {"wtp_percentile": 50}],
)
def test_any_explicit_wtp_is_respected(spec):
    _, p = _build({"load": spec})
    assert "load" in p


@pytest.mark.parametrize("block", ["on", ["x"], {"enabled": True, "loads": ["spa"]}])
def test_malformed_block_gives_no_priorities(block):
    _, p = build_load_priorities({"load_priority": block})
    assert p == {}


def test_malformed_tiers_and_rank_step_do_not_raise():
    assert _build({"spa": GOOD}, tiers=["comfort"])[1] == {}
    assert set(_build({"spa": GOOD}, tiers={"comfort": TIERS["comfort"], "x": "y"})[1]) == {"spa"}
    assert set(_build({"spa": GOOD}, rank_step_sek_per_kwh="tiny")[1]) == {"spa"}


@pytest.mark.parametrize("tiers", [["comfort"], {"comfort": "x"}, {"comfort": {"base_wtp_sek_per_kwh": None}}])
def test_bad_tier_leaves_the_charger_on_its_own_penalty(tiers):
    ev = {
        "id": "car",
        "max_power_kw": 7.0,
        "battery_capacity_kwh": 60.0,
        "wtp_tier": "comfort",
        "penalty_levels": [{"max_soc": 80, "penalty_sek": 1.5}],
    }
    state = [{"id": "car", "soc_percent": 50.0, "plugged_in": True}]
    own = build_ev_charger_inputs([ev], state)
    got = build_ev_charger_inputs(
        [ev], state, load_priority_cfg={"enabled": True, "tiers": tiers}
    )
    assert got[0].incentive_buckets == own[0].incentive_buckets


def test_empty_ev_chargers_key_passes_preflight():
    check_ev_chargers({"ev_chargers": None})
    check_ev_deadlines({"ev_chargers": None}, datetime.now(UTC))
