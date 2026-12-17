"""Checks of the spec harness itself, so a spec failure is the DAQ's and not the fake's."""

import pytest
from labjack import ljm

from tests.spec.cart import LJM_NAMES_AVAILABLE, FakeT7, MAINS, RELAY_VALVES


@pytest.mark.skipif(not LJM_NAMES_AVAILABLE, reason="LJM library not installed")
def test_fake_rejects_a_register_name_the_t7_does_not_have():
    t7 = FakeT7()
    with pytest.raises(ljm.LJMError):
        t7.eWriteName(1, "FIO3_EF_CONFIG_C", 0)
    assert t7.bad_names == ["FIO3_EF_CONFIG_C"]


def test_relay_off_is_the_normal_position_and_on_is_the_other():
    t7 = FakeT7()
    t7.eWriteName(1, "EIO2", 1)          # lox_purge relay off
    t7.eWriteName(1, "EIO4", 0)          # lox_press relay on
    assert t7.valve("lox_purge") == "open"
    assert t7.valve("lox_press") == "open"
    assert t7.valve("fuel_vent") is None


def test_a_burst_moves_the_main_and_clears_its_photogate():
    t7 = FakeT7()
    step, direction, stroke = MAINS["lox_main"]
    t7.eWriteName(1, direction, 1)
    t7.eWriteName(1, "DIO3_EF_CONFIG_C", stroke)
    t7.eWriteName(1, "DIO3_EF_ENABLE", 1)
    assert t7.main_steps["lox_main"] == stroke
    assert not (t7.eReadName(1, "DIO_STATE") >> 6) & 1    # FIO6 clear


def test_shipped_cart_boots_streaming_with_every_relay_valve_driven(cart):
    assert cart.client.get("/status").json()["using_mock"] is False
    assert None not in cart.t7.valves().values()
    assert set(cart.t7.valves()) == set(RELAY_VALVES)
    assert cart.t7.bad_names == []
