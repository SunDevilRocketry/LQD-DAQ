"""tests/software/test_hardware_mock.py: MockLabJack timing, data and actuators."""

import math

import pytest

from daq.hardware.mock import MockLabJack
from daq.manifest import BINARY_DIO, ActuatorSpec

from tests.software._helpers import full_actuators, full_channels

# 0.4 MPa (58.015 psi) over 0-10 V; seller listing, UNVERIFIED until the label
# is read.
_DPT_FULL_SCALE_PSI = 58.015
_DPT_PSI_PER_V      = _DPT_FULL_SCALE_PSI / 10.0


class TestMockLabJack:

    def setup_method(self):
        self.channels  = full_channels()
        self.actuators = full_actuators()
        self.device = MockLabJack(self.channels, self.actuators)
        self.device.open()
        self.device.start_stream()

    def teardown_method(self):
        self.device.stop_stream()
        self.device.close()

    def test_stream_omits_inactive_channels(self):
        """pt7 is declared but marked inactive - it must not be sampled."""
        batch = self.device.stream_read()
        assert "pt7" not in batch

    def _run_plant(self, seconds):
        for _ in range(int(seconds * 100)):
            self.device._step_plant(0.01)

    def _psi(self, tag, psi_per_v=400.0):
        values = self.device.stream_read()[tag]
        return sum(values) / len(values) * psi_per_v

    def test_actuator_write_and_read(self):
        self.device.write_actuator("tank_depress", 1)
        assert self.device.read_actuator("tank_depress") == 1
        self.device.write_actuator("tank_depress", 0)
        assert self.device.read_actuator("tank_depress") == 0

    def test_all_safe_closes_solenoids_and_stops_all_motion(self):
        for name in ("lox_main", "fuel_main", "ignition_arm"):
            self.device.write_actuator(name, 1)
        self.device.all_safe()

        states = self.device.actuator_states()
        assert states["ignition_arm"].state == 0, "solenoid not cleared by all_safe()"
        for name, reading in states.items():
            assert reading.moving is False, f"{name} still moving after all_safe()"

    def test_all_safe_does_not_claim_the_stepper_mains_are_closed(self):
        """A cancelled burst leaves the main where it is, so it keeps state 1."""
        self.device.write_actuator("lox_main", 1)
        self.device.all_safe()

        reading = self.device.actuator_states()["lox_main"]
        assert reading.state == 1, "stepper main falsely reported closed by all_safe()"
        assert reading.moving is False, "burst was not cancelled"

    def test_unknown_actuator_raises(self):
        with pytest.raises(KeyError):
            self.device.write_actuator("nonexistent_valve", 1)

    def test_stream_read_before_start_raises(self):
        d = MockLabJack(self.channels, self.actuators)
        d.open()
        with pytest.raises(RuntimeError):
            d.stream_read()
        d.close()

    def test_tc_and_lc_samples_stay_finite(self):
        """The dashboard once saw NaN from the mock TC/LC."""
        self.device.write_actuator("lox_main", 1)
        self.device.write_actuator("fuel_main", 1)   # fire: LCs ramp
        for _ in range(10):
            batch = self.device.stream_read()
            for tag in ("tc0", "lc0", "lc1"):
                assert all(math.isfinite(v) for v in batch[tag]), tag

    def test_unwired_actuator_is_refused_like_the_t7(self):
        spec = ActuatorSpec(id="spare", type=BINARY_DIO, dio=None)
        device = MockLabJack(self.channels, [spec])
        with pytest.raises(RuntimeError, match="not fully specified"):
            device.write_actuator("spare", 1)

    def test_close_safes_the_outputs(self):
        self.device.write_actuator("fuel_vent", 1)
        self.device.close()
        assert self.device.read_actuator("fuel_vent") == 0
        self.device.open()

# -- Stepper Actuators ----------------------------------------

