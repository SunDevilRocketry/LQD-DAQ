"""
tests/software/test_engine.py

daq/engine.py against MockLabJack: snapshots, actuators, reconnect,
thresholds, staleness, sequences and the CJC poll.
"""

import json
import os
import threading
import time

import pytest
import yaml

from daq.calculations import psi_to_pa
from daq.engine import (
    FIRE_ABORTED,
    FIRE_IDLE,
    FIRE_PAUSED,
    FIRE_RUNNING,
    Engine,
    ResumeMismatch,
    SequenceRefused,
)
from daq.manifest import ActuatorReading, load_actuators

from tests.software._helpers import (
    FULL_ACTUATORS,
    FULL_CHANNELS,
    REPO_ACTUATORS,
    REPO_CONFIG,
    UNWIRED_ACTUATORS,
    make_engine,
    unstepped_repo_actuators,
    wait_for_first_batch,
)


def _wait_until(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"condition not met within {timeout} s")


def _raise(*_):
    raise RuntimeError("LJM timeout")


def _override(stream_read, tag, volts):
    """stream_read with one channel held at volts()."""
    def read():
        batch = stream_read()
        batch[tag] = [volts()] * len(batch["scan_times"])
        return batch
    return read


def _feed(engine, volts=None, backlog=None, cjc=25.0, dio=None, actuators=None):
    """Swap the mock's outputs at the device boundary; cjc and dio may be callables that raise."""
    dev = engine._device
    real_states = dev.actuator_states
    for tag, v in (volts or {}).items():
        dev.stream_read = _override(dev.stream_read, tag, lambda v=v: v)
    if backlog is not None:
        read = dev.stream_read
        def with_backlog():
            batch = read()
            batch["backlog_device"] = [backlog()]
            return batch
        dev.stream_read = with_backlog
    dev.read_cjc_celsius = cjc if callable(cjc) else (lambda: cjc)
    if dio is not None:
        dev.read_dio_inputs = dio
    if actuators is not None:
        dev.actuator_states = lambda: {**real_states(), **actuators}
    return engine


def _snapshot_channel(engine, tag):
    """One channel's reading from a started engine's first batch."""
    engine.start()
    try:
        wait_for_first_batch(engine)
        time.sleep(0.1)
        return engine.snapshot.channels[tag]
    finally:
        engine.stop()


# -- Background Engine Pipeline Integration -------------------

class TestEngine:

    def setup_method(self):
        self.engine = make_engine()
        self.engine.start()
        wait_for_first_batch(self.engine)

    def teardown_method(self):
        self.engine.stop()

    def test_snapshot_channels_match_manifest(self):
        """Every channel in channels.yaml is reported, active or not."""
        snap = self.engine.snapshot
        assert set(snap.channels) == {
            spec.id for spec in self.engine.channel_specs
        }

    def test_snapshot_has_pressure_values(self):
        channels = self.engine.snapshot.channels
        for tag in ("pt0", "pt1", "pt2"):
            assert channels[tag].value is not None, f"{tag} is None"

    def test_snapshot_has_tc_values(self):
        # TCs are batch-averaged; need a couple of batches
        time.sleep(0.3)
        assert self.engine.snapshot.channels["tc0"].value is not None

    def test_stepper_reports_moving_during_commanded_move(self):
        """A stepper is moving for the burst; a solenoid never is."""
        self.engine.write_actuator("lox_main", 1)
        time.sleep(0.15)
        actuators = self.engine.snapshot.actuators
        assert actuators["lox_main"].moving is True
        assert actuators["lox_purge"].moving is False

    def test_vent_sense_follows_the_vent(self):
        time.sleep(0.6)
        snap = self.engine.snapshot
        assert snap.channels["fuel_vent_sense"].value == 0
        assert snap.actuators["fuel_vent"].position == "off"

        self.engine.write_actuator("fuel_vent", 1)
        time.sleep(0.6)
        snap = self.engine.snapshot
        assert snap.channels["fuel_vent_sense"].value == 1
        assert snap.actuators["fuel_vent"].position == "powered"

    def test_stop_and_snapshot_streaming_false(self):
        self.engine.stop()
        time.sleep(0.1)
        assert self.engine.snapshot.streaming is False
        # Recreate so teardown can stop it.
        self.engine = make_engine()
        self.engine.start()


# -- Reconnection After Comms Loss -----------------------------

class TestEngineReconnect:
    """After repeated read failures the engine reconnects and streams again."""

    def test_reconnects_after_repeated_read_failures(self):
        engine = make_engine()
        engine.start()
        wait_for_first_batch(engine)
        assert engine.snapshot.streaming is True, "Engine never started streaming"

        device = engine._device
        original_stream_read  = device.stream_read
        original_open         = device.open
        original_start_stream = device.start_stream

        state = {"fail_count": 0, "reopened": False, "restarted": False}

        def flaky_stream_read():
            if state["fail_count"] < 3:
                state["fail_count"] += 1
                raise RuntimeError("simulated comms loss")
            return original_stream_read()

        def tracking_open():
            state["reopened"] = True
            return original_open()

        def tracking_start_stream():
            state["restarted"] = True
            return original_start_stream()

        device.stream_read  = flaky_stream_read
        device.open         = tracking_open
        device.start_stream = tracking_start_stream

        # Time to fail, back off, reconnect and stream again.
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if state["reopened"] and state["restarted"] and engine.snapshot.streaming:
                break
            time.sleep(0.2)

        assert state["reopened"], "Engine never called device.open() to reconnect"
        assert state["restarted"], "Engine never called device.start_stream() to resume"
        assert engine.snapshot.streaming is True, (
            "Engine did not resume streaming after reconnect"
        )

        engine.stop()

# -- Threshold Config Conversion (psi input -> Pa internal) -----

class TestThresholdConversion:
    """psi bands for pressure channels become Pa; other channels pass through."""

    def test_pressure_channel_converted_to_pa(self):
        raw = {"pt0": {"normal": [100, 250], "warning": [50, 300]}}
        engine = make_engine(thresholds=raw)
        pt0 = engine.thresholds["pt0"]
        assert abs(pt0["normal"][0]  - psi_to_pa(100)) < 1e-6
        assert abs(pt0["normal"][1]  - psi_to_pa(250)) < 1e-6
        assert abs(pt0["warning"][0] - psi_to_pa(50))  < 1e-6
        assert abs(pt0["warning"][1] - psi_to_pa(300)) < 1e-6

    def test_temperature_channel_passthrough(self):
        raw = {"tc0": {"normal": [-200, -140], "warning": [-210, -130]}}
        engine = make_engine(thresholds=raw)
        assert engine.thresholds["tc0"] == raw["tc0"], "Temp thresholds should not be converted"

    def test_load_cell_channel_passthrough(self):
        raw = {"lc0": {"normal": [0, 800], "warning": [-50, 900]}}
        engine = make_engine(thresholds=raw)
        assert engine.thresholds["lc0"] == raw["lc0"], "Load cell thresholds (lbf) should not be converted"

    def test_unknown_tag_passthrough(self):
        raw = {"not_a_channel": {"normal": [1.8, 3.0], "warning": [1.2, 3.5]}}
        engine = make_engine(thresholds=raw)
        assert engine.thresholds["not_a_channel"] == raw["not_a_channel"]

    def test_empty_thresholds_ok(self):
        engine = make_engine()
        assert engine.thresholds == {}


# -- Reading Status (Dashboard readingStatus.ts enum) ----------

class TestChannelStatus:
    """Status is computed here so Dashboard can't drift from config. Display only."""

    def _engine(self, bands):
        return make_engine(thresholds={"pt0": bands})

    @pytest.mark.parametrize("tank_psi, expected", [
        (200, "NOMINAL"), (350, "CAUTION"), (450, "WARNING"),
    ])
    def test_bands_classify_the_live_reading(self, tank_psi, expected):
        eng = self._engine({"normal": [100, 300], "warning": [50, 400]})
        eng.update_calibration("pt0", slope=0.0, intercept=tank_psi)   # pt0 reads tank_psi
        assert _snapshot_channel(eng, "pt0").status == expected

    def test_channel_without_bands_is_unassigned(self):
        """No bands set is a config gap, never a reassuring NOMINAL."""
        assert _snapshot_channel(make_engine(), "pt0").status == "UNCONFIGURED"

    def test_monitored_channel_with_no_reading_has_no_status(self):
        """Bands exist but pt7 is inactive, so there's nothing to classify."""
        eng = make_engine(thresholds={"pt7": {"normal": [100, 300], "warning": [50, 400]}})
        assert _snapshot_channel(eng, "pt7").status is None

    def test_inactive_channel_reports_unassigned_on_the_snapshot(self):
        eng = make_engine()
        eng.start()
        try:
            wait_for_first_batch(eng)
            assert eng.snapshot.channels["tc0"].status == "UNCONFIGURED"
        finally:
            eng.stop()

    def test_status_lands_on_the_snapshot(self):
        eng = make_engine(thresholds={
            "pt0": {"normal": [0, 5000], "warning": [0, 6000]}
        })
        eng.start()
        try:
            wait_for_first_batch(eng)
            assert eng.snapshot.channels["pt0"].status == "NOMINAL"
        finally:
            eng.stop()


# -- Data Freshness --------------------------

class TestDataFreshness:
    """Engine-level stale-data detection."""

    def test_never_streamed_engine_is_infinitely_stale(self):
        engine = make_engine()
        # No batch before start(), so stale.
        assert engine.data_age_seconds == float("inf")
        assert engine.is_data_stale is True

# -- First-batch wait ----------------------------------------

# -- Unwired actuators  -----------

class TestUnwiredActuatorGate:
    """
    A sequence naming an unwired actuator is refused, not run to a fake completion.
    """

    @staticmethod
    def _seq_engine(tmp_path, steps, actuators_path=UNWIRED_ACTUATORS):
        """An engine whose sequences/ holds an abort.yaml with `steps`."""
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir()
        (seq_dir / "abort.yaml").write_text(
            yaml.safe_dump({"post_record_seconds": 0, "steps": steps})
        )
        kwargs = {"sequence_dir": str(seq_dir)}
        if actuators_path is not None:
            kwargs["actuators_path"] = actuators_path
        return make_engine(**kwargs)

    @staticmethod
    def _wait_for_sequence_end(engine, timeout=5.0):
        """Join the sequence thread if any; a refused sequence starts none."""
        thread = engine._sequence_thread
        if thread is None:
            return
        thread.join(timeout=timeout)
        assert not thread.is_alive(), "sequence never finished"

    def test_unfilled_manifest_reports_every_actuator_unwired(self):
        engine = make_engine(actuators_path=UNWIRED_ACTUATORS)
        assert set(engine.unwired_actuators) == {
            spec.id for spec in engine.actuator_specs
        }, "an actuators.yaml with no pins assigned"

    def test_fixture_manifest_reports_nothing_unwired(self):
        assert make_engine().unwired_actuators == []

    def test_sequence_commanding_an_unwired_actuator_is_refused(self, tmp_path):
        engine = self._seq_engine(tmp_path, [[0.0, "tank_depress", 0]])
        engine.abort()
        self._wait_for_sequence_end(engine)

        log = engine.event_log
        assert any("REFUSED" in e and "tank_depress" in e for e in log), log
        assert not any("T+0.00s" in e for e in log), (
            "a step ran despite the actuator having no pin assignment"
        )

    def test_refused_abort_still_drives_the_hardware_safe(self, tmp_path):
        """An ordered closure is impossible, so fall back to de-energising."""
        engine = self._seq_engine(tmp_path, [[0.0, "tank_depress", 0]])
        calls = []
        engine._device.all_safe = lambda: calls.append("all_safe")

        engine.abort()
        self._wait_for_sequence_end(engine)
        assert calls and set(calls) == {"all_safe"}

    def test_sequence_naming_an_actuator_that_does_not_exist_is_refused(
        self, tmp_path
    ):
        engine = self._seq_engine(
            tmp_path, [[0.0, "no_such_valve", 1]], actuators_path=None
        )
        engine.abort()
        self._wait_for_sequence_end(engine)
        assert any("REFUSED" in e and "no_such_valve" in e
                   for e in engine.event_log)

    def test_fully_wired_sequence_still_runs_every_step(self, tmp_path):
        engine = self._seq_engine(
            tmp_path,
            [[0.0, "tank_depress", 1], [0.0, "fuel_vent", 1]],
            actuators_path=None,
        )
        engine.abort()
        self._wait_for_sequence_end(engine)

        log = engine.event_log
        assert not any("REFUSED" in e for e in log), log
        assert engine._device.read_actuator("tank_depress") == 1
        assert engine._device.read_actuator("fuel_vent") == 1


class TestActuatorNormalState:
    """`normal` stays null unless the manifest sets it."""

    @staticmethod
    def _manifest(tmp_path, **extra):
        entry = {"id": "tank_depress", "type": "binary_dio", "dio": "CIO1", **extra}
        path = tmp_path / "actuators.yaml"
        path.write_text(yaml.safe_dump({"actuators": [entry]}))
        return str(path)

    @pytest.mark.parametrize("normal", ["open", "closed"])
    def test_valid_resting_states_parse(self, tmp_path, normal):
        specs = load_actuators(self._manifest(tmp_path, normal=normal))
        assert specs[0].normal == normal

    def test_omitted_resting_state_stays_none(self, tmp_path):
        specs = load_actuators(self._manifest(tmp_path))
        assert specs[0].normal is None

    def test_explicitly_null_resting_state_stays_none(self, tmp_path):
        specs = load_actuators(self._manifest(tmp_path, normal=None))
        assert specs[0].normal is None

    def test_unrecognised_resting_state_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="invalid normal"):
            load_actuators(self._manifest(tmp_path, normal="ajar"))

    def test_shipped_manifest_marks_the_purges_and_vents_normally_open(self):
        engine = make_engine(actuators_path=REPO_ACTUATORS)
        normals = {spec.id: spec.normal for spec in engine.actuator_specs}
        assert {a for a, n in normals.items() if n == "open"} == {
            "fuel_purge", "lox_purge", "fuel_vent", "tank_depress",
        }
        assert all(n is None for a, n in normals.items()
                   if a not in ("fuel_purge", "lox_purge", "fuel_vent", "tank_depress"))

    def test_logs_word_normally_open_valves_by_how_they_move(self):
        engine = make_engine(actuators_path=REPO_ACTUATORS)
        for name, state in (("fuel_vent", 1), ("fuel_vent", 0), ("lox_press", 1)):
            engine.write_actuator(name, state)
        log = engine.event_log
        for line in ("fuel_vent -> CLOSED", "fuel_vent -> OPEN", "lox_press -> OPEN"):
            assert any(line in e for e in log), line


class TestDerivedChannels:
    """Mass flow and O/F from the dPTs and config.yaml's `derived` block."""

    CFG = {
        "lox": {
            "dp_channel": "dpt0",
            "inlet_temp_channel": "tc0",
            "orifice_diameter_in": 0.199,
            "orifice_count": 1,
            "discharge_coefficient": 0.6,
        },
        "fuel": {
            "dp_channel": "dpt1",
            "orifice_diameter_in": 0.280,
            "orifice_count": 1,
            "discharge_coefficient": 0.67,
            "density_kg_m3": 800.0,
        },
    }

    def _derived(self, cfg=None, dp0=100.0, dp1=50.0, cjc=25.0):
        """snapshot.derived with dpt0/dpt1 held at dp0/dp1 psi; cjc=None fails the CJC read, so no tc0."""
        eng = make_engine(derived=cfg if cfg is not None else self.CFG)
        eng.update_calibration("dpt0", slope=0.0, intercept=dp0)
        eng.update_calibration("dpt1", slope=0.0, intercept=dp1)
        _feed(eng, cjc=_raise if cjc is None else cjc)
        eng.start()
        try:
            _wait_until(lambda: eng.snapshot.derived
                        and eng.snapshot.channels["dpt1"].value is not None)
            time.sleep(0.6)   # past a CJC poll
            return dict(eng.snapshot.derived)
        finally:
            eng.stop()

    def test_every_output_is_always_present(self):
        """Shape is stable even with no config - values go null, keys don't."""
        result = self._derived(cfg={})
        assert set(result) == _DERIVED_KEYS
        assert all(v is None for v in result.values())

    def test_fuel_flow_needs_no_thermocouple_but_lox_flow_does(self):
        """Fuel density is a constant; LOX density comes from a table keyed on temperature."""
        result = self._derived(cjc=None)
        assert result["fuel_mass_flow_rate_kg_s"] > 0.0
        assert result["lox_mass_flow_rate_kg_s"] is None
        assert result["mixture_ratio"] is None

    def test_non_positive_dp_yields_none(self):
        result = self._derived(dp0=0.0, dp1=-1.0)
        assert result["lox_mass_flow_rate_kg_s"] is None
        assert result["fuel_mass_flow_rate_kg_s"] is None

    def test_missing_geometry_yields_none_not_a_guess(self):
        cfg = {"lox": {"dp_channel": "dpt0", "inlet_temp_channel": "tc0"},
               "fuel": {"dp_channel": "dpt1"}}
        assert all(v is None for v in self._derived(cfg=cfg).values())

    def test_orifice_count_scales_flow(self):
        """Flow area, and so mass flow, scales linearly with element count."""
        one = self._derived()
        four = self._derived(cfg={"lox": self.CFG["lox"],
                                  "fuel": {**self.CFG["fuel"], "orifice_count": 4}})
        ratio = four["fuel_mass_flow_rate_kg_s"] / one["fuel_mass_flow_rate_kg_s"]
        assert abs(ratio - 4.0) < 1e-9

    def test_shipped_config_names_the_differential_channels(self):
        with open(REPO_CONFIG) as f:
            cfg = yaml.safe_load(f)["derived"]
        assert cfg["lox"]["dp_channel"] == "dpt1"
        assert cfg["fuel"]["dp_channel"] == "dpt0"


class TestFireRefusalReachesTheCaller:
    """A refused fire raises on the caller's thread, so /fire can return 409."""

    @staticmethod
    def _engine(tmp_path, steps, name="fire.yaml", actuators_path=UNWIRED_ACTUATORS):
        """
        Engine with sequences/`name` built from flat triples (one step each in
        fire.yaml).
        """
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir(exist_ok=True)
        if name == "fire.yaml":
            payload = {
                "post_record_seconds": 0,
                "steps": [
                    {"name": f"step_{i}", "actions": [list(s)]}
                    for i, s in enumerate(steps)
                ],
            }
        else:
            payload = {"post_record_seconds": 0, "steps": steps}
        (seq_dir / name).write_text(yaml.safe_dump(payload))
        kwargs = {"sequence_dir": str(seq_dir)}
        if actuators_path is not None:
            kwargs["actuators_path"] = actuators_path
        return make_engine(**kwargs)

    def test_fire_raises_when_an_actuator_is_unwired(self, tmp_path):
        engine = self._engine(tmp_path, [[0.0, "tank_depress", 1]])
        with pytest.raises(SequenceRefused, match="not wired"):
            engine.fire()

    def test_refused_fire_starts_nothing(self, tmp_path):
        engine = self._engine(tmp_path, [[0.0, "tank_depress", 1]])
        with pytest.raises(SequenceRefused):
            engine.fire()
        assert engine._sequence_thread is None
        assert engine.snapshot.sequence_active is False

    def test_unreadable_sequence_file_also_raises(self, tmp_path):
        """The other silent-success path: a malformed fire.yaml."""
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir()
        (seq_dir / "fire.yaml").write_text("steps: [[0.0, 'tank_depress']]")
        engine = make_engine(sequence_dir=str(seq_dir))
        with pytest.raises(SequenceRefused, match="could not be loaded"):
            engine.fire()

    def test_missing_sequence_file_raises(self, tmp_path):
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir()
        engine = make_engine(sequence_dir=str(seq_dir))
        with pytest.raises(SequenceRefused, match="could not be loaded"):
            engine.fire()

    def test_dump_lists_steps_even_when_an_actuator_is_unwired(self, tmp_path):
        """GET /sequence is read-only; only fire() refuses unwired steps."""
        engine = self._engine(tmp_path, [[0.0, "tank_depress", 1]])
        assert [s["name"] for s in engine.dump_fire_sequence()] == ["step_0"]
        with pytest.raises(SequenceRefused, match="not wired"):
            engine.fire()

    @pytest.mark.parametrize("state", [2, -1, 0.5, True, "1"])
    def test_fire_refuses_a_state_other_than_0_or_1(self, tmp_path, state):
        engine = self._engine(tmp_path, [[0.0, "tank_depress", state]],
                              actuators_path=None)
        with pytest.raises(SequenceRefused, match="state must be 0 or 1"):
            engine.fire()

class TestFireSequencing:
    """
    Pause, resume and seek for fire.yaml. gamma sits at T+100 s so a run stays active.
    """

    FIRE_STEPS = {
        "post_record_seconds": 0,
        "steps": [
            {"name": "alpha", "actions": [[0.02, "tank_depress", 1]]},
            {"name": "beta",  "actions": [[0.06, "lox_purge", 1], [0.05, "fuel_vent", 1]]},
            {"name": "gamma", "actions": [[100.0, "fuel_purge", 1]]},
        ],
    }
    ABORT_STEPS = {
        "post_record_seconds": 0,
        "steps": [[0.0, "tank_depress", 0]],
    }

    @classmethod
    def _engine(cls, tmp_path, logger=None, fire_steps=None):
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir(exist_ok=True)
        (seq_dir / "fire.yaml").write_text(yaml.safe_dump(fire_steps or cls.FIRE_STEPS))
        (seq_dir / "abort.yaml").write_text(yaml.safe_dump(cls.ABORT_STEPS))
        return make_engine(sequence_dir=str(seq_dir), logger=logger)

    def test_dump_lists_named_steps_in_order_with_earliest_action_as_start(self, tmp_path):
        engine = self._engine(tmp_path)
        dump = engine.dump_fire_sequence()
        assert [s["name"] for s in dump] == ["alpha", "beta", "gamma"]
        # beta lists 0.06 then 0.05; start_s is the earlier time.
        beta = next(s for s in dump if s["name"] == "beta")
        assert beta["start_s"] == 0.05
        assert beta["actions"] == [[0.06, "lox_purge", 1], [0.05, "fuel_vent", 1]]

    def test_current_step_is_none_before_first_phase_start_time(self, tmp_path):
        engine = self._engine(tmp_path)
        assert engine.snapshot.sequence_step is None  # never started
        assert engine.snapshot.sequence_state == FIRE_IDLE
        status = engine.sequence_status()
        assert status["step"] is None
        assert status["state"] == FIRE_IDLE

    def test_jump_to_step_seeks_to_earliest_action_in_group(self, tmp_path):
        engine = self._engine(tmp_path)
        status = engine.jump_to_step("beta")
        # Seeks to beta's earlier action (0.05 s), not its first-listed one.
        assert status["step"] == "beta"
        assert status["sequence_time_ms"] == 50

    def test_stop_then_start_resumes_without_replaying_earlier_actions(self, tmp_path):
        engine = self._engine(tmp_path)
        calls = []
        orig_write = engine._device.write_actuator
        def spy(name, state):
            if not name.startswith("ignition_"):   # pause's own igniter-off writes
                calls.append((name, state))
            return orig_write(name, state)
        engine._device.write_actuator = spy

        engine.fire()
        time.sleep(0.15)
        engine.stop_sequence()
        first_round = list(calls)
        assert set(first_round) == {("tank_depress", 1), ("lox_purge", 1), ("fuel_vent", 1)}

        engine.start_sequence()
        time.sleep(0.15)
        engine.stop_sequence()

        assert calls == first_round, "resuming replayed an already-applied action"

    def test_fire_while_running_raises_and_keeps_position(self, tmp_path):
        engine = self._engine(tmp_path)
        engine.fire()
        time.sleep(0.15)  # alpha and beta applied
        try:
            before = engine.sequence_status()
            with pytest.raises(RuntimeError, match="already running"):
                engine.fire()
            after = engine.sequence_status()
            assert after["state"] == FIRE_RUNNING and after["step"] == before["step"]
            assert after["sequence_time_ms"] >= before["sequence_time_ms"]
        finally:
            engine.stop_sequence()

    def test_fire_waits_out_a_finishing_thread(self, tmp_path):
        """A thread already marked inactive but not yet exited must not block /fire."""
        engine = self._engine(tmp_path)
        finishing = threading.Thread(target=time.sleep, args=(0.2,))
        finishing.start()
        engine._sequence_thread = finishing
        engine.fire()
        try:
            assert engine._sequence_active
            assert engine._sequence_thread is not finishing
        finally:
            engine.stop_sequence()

    def test_abort_of_a_paused_fire_reports_aborted(self, tmp_path):
        engine = self._engine(tmp_path)
        engine.fire()
        time.sleep(0.15)
        engine.stop_sequence()
        assert engine.sequence_status()["state"] == FIRE_PAUSED

        engine.abort()
        assert engine.sequence_status()["state"] == FIRE_ABORTED
        with pytest.raises(RuntimeError, match="aborted"):
            engine.start_sequence()

    POST_WINDOW_STEPS = {
        "post_record_seconds": 5.0,
        "steps": [{"name": "only", "actions": [[0.0, "tank_depress", 1]]}],
    }

    def _fire_into_post_window(self, tmp_path, logger):
        engine = self._engine(
            tmp_path, logger=logger, fire_steps=self.POST_WINDOW_STEPS
        )
        engine.fire()
        time.sleep(0.2)   # past the only action, inside the 5 s post window
        assert engine._sequence_active
        return engine

    @staticmethod
    def _finish_abort(engine):
        engine.abort()
        engine._sequence_thread.join(timeout=5.0)

    def test_abort_in_post_window_reports_aborted_and_keeps_recording(self, tmp_path):
        logger = _StubLogger()
        engine = self._fire_into_post_window(tmp_path, logger)

        self._finish_abort(engine)

        assert engine.sequence_status()["state"] == FIRE_ABORTED
        # Only abort.yaml stops the recording, after it has run.
        assert logger.stop_calls == 1

    def test_stop_and_seek_in_post_window_are_refused(self, tmp_path):
        engine = self._fire_into_post_window(tmp_path, _StubLogger())
        try:
            t0 = time.perf_counter()
            with pytest.raises(RuntimeError, match="post-record"):
                engine.stop_sequence()
            assert time.perf_counter() - t0 < 0.5, "stop blocked instead of refusing"
            with pytest.raises(RuntimeError, match="post-record"):
                engine.set_sequence_time(10.0)
            assert engine._sequence_active
        finally:
            self._finish_abort(engine)


class TestCalibrationFile:
    """Updates must name a real channel; saving keeps the rest of the file."""

    @staticmethod
    def _engine(tmp_path, content):
        cal = tmp_path / "calibration.json"
        cal.write_text(json.dumps(content))
        engine = Engine(
            cal_path=str(cal), channels_path=FULL_CHANNELS,
            actuators_path=FULL_ACTUATORS,
        )
        return engine, cal

    def test_unknown_tag_is_refused(self, tmp_path):
        engine, _ = self._engine(tmp_path, {"PT": {}, "LC": {}})
        with pytest.raises(KeyError):
            engine.update_calibration("pt0_typo", 1.0, 0.0)

    def test_unknown_tag_in_file_is_logged(self, tmp_path):
        engine, _ = self._engine(
            tmp_path, {"PT": {"ptX": {"slope": 1.0, "intercept": 0.0}}}
        )
        assert any("not in the manifest" in e and "ptX" in e for e in engine.event_log)

    def test_save_keeps_other_keys(self, tmp_path):
        engine, cal = self._engine(tmp_path, {
            "note": "keep me",
            "PT": {"ptX": {"slope": 1.0, "intercept": 0.0}},
            "LC": {},
        })
        engine.update_calibration("pt0", 410.0, -1.0)
        engine.save_calibration()

        saved = json.loads(cal.read_text())
        assert saved["note"] == "keep me"
        assert saved["PT"]["ptX"] == {"slope": 1.0, "intercept": 0.0}
        assert saved["PT"]["pt0"] == {"slope": 410.0, "intercept": -1.0}


class TestAbortAndDeenergize:
    """/deenergize halts without abort.yaml; /abort safes the igniter first."""

    FIRE = {
        "post_record_seconds": 0.3,
        "steps": [
            {"name": "arm", "actions": [[0.0, "ignition_arm", 1]]},
            {"name": "later", "actions": [[100.0, "fuel_purge", 1]]},
        ],
    }
    ABORT = {
        "post_record_seconds": 0,
        "steps": [[0.0, "ignition_arm", 0], [0.0, "lox_press", 0],
                  [0.05, "lox_purge", 1], [1.0, "lox_purge", 0]],
    }

    @classmethod
    def _engine(cls, tmp_path, abort=None, logger=None, actuators_path=None):
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir(exist_ok=True)
        (seq_dir / "fire.yaml").write_text(yaml.safe_dump(cls.FIRE))
        (seq_dir / "abort.yaml").write_text(yaml.safe_dump(abort or cls.ABORT))
        kwargs = {"sequence_dir": str(seq_dir), "logger": logger}
        if actuators_path:
            kwargs["actuators_path"] = actuators_path
        return make_engine(**kwargs)

    @staticmethod
    def _state(engine, name):
        return engine._device.actuator_states()[name].state

    def test_deenergize_halts_abort_yaml(self, tmp_path):
        engine = self._engine(tmp_path)
        engine.abort()
        abort_thread = engine._sequence_thread
        time.sleep(0.1)
        assert self._state(engine, "lox_purge") == 1

        engine.deenergize()

        abort_thread.join(timeout=1.0)
        assert not abort_thread.is_alive()
        assert self._state(engine, "lox_purge") == 0

    def test_abort_drops_the_igniter_before_waiting(self, tmp_path):
        engine = self._engine(tmp_path)
        engine._device.write_actuator("ignition_arm", 1)
        # A sequence thread that ignores the abort flag for 1 s.
        stuck = threading.Thread(target=time.sleep, args=(1.0,))
        stuck.start()
        engine._sequence_thread = stuck
        engine._sequence_active = True
        engine._sequence_name = "fire"

        aborting = threading.Thread(target=engine.abort)
        aborting.start()
        time.sleep(0.2)
        try:
            assert aborting.is_alive(), "abort should still be waiting on the thread"
            assert self._state(engine, "ignition_arm") == 0
        finally:
            aborting.join(timeout=5.0)
            engine._sequence_thread.join(timeout=5.0)

    def test_a_start_begun_before_a_halt_is_refused(self, tmp_path):
        engine = self._engine(tmp_path)
        gen = engine._abort_gen
        engine.deenergize()
        steps, post_s, fire_steps = engine._validate_fire()
        assert not engine._start_sequence(
            "fire", steps, post_s, is_fire=True, abort_gen=gen
        )

    def test_fallback_abort_reports_unwired_mains(self, tmp_path):
        needs_mains = {"post_record_seconds": 0, "steps": [[0.0, "lox_main", 0]]}
        engine = self._engine(
            tmp_path, abort=needs_mains, actuators_path=unstepped_repo_actuators(tmp_path)
        )
        engine.abort()
        assert any("can't close lox_main" in e for e in engine.event_log)

    def test_fallback_abort_stops_the_fire_recording_after_post_record(self, tmp_path):
        bad = {"post_record_seconds": 0, "steps": [[0.0, "ignition_arm", 2]]}
        logger = _StubLogger()
        engine = self._engine(tmp_path, abort=bad, logger=logger)
        engine.fire()
        time.sleep(0.1)

        engine.abort()
        assert logger.is_recording, "stopped before post_record_seconds"
        time.sleep(0.5)            # fire.yaml's post_record_seconds is 0.3
        assert not logger.is_recording

    def test_fallback_abort_never_stops_a_manual_recording(self, tmp_path):
        bad = {"post_record_seconds": 0, "steps": [[0.0, "ignition_arm", 2]]}
        logger = _StubLogger()
        logger.start_recording("manual")
        engine = self._engine(tmp_path, abort=bad, logger=logger)
        engine.fire()
        time.sleep(0.1)

        engine.abort()
        time.sleep(0.5)
        assert logger.is_recording


class TestStreamRateAndBacklog:
    """config.yaml's target_hz reaches the driver; a lagging host is reported."""

    def test_target_hz_reaches_the_driver(self):
        engine = Engine(
            channels_path=FULL_CHANNELS, actuators_path=FULL_ACTUATORS,
            stream_hz=400,
        )
        engine.start()
        try:
            _wait_until(lambda: engine.snapshot.streaming)
            assert engine.snapshot.stream_hz == 400
        finally:
            engine.stop()

    def test_rate_below_the_sysrd_minimum_is_refused(self):
        with pytest.raises(ValueError, match="200 Hz minimum"):
            Engine(
                channels_path=FULL_CHANNELS, actuators_path=FULL_ACTUATORS,
                stream_hz=150,
            )

    def test_backlog_warns_once_and_recovers(self):
        levels = iter([10_000, 10_000])
        engine = _feed(make_engine(), backlog=lambda: next(levels, 0))
        engine.start()
        try:
            _wait_until(lambda: any("back to normal" in e for e in engine.event_log))
        finally:
            engine.stop()
        assert sum("falling behind" in e for e in engine.event_log) == 1

    def test_snapshot_carries_the_backlog(self):
        engine = make_engine()
        engine.start()
        try:
            wait_for_first_batch(engine)
            assert engine.snapshot.backlog == {"device": 0, "ljm": 0}
        finally:
            engine.stop()


class TestMockStepperDefaults:
    """--mock fills missing step counts so sequences run; hardware stays strict."""

    @staticmethod
    def _engine(mock_defaults, tmp_path):
        return Engine(
            channels_path=FULL_CHANNELS, actuators_path=unstepped_repo_actuators(tmp_path),
            sequence_dir=os.path.join(os.path.dirname(REPO_ACTUATORS), "sequences"),
            mock_stepper_defaults=mock_defaults,
        )

    def test_mock_can_fire_the_shipped_sequence(self, tmp_path):
        engine = self._engine(True, tmp_path)
        assert engine.unwired_actuators == []
        assert any("MOCK: lox_main" in e for e in engine.event_log)
        engine.fire()
        try:
            assert engine._sequence_active
        finally:
            engine.stop_sequence()

    def test_without_the_flag_the_mains_stay_unwired(self, tmp_path):
        unwired = sorted(self._engine(False, tmp_path).unwired_actuators)
        assert unwired == ["fuel_main", "lox_main"]


class TestResumeMismatch:
    """Play after manual changes: refuse with the list, or keep, or converge."""

    FIRE = {
        "post_record_seconds": 0,
        "steps": [
            {"name": "arm", "actions": [[0.0, "ignition_arm", 1],
                                        [0.0, "lox_purge", 1]]},
            {"name": "later", "actions": [[100.0, "fuel_purge", 1]]},
        ],
    }

    def _paused(self, tmp_path):
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir()
        (seq_dir / "fire.yaml").write_text(yaml.safe_dump(self.FIRE))
        engine = make_engine(sequence_dir=str(seq_dir))
        engine.fire()
        time.sleep(0.1)
        engine.stop_sequence()          # pause also turns ignition_arm off
        engine.write_actuator("lox_purge", 0)
        return engine

    @staticmethod
    def _state(engine, name):
        return engine._device.actuator_states()[name].state

    def test_untouched_actuators_are_not_checked(self, tmp_path):
        engine = self._paused(tmp_path)
        engine.write_actuator("fuel_purge", 1)   # fire only sets it at T+100
        with pytest.raises(ResumeMismatch) as exc:
            engine.start_sequence()
        assert "fuel_purge" not in {d["actuator"] for d in exc.value.differences}

    def test_unknown_mode_is_refused(self, tmp_path):
        engine = self._paused(tmp_path)
        with pytest.raises(ValueError):
            engine.start_sequence(on_mismatch="maybe")


class TestIgniterSense:
    """ign_sense: raw volts on AIN13, named by config.yaml `labels` bands."""

    BANDS = {"ign_sense": {"no_ematch": [4.0, 5.0], "armed": [8.0, 10.0]}}

    @staticmethod
    def _reading(engine):
        engine.start()
        try:
            wait_for_first_batch(engine)
            return engine.snapshot.channels["ign_sense"]
        finally:
            engine.stop()

    def test_reports_volts(self):
        reading = self._reading(make_engine())
        assert reading.unit == "V"
        assert 4.3 < reading.value < 4.5     # mock: no e-match fitted
        assert reading.label is None         # no bands configured

    def test_label_from_bands(self):
        engine = Engine(
            channels_path=FULL_CHANNELS, actuators_path=FULL_ACTUATORS,
            labels=self.BANDS,
        )
        assert self._reading(engine).label == "no_ematch"

    def test_value_outside_every_band_has_no_label(self):
        engine = Engine(
            channels_path=FULL_CHANNELS, actuators_path=FULL_ACTUATORS,
            labels={"ign_sense": {"armed": [8.0, 10.0]}},
        )
        assert self._reading(engine).label is None


class TestTotalImpulse:
    """lc0 + lc1 integrated over each fire run, reset at /fire."""

    IMPULSE = {"impulse": {"channels": ["lc0", "lc1"]}}

    def _engine(self, tmp_path=None, last_action_s=0.0):
        kwargs = {"derived": self.IMPULSE}
        if tmp_path is not None:
            seq_dir = tmp_path / "sequences"
            seq_dir.mkdir()
            (seq_dir / "fire.yaml").write_text(yaml.safe_dump({
                "post_record_seconds": 0,
                "steps": [{"name": "only", "actions": [[0.0, "tank_depress", 1],
                                                       [last_action_s, "tank_depress", 0]]}],
            }))
            kwargs["sequence_dir"] = str(seq_dir)
        return make_engine(**kwargs)

    @staticmethod
    def _running(engine):
        engine._impulse, engine._impulse_running = 0.0, True

    def test_constant_thrust_integrates_over_each_fire_and_resets(self, tmp_path):
        """150 lbf for a ~0.6 s run, twice: the second total is not added to the first."""
        engine = self._engine(tmp_path, last_action_s=0.6)
        engine.update_calibration("lc0", slope=0.0, intercept=100.0)
        engine.update_calibration("lc1", slope=0.0, intercept=50.0)
        engine.start()
        try:
            _wait_until(lambda: engine.snapshot.streaming)
            totals = []
            for _ in range(2):
                engine.fire()
                _wait_until(lambda: len([e for e in engine.event_log if "Total impulse" in e])
                            > len(totals))
                totals.append(engine.snapshot.derived["total_impulse_lbf_s"])
        finally:
            engine.stop()
        for total in totals:
            assert 0.4 * 150 < total < 1.0 * 150, totals

    def test_batches_join_but_a_long_gap_is_not_bridged(self):
        engine = self._engine()
        self._running(engine)
        engine._accumulate_impulse([0.0, 0.1], {"lc0": [10.0, 10.0], "lc1": [0.0, 0.0]})
        engine._accumulate_impulse([0.2], {"lc0": [10.0], "lc1": [0.0]})
        assert engine._impulse == pytest.approx(2.0)     # 0.2 s at 10 lbf
        engine._accumulate_impulse([5.0], {"lc0": [10.0], "lc1": [0.0]})
        assert engine._impulse == pytest.approx(2.0)     # 4.8 s outage skipped

    def test_missing_sample_breaks_the_trapezoid(self):
        engine = self._engine()
        self._running(engine)
        engine._accumulate_impulse(
            [0.0, 0.1, 0.2], {"lc0": [10.0, None, 10.0], "lc1": [0.0, 0.0, 0.0]}
        )
        assert engine._impulse == 0.0

    def test_a_stale_timer_leaves_a_newer_run_alone(self):
        engine = self._engine()
        self._running(engine)
        engine._impulse_gen = 5
        engine._end_impulse(gen=4)
        assert engine._impulse_running


class TestLoxBoilingAdvisory:
    """Flag only: LOX tank (gauge + atmosphere) below saturation at tc0. The math is in test_calculations."""

    BOIL = {"lox_boiling": {"tank_channel": "pt0", "temp_channel": "tc0",
                            "atmospheric_psi": 14.7}}

    def test_transitions_are_logged_once(self):
        engine = make_engine(derived=self.BOIL)
        tank_volts = {"v": 0.0}                   # 0 psig: below saturation
        _feed(engine, volts={"tc0": -0.006062}, cjc=25.0)   # Type T: E(-170 C) - E(25 C)
        engine._device.stream_read = _override(engine._device.stream_read, "pt0",
                                                lambda: tank_volts["v"])
        engine.start()
        try:
            # The snapshot is published just after the event is logged, so wait on both.
            _wait_until(lambda: any("ADVISORY: LOX tank below saturation" in e
                                    for e in engine.event_log)
                        and engine.snapshot.derived["lox_boiling_advisory"] is True)
            time.sleep(0.3)
            tank_volts["v"] = 0.25                 # 100 psig: above
            _wait_until(lambda: any("ADVISORY cleared" in e for e in engine.event_log)
                        and engine.snapshot.derived["lox_boiling_advisory"] is False)
        finally:
            engine.stop()
        assert sum("ADVISORY: LOX tank below saturation" in e for e in engine.event_log) == 1

_DERIVED_KEYS = {
    "lox_mass_flow_rate_kg_s", "fuel_mass_flow_rate_kg_s", "mixture_ratio",
    "total_impulse_lbf_s", "lox_boiling_advisory",
}


class _StubLogger:
    """Minimal Logger stand-in for asserting recording start/stop calls."""

    def __init__(self):
        self._recording = False
        self.stop_calls = 0
        self.start_calls = 0
        self.current_path = ""

    @property
    def is_recording(self):
        return self._recording

    def start_recording(self, prefix="data"):
        self.start_calls += 1
        self._recording = True
        self.current_path = f"{prefix}_{self.start_calls}.csv"
        return self.current_path

    def stop_recording(self):
        self.stop_calls += 1
        self._recording = False

    def write_row(self, row_vals):
        pass

    def write_event(self, row):
        pass


class TestColdJunctionPoll:
    """A failed CJC/photogate read is logged and blanks the value, never a guessed CJC."""

    def test_failed_cjc_read_is_logged_once_blanks_the_tc_and_recovers(self):
        cjc = {"fail": True}

        def read():
            if cjc["fail"]:
                raise RuntimeError("LJM timeout")
            return 21.0

        engine = _feed(make_engine(), cjc=read)
        engine.start()
        try:
            _wait_until(lambda: engine.snapshot.channels.get("tc0") is not None)
            time.sleep(1.2)                    # two failed polls
            assert engine.snapshot.channels["tc0"].value is None
            failures = [e for e in engine.event_log if "CJC read FAILED" in e]
            assert len(failures) == 1 and "LJM timeout" in failures[0]

            cjc["fail"] = False
            _wait_until(lambda: engine.snapshot.channels["tc0"].value is not None)
            assert any("CJC read recovered" in e for e in engine.event_log)
        finally:
            engine.stop()

    def test_failed_photogate_read_is_logged_and_blanks_the_level(self):
        engine = _feed(make_engine(), dio=_raise)
        engine.start()
        try:
            _wait_until(lambda: any("DIO input read FAILED" in e for e in engine.event_log))
            time.sleep(0.2)
            assert engine.snapshot.channels["pos_lox_main"].value is None
        finally:
            engine.stop()


class TestMainPosition:
    """Photogate blocked = closed; clear = opening/closing during a burst, else open."""

    @staticmethod
    def _position(level, state, moving):
        dio = {} if level is None else {"pos_lox_main": level}
        engine = _feed(make_engine(), dio=lambda: dict(dio),
                       actuators={"lox_main": ActuatorReading(state=state, moving=moving)})
        engine.start()
        try:
            time.sleep(0.7)                    # past an out-of-band poll
            return engine.snapshot.actuators["lox_main"].position
        finally:
            del engine._device.actuator_states   # a faked moving main would stall stop()
            engine.stop()

    @pytest.mark.parametrize("level, state, moving, expected", [
        (1, 0, False, "closed"),
        (1, 1, True,  "closed"),    # opening, flag still in the beam
        (0, 1, True,  "opening"),
        (0, 1, False, "open"),
        (0, 0, True,  "closing"),
        (0, 0, False, "open"),      # close finished short of the beam
        (None, 1, False, None),     # no photogate reading
    ])
    def test_position(self, level, state, moving, expected):
        assert self._position(level, state, moving) == expected

    def test_vent_sense_reports_power_and_warns_when_unpowered(self):
        sense = {"fuel_vent_sense": 1}         # vent commanded off, sense powered
        engine = _feed(make_engine(), dio=lambda: dict(sense))
        warnings = lambda: [e for e in engine.event_log if "sense reads" in e]
        engine.start()
        try:
            _wait_until(lambda: warnings(), timeout=3.0)
            assert engine.snapshot.actuators["fuel_vent"].position == "powered"
            assert "fuel_vent commanded OFF but its sense reads powered" in warnings()[0]

            sense["fuel_vent_sense"] = 0
            _wait_until(lambda: engine.snapshot.actuators["fuel_vent"].position == "off")
            time.sleep(1.2)                    # off and off agree: no new warning
            assert len(warnings()) == 1
        finally:
            engine.stop()


class TestShutdown:
    """stop() on live hardware runs abort.yaml to its last step, then closes."""

    ABORT = {
        "post_record_seconds": 3.0,
        "steps": [[0.0, "ignition_arm", 0], [0.0, "lox_main", 0],
                  [0.0, "lox_press", 0], [0.05, "lox_purge", 1],
                  [0.8, "lox_purge", 0]],
    }

    def _engine(self, tmp_path, abort=None, logger=None):
        """Started engine whose device records writes, CJC polls and the close."""
        seq_dir = tmp_path / "sequences"
        seq_dir.mkdir(exist_ok=True)
        (seq_dir / "abort.yaml").write_text(yaml.safe_dump(abort or self.ABORT))
        engine = make_engine(sequence_dir=str(seq_dir), logger=logger)

        events = []
        dev = engine._device
        write, close, cjc = dev.write_actuator, dev.close, dev.read_cjc_celsius

        def rec_write(name, state):
            write(name, state)
            events.append(("write", (name, state), time.perf_counter()))

        def rec_close():
            moving = any(r.moving for r in dev.actuator_states().values())
            events.append(("close", moving, time.perf_counter()))
            close()

        def rec_cjc():
            events.append(("cjc", None, time.perf_counter()))
            return cjc()

        dev.write_actuator, dev.close, dev.read_cjc_celsius = rec_write, rec_close, rec_cjc
        engine.start()
        wait_for_first_batch(engine)
        return engine, events

    @staticmethod
    def _writes(events):
        return [detail for kind, detail, _ in events if kind == "write"]

    @staticmethod
    def _close_index(events):
        return next(i for i, e in enumerate(events) if e[0] == "close")

    def test_idle_shutdown_skips_abort_yaml(self, tmp_path):
        engine, events = self._engine(tmp_path)
        engine.stop()
        assert self._writes(events) == []
        assert not any("Hardware live" in line for line in engine.event_log)

    def test_live_shutdown_runs_every_abort_step_before_closing(self, tmp_path):
        engine, events = self._engine(tmp_path)
        engine.write_actuator("lox_press", 1)
        engine.write_actuator("lox_main", 1)
        events.clear()

        engine.stop()

        steps = [tuple(s[1:]) for s in self.ABORT["steps"]]
        assert self._writes(events)[-len(steps):] == steps
        close = self._close_index(events)
        assert all(e[0] != "write" for e in events[close:])
        assert events[close][1] is False, "a main was still moving at close"

    def test_mains_burst_finishes_before_close(self, tmp_path):
        engine, events = self._engine(
            tmp_path, abort={"post_record_seconds": 0,
                             "steps": [[0.0, "lox_main", 0]]})
        engine.write_actuator("lox_main", 1)
        events.clear()

        engine.stop()

        burst = self._writes(events).index(("lox_main", 0))
        close = self._close_index(events)
        assert events[close][1] is False
        assert events[close][2] - events[burst][2] >= 0.2   # 400 steps at 2000 Hz

    def test_stream_keeps_feeding_the_watchdog_during_the_abort(self, tmp_path):
        engine, events = self._engine(tmp_path)
        engine.write_actuator("lox_press", 1)
        events.clear()

        engine.stop()

        on  = next(t for kind, d, t in events if d == ("lox_purge", 1))
        off = next(t for kind, d, t in events if d == ("lox_purge", 0))
        assert any(kind == "cjc" and on < t < off for kind, _, t in events)

    def test_post_record_window_is_not_waited_for(self, tmp_path):
        engine, _ = self._engine(tmp_path, logger=_StubLogger())
        engine.write_actuator("lox_press", 1)

        start = time.perf_counter()
        engine.stop()

        assert time.perf_counter() - start < 2.0   # last step 0.8 s, post 3 s

    def test_shutdown_during_an_abort_waits_for_it_without_rerunning(self, tmp_path):
        engine, events = self._engine(tmp_path)
        engine.write_actuator("lox_press", 1)
        engine.abort()

        engine.stop()

        writes = self._writes(events)
        assert writes.count(("lox_purge", 1)) == 1
        assert writes.count(("lox_purge", 0)) == 1
        close = self._close_index(events)
        assert all(e[0] != "write" for e in events[close:])


