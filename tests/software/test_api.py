"""tests/software/test_api.py: HTTP routes via TestClient on a mock Engine."""

import tempfile
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient

import daq.api as api_module
from daq.api import app
from daq.logger import Logger

from tests.software._helpers import make_engine, unstepped_repo_actuators, wait_for_first_batch


def _wait_until_idle(api_client, timeout=30.0):
    """
    Block until the engine has no active sequence and no live sequence thread
    (an abort cycle takes ~10 s). Asks the engine, not the lagging snapshot.
    """
    engine = api_module._engine
    deadline = time.time() + timeout
    while time.time() < deadline:
        thread = engine._sequence_thread
        if not engine._sequence_active and not (thread and thread.is_alive()):
            return
        time.sleep(0.1)
    raise AssertionError(f"engine still busy after {timeout} s")


def _ensure_idle(api_client, timeout=60.0):
    """Halt whatever an earlier test left running (/deenergize), then wait."""
    api_client.post("/deenergize")
    _wait_until_idle(api_client, timeout=timeout)


def _start(api_client, path):
    """POST /fire or /sequence/start; it must answer 200 and really start."""
    r = api_client.post(path)
    assert r.status_code == 200, r.text
    assert api_module._engine._sequence_active, f"POST {path}: 200 but no start"
    return r.json()


@pytest.fixture(scope="module")
def api_client():
    """Stand up engine + API for the full module test run."""
    engine = make_engine()
    logger = Logger(output_dir=tempfile.mkdtemp(), channels=engine.channel_specs)
    logger.open()
    engine.start()
    api_module.set_engine(engine, logger)
    wait_for_first_batch(engine)

    client = TestClient(app)
    yield client

    engine.stop()
    logger.close()


class TestAPI:

    def test_status_ok(self, api_client):
        r = api_client.get("/status")
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert "stream_hz" in data
        assert "backlog" in data

    def test_status_reports_unwired_actuators(self, tmp_path):
        """Mains with no step counts are reported as unwired."""
        prev_engine, prev_logger = api_module._engine, api_module._logger
        api_module.set_engine(make_engine(actuators_path=unstepped_repo_actuators(tmp_path)))
        try:
            data = TestClient(app).get("/status").json()
        finally:
            api_module.set_engine(prev_engine, prev_logger)
        assert sorted(data["unwired_actuators"]) == ["fuel_main", "lox_main"]

    def test_snapshot_channels_are_manifest_keyed(self, api_client):
        r = api_client.get("/snapshot")
        assert r.status_code == 200
        channels = r.json()["channels"]
        assert "pt0" in channels
        assert channels["pt0"]["value"] is not None
        assert channels["pt0"]["unit"] == "Pa"

    def test_snapshot_carries_derived_values(self, api_client):
        derived = api_client.get("/snapshot").json()["derived"]
        assert set(derived) == {
            "lox_mass_flow_rate_kg_s", "fuel_mass_flow_rate_kg_s", "mixture_ratio",
            "total_impulse_lbf_s", "lox_boiling_advisory",
        }

    def test_actuators_endpoint(self, api_client):
        r = api_client.get("/actuators")
        assert r.status_code == 200
        data = r.json()
        assert "lox_main" in data
        assert data["lox_main"]["state"] in (0, 1)
        assert isinstance(data["lox_main"]["moving"], bool)

    def test_status_reports_null_name_when_idle(self, api_client):
        _ensure_idle(api_client)
        time.sleep(0.2)   # a batch after going idle
        assert api_client.get("/status").json()["sequence_name"] is None

    def test_fire_conflict(self, api_client):
        _ensure_idle(api_client)
        _start(api_client, "/fire")
        r = api_client.post("/fire")
        assert r.status_code == 409
        api_client.post("/sequence/stop")

    def test_sequence_get_returns_named_steps(self, api_client):
        r = api_client.get("/sequence")
        assert r.status_code == 200
        steps = r.json()["steps"]
        # Content is Liquids' call (fire.yaml Rev 2); only the shape is checked here.
        assert steps and all(s["name"] and s["actions"] for s in steps)

    def test_sequence_stop_resets_timer_when_idle(self, api_client):
        _ensure_idle(api_client)
        seek = api_client.post("/sequence/time", json={"seconds": 5.0})
        assert seek.status_code == 200
        assert seek.json()["sequence_time_ms"] == 5000

        stopped = api_client.post("/sequence/stop")

        assert stopped.status_code == 200
        assert stopped.json()["sequence_time_ms"] == 0

    def test_sequence_start_conflicts_with_active_fire(self, api_client):
        _ensure_idle(api_client)
        _start(api_client, "/fire")
        r = api_client.post("/sequence/start")
        assert r.status_code == 409
        api_client.post("/sequence/stop")   # fast: no abort.yaml tail to drain

# -- Data Freshness --------------------------

class TestDataFreshnessAPI:
    """API-level stale-data behavior: soft signal on /status, hard 500 on /snapshot."""

    def test_status_has_freshness_fields_when_fresh(self, api_client):
        r = api_client.get("/status")
        assert r.status_code == 200
        data = r.json()
        assert "stale" in data
        assert "data_age_s" in data
        assert data["stale"] is False

    def test_snapshot_has_data_age_when_fresh(self, api_client):
        r = api_client.get("/snapshot")
        assert r.status_code == 200
        assert "data_age_s" in r.json()

# -- Foreground Write Mutex ------------------------

class _BlockingStubEngine:
    """Engine double that holds _control_lock until released (the mock is too fast)."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []

    def set_state_listener(self, listener):
        pass

    def _block(self, name, result=None):
        self.calls.append(name)
        self.entered.set()
        self.release.wait(timeout=5.0)
        return result

    def write_actuator(self, name, state):
        self._block("write_actuator")

    def fire(self):
        self._block("fire")

    def abort(self):
        self.calls.append("abort")

    def deenergize(self):
        self.calls.append("deenergize")

    def start_sequence(self):
        return self._block(
            "start_sequence",
            {"step": None, "server_time_ms": 0, "sequence_time_ms": 0},
        )

    @property
    def snapshot(self):
        return types.SimpleNamespace(sequence_active=False, sequence_name="")


@pytest.fixture
def stub_client():
    """Swap in _BlockingStubEngine, restoring the real engine afterwards."""
    prev_engine, prev_logger = api_module._engine, api_module._logger
    stub = _BlockingStubEngine()
    api_module.set_engine(stub)
    try:
        yield TestClient(app), stub
    finally:
        api_module.set_engine(prev_engine, prev_logger)


class TestControlLockSynchronization:
    """Busy lock: /actuator, /fire, /sequence/* get 423; /abort, /deenergize skip it."""

    def test_actuator_busy_returns_423(self, stub_client):
        client, stub = stub_client
        result = {}

        def call_first():
            result["r1"] = client.post(
                "/actuator", json={"name": "lox_main", "state": 1}
            )

        t1 = threading.Thread(target=call_first)
        t1.start()
        assert stub.entered.wait(timeout=2.0), "first call never entered the guard"

        r2 = client.post("/actuator", json={"name": "lox_main", "state": 1})
        assert r2.status_code == 423
        assert r2.json() == {"detail": "busy"}

        stub.release.set()
        t1.join(timeout=2.0)
        assert result["r1"].status_code == 200

    def test_actuator_busy_blocks_sequence_start_with_423(self, stub_client):
        """One lock shared across the whole discard group, not per-route:
        an /actuator command in flight also discards /sequence/start."""
        client, stub = stub_client

        t1 = threading.Thread(
            target=lambda: client.post(
                "/actuator", json={"name": "lox_main", "state": 1}
            )
        )
        t1.start()
        assert stub.entered.wait(timeout=2.0)

        r2 = client.post("/sequence/start")
        assert r2.status_code == 423
        assert "start_sequence" not in stub.calls

        stub.release.set()
        t1.join(timeout=2.0)

    def test_abort_and_deenergize_skip_a_busy_lock(self, stub_client):
        client, stub = stub_client
        t1 = threading.Thread(
            target=lambda: client.post(
                "/actuator", json={"name": "lox_main", "state": 1}
            )
        )
        t1.start()
        assert stub.entered.wait(timeout=2.0)
        try:
            for path, call in (("/abort", "abort"), ("/deenergize", "deenergize")):
                t0 = time.perf_counter()
                r = client.post(path)
                assert r.status_code == 200
                assert time.perf_counter() - t0 < 0.5, f"{path} waited for the lock"
                assert stub.calls[-1] == call
        finally:
            stub.release.set()
            t1.join(timeout=2.0)
