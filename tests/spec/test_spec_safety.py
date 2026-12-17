"""Safety invariants, rows 1-26 of LQD-DAQ_test_audit.md section 3."""

import threading
import time

import pytest

from tests.spec.cart import (
    IGNITER_FIRE_PIN, LJM_NAMES_AVAILABLE, MAIN_IDS, MAINS, RELAY_VALVES,
    SAFE_VALVES, command, dio_number, finish, fire_at, make_live, ready,
    seq_state, wait_state,
)

ABORT_DONE_S = 25        # abort.yaml plus its post-record window, with margin
SAFING_PINS = [pin for pin, _ in RELAY_VALVES.values()] + [IGNITER_FIRE_PIN]


def _active(cart):
    return cart.client.get("/status").json()["sequence_active"]


def _abort_finished(cart):
    cart.wait_for(lambda: _active(cart), 1)     # /status lags a transition by a batch
    cart.wait_for(lambda: not _active(cart), ABORT_DONE_S)


def _writes_since(cart, t0, pins=None):
    return [(n, v) for t, n, v in list(cart.t7.writes) if t > t0 and (pins is None or n in pins)]


# -- rows 1, 2: shipped abort.yaml on the shipped manifest ------------------

def test_abort_ends_with_presses_vents_igniter_and_mains_safe(cart):
    """RQ.NLFS.00007 (row 1): after abort.yaml finishes, every non-purge actuator is in the safe state and both mains are closed."""
    make_live(cart)
    assert cart.client.post("/abort").status_code == 200
    _abort_finished(cart)
    others = {k: v for k, v in cart.t7.valves().items() if "purge" not in k}
    assert others == {k: v for k, v in SAFE_VALVES.items() if "purge" not in k}
    assert not cart.t7.igniter_live()
    assert cart.t7.main_steps == {m: 0 for m in MAIN_IDS}
    finish(cart)


@pytest.mark.xfail(strict=True, reason="pending Liquids yaml review: abort.yaml closes (energises) both purges at T+10 s")
def test_abort_ends_with_purges_in_the_deenergised_state(cart):
    """RQ.NLFS.00007 / safe-state decision 2026-12-15 (row 1, Q1b): after abort.yaml finishes, both NO purges are open."""
    make_live(cart)
    cart.client.post("/abort")
    _abort_finished(cart)
    try:
        assert cart.t7.valve("lox_purge") == "open"
        assert cart.t7.valve("fuel_purge") == "open"
    finally:
        finish(cart)


def test_abort_safes_every_wired_actuator_at_t0(cart):
    """RQ.NLFS.00007 (row 2): within a second of /abort every relay is de-energised, the igniter is off and both mains are closed."""
    make_live(cart)
    t0 = time.perf_counter()
    cart.client.post("/abort")
    cart.wait_for(lambda: cart.t7.valves() == SAFE_VALVES and cart.t7.main_steps == {m: 0 for m in MAIN_IDS}, 1.0)
    assert not cart.t7.igniter_live()
    written = {n for n, _ in _writes_since(cart, t0)}
    assert set(SAFING_PINS) <= written
    assert all(v in (0, 1) for _, v in _writes_since(cart, t0, SAFING_PINS))
    finish(cart)


# -- row 3: /abort is never refused ----------------------------------------

def _state_running(cart):
    fire_at(cart, 1.5)


def _state_paused(cart):
    fire_at(cart, 1.5)
    cart.client.post("/sequence/stop")


def _state_completed(cart):
    fire_at(cart, 30)
    wait_state(cart, "completed", 10)


def _state_mid_abort(cart):
    cart.client.post("/abort")


def _state_lock_held(cart):
    threading.Thread(target=lambda: cart.client.post("/actuator", json={"name": "lox_main", "state": 1}), daemon=True).start()
    time.sleep(0.02)


def _state_comms_down(cart):
    cart.t7.fail_reads = 10_000
    cart.wait_for(lambda: cart.client.get("/status").json()["stale"], 5)


@pytest.mark.parametrize("arrange", [
    lambda cart: None, _state_running, _state_paused, _state_completed,
    _state_mid_abort, _state_lock_held, _state_comms_down,
], ids=["idle", "running", "paused", "completed", "mid_abort", "lock_held", "comms_down"])
def test_abort_returns_200_in_every_state(cart, arrange):
    """RQ.NLFS.00007 / handoff (row 3): /abort answers 200 at once whatever the state."""
    ready(cart)
    arrange(cart)
    t = time.monotonic()
    r = cart.client.post("/abort")
    assert r.status_code == 200
    assert time.monotonic() - t < 1.0
    cart.t7.fail_reads = 0
    time.sleep(0.6)       # let a held burst finish before the cleanup
    finish(cart)


# -- row 4 ------------------------------------------------------------------

def test_abort_drops_the_igniter_fire_line_first(cart):
    """RQ.NLFS.00007 / A4 (row 4): the first output write after /abort takes the igniter fire line to its off level."""
    fire_at(cart, 4.2)
    cart.wait_for(cart.t7.igniter_live, 1)
    t0 = time.perf_counter()
    cart.client.post("/abort")
    first = _writes_since(cart, t0)[0]
    assert first == (IGNITER_FIRE_PIN, 0)
    finish(cart)


# -- row 5 ------------------------------------------------------------------

@pytest.mark.parametrize("text", ["steps: [unclosed", ""], ids=["unparseable", "empty"])
def test_abort_without_a_usable_abort_yaml_still_safes_everything(make_cart, text):
    """RQ.NLFS.00007 / FC.NLFS.LQDDAQ.5 (row 5): abort.yaml that can't load still leaves every output de-energised and the mains closed."""
    cart = make_cart({"abort.yaml": text})
    make_live(cart)
    assert cart.client.post("/abort").status_code == 200
    cart.wait_for(lambda: cart.t7.valves() == SAFE_VALVES and cart.t7.main_steps == {m: 0 for m in MAIN_IDS}, 2)
    assert not cart.t7.igniter_live()
    finish(cart)


# -- row 6 ------------------------------------------------------------------

def _bursts(cart, main):
    step_dio = dio_number(MAINS[main][0])
    return [w for w in cart.t7.writes if w[1] == f"DIO{step_dio}_EF_ENABLE" and w[2] == 1]


def test_a_main_commanded_to_its_current_state_gets_no_pulses(cart):
    """Cold-flow finding (row 6): close on a closed main, or open on an open one, sends no step burst."""
    ready(cart)
    command(cart, "lox_main", 0)
    assert _bursts(cart, "lox_main") == []
    command(cart, "lox_main", 1)
    cart.wait_for(lambda: not cart.client.get("/actuators").json()["lox_main"]["moving"], 2)
    command(cart, "lox_main", 1)
    assert len(_bursts(cart, "lox_main")) == 1
    assert cart.t7.main_steps["lox_main"] == MAINS["lox_main"][2]
    finish(cart)


def test_abort_with_the_mains_closed_sends_them_no_pulses(cart):
    """Cold-flow finding (row 6): abort.yaml's main close on already-closed mains steps nothing."""
    cart.client.post("/abort")
    time.sleep(0.5)
    assert all(_bursts(cart, m) == [] for m in MAIN_IDS)
    assert cart.t7.main_steps == {m: 0 for m in MAIN_IDS}
    finish(cart)


# -- row 7 ------------------------------------------------------------------

def test_deenergize_halts_the_fire_and_de_energises_every_output(cart):
    """Handoff /deenergize (row 7): the fire stops as aborted, every relay and igniter line goes off, the mains stay where they are."""
    for name in ("lox_press", "fuel_press", "fuel_vent", "tank_depress"):
        command(cart, name, 1)
    fire_at(cart, 5.5)
    cart.wait_for(lambda: cart.t7.main_steps["fuel_main"] > 0, 2)
    steps = dict(cart.t7.main_steps)
    assert cart.client.post("/deenergize").status_code == 200
    assert cart.t7.valves() == SAFE_VALVES
    assert not cart.t7.igniter_live()
    wait_state(cart, "aborted")
    time.sleep(0.5)
    assert cart.t7.valves() == SAFE_VALVES      # nothing re-applied after the halt
    assert cart.t7.main_steps == steps
    finish(cart)


# -- rows 8, 9, 10: watchdog and connect ------------------------------------

def _mask(pins):
    return sum(1 << dio_number(p) for p in pins)


def test_watchdog_flash_defaults_put_relays_off_and_igniter_low(cart):
    """FC.NLFS.LJ.2 / A4 (row 8): the watchdog defaults drive every relay line high (off) and the igniter fire line low, timeout <= 5 s."""
    reg = cart.t7.registers
    assert reg.get("WATCHDOG_ENABLE_DEFAULT") == 1
    assert 0 < reg["WATCHDOG_TIMEOUT_S_DEFAULT"] <= 5
    assert reg.get("WATCHDOG_DIO_ENABLE_DEFAULT") == 1
    relays = _mask(p for p, _ in RELAY_VALVES.values())
    ign = _mask([IGNITER_FIRE_PIN])
    inhibit = int(reg.get("WATCHDOG_DIO_INHIBIT_DEFAULT", 0))
    assert inhibit & (relays | ign) == 0
    assert int(reg["WATCHDOG_DIO_DIRECTION_DEFAULT"]) & (relays | ign) == relays | ign
    state = int(reg["WATCHDOG_DIO_STATE_DEFAULT"])
    assert state & relays == relays
    assert state & ign == 0


def test_every_output_is_safed_before_the_watchdog_and_the_stream(cart):
    """FC.NLFS.LJ.2 (row 9): on connect each relay line is written off and the igniter low before any watchdog register and before streaming."""
    writes = list(cart.t7.writes)
    first_wd = min(t for t, n, _ in writes if n.startswith("WATCHDOG_"))
    for pin in SAFING_PINS:
        t, v = cart.t7.pin_history(pin)[0]
        assert v == (0 if pin == IGNITER_FIRE_PIN else 1), pin
        assert t < first_wd and t < cart.t7.stream_started_at, pin


@pytest.mark.parametrize("how", ["/sequence/stop", "/deenergize", "/abort"])
def test_igniter_fire_line_is_low_at_idle_and_after_safing(cart, how):
    """A4 / fire-day bug (row 10): the fire pin is low at idle and goes low on pause, deenergize and abort."""
    assert not cart.t7.igniter_live()
    fire_at(cart, 4.2)
    cart.wait_for(cart.t7.igniter_live, 1)
    cart.client.post(how)
    assert not cart.t7.igniter_live()
    finish(cart)


# -- row 11 -----------------------------------------------------------------

@pytest.mark.skip(reason="row 11: shutdown is only reachable through the conftest teardown; no black-box hook to stop the engine")
def test_shutdown_with_outputs_live_runs_abort_first():
    """Handoff shutdown (row 11)."""


# -- row 12 -----------------------------------------------------------------

def test_comms_loss_during_a_fire_aborts_and_safes(cart):
    """Handoff comms loss (row 12): a cable pull mid-fire leaves the state aborted, outputs safe, and /sequence/start refused."""
    fire_at(cart, 4.2)
    cart.wait_for(cart.t7.igniter_live, 1)
    cart.t7.fail_reads = 6
    wait_state(cart, "aborted", 15)
    ready(cart)
    cart.wait_for(lambda: cart.t7.valves() == SAFE_VALVES, 2)
    assert not cart.t7.igniter_live()
    assert cart.client.post("/sequence/start", json={"on_mismatch": "keep"}).status_code == 409
    finish(cart)


# -- row 13 -----------------------------------------------------------------

@pytest.mark.skip(reason="FC.NLFS.LQDDAQ.2(2) leaning drop (decisions 2026-12-15): DAQ is the single point of control")
def test_no_clients_left_triggers_abort():
    """FC.NLFS.LQDDAQ.2(2) (row 13)."""


# -- rows 14, 15 ------------------------------------------------------------

def test_stale_data_gives_500_on_snapshot_and_stale_status(cart):
    """FC.NLFS.LQDDAQ.1 (row 14): data older than 1 s makes /snapshot 500 while /status stays 200 with stale true."""
    ready(cart)
    assert cart.client.get("/snapshot").status_code == 200
    cart.t7.fail_reads = 10_000
    cart.wait_for(lambda: cart.client.get("/status").json()["stale"], 5)
    s = cart.client.get("/status")
    assert s.status_code == 200 and s.json()["data_age_s"] > 1.0
    assert cart.client.get("/snapshot").status_code == 500
    cart.t7.fail_reads = 0
    ready(cart)
    assert cart.client.get("/snapshot").status_code == 200


def test_sse_during_an_outage_reports_stale_and_keeps_last_values(cart):
    """FC.NLFS.LQDDAQ.2(1) / FC.NLFS.LD.2 (row 15): frames during an outage say stale or not streaming and keep the last readings."""
    from daq.api import app
    from tests.spec.cart import sse_messages
    ready(cart)
    cart.t7.ain["AIN0"] = 1.0
    cart.wait_for(lambda: cart.client.get("/snapshot").json()["channels"]["pt0"]["value"] not in (None, 0.0))
    before = cart.client.get("/snapshot").json()["channels"]["pt0"]["value"]
    cart.t7.fail_reads = 10_000
    cart.wait_for(lambda: cart.client.get("/status").json()["stale"], 5)
    _, msg = sse_messages(app, 3)[-1]
    p = msg["payload"]
    assert p["is_stale"] or not p["streaming"]
    assert p["sensors"]["pt0"]["readout"] == pytest.approx(before)
    cart.t7.fail_reads = 0


# -- rows 16, 17 ------------------------------------------------------------

def _http(cart):
    """Client that returns a server crash as a 500, as uvicorn would, instead of raising it into the test."""
    from fastapi.testclient import TestClient
    from daq.api import app
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.xfail(strict=True, reason="found 2026-12-15: /log/start into an unwritable dir is an unhandled 500 and /logger.error stays null")
def test_a_recording_that_cannot_be_opened_shows_in_logger_error(cart):
    """FC.NLFS.LQDDAQ.4 (row 16): a recording that can't be created is reported on the logger status endpoint."""
    cart.data_dir.mkdir(exist_ok=True)
    cart.data_dir.chmod(0o500)
    try:
        _http(cart).post("/log/start", json={"prefix": "nodisk"})
        cart.wait_for(lambda: cart.client.get("/logger").json()["error"], 3)
    finally:
        cart.data_dir.chmod(0o700)


def test_a_full_disk_mid_recording_shows_in_logger_error(cart):
    """FC.NLFS.LQDDAQ.4 (row 16): writes failing with ENOSPC during a recording show up in /logger.error."""
    import datetime
    cart.data_dir.mkdir(exist_ok=True)
    now = datetime.datetime.now()
    for s in range(-1, 4):      # the recording's name carries a seconds stamp
        stamp = (now + datetime.timedelta(seconds=s)).strftime("%Y%m%d_%H%M%S")
        link = cart.data_dir / f"full_{stamp}.csv"
        if not link.exists():
            link.symlink_to("/dev/full")
    ready(cart)
    r = cart.client.post("/log/start", json={"prefix": "full"})
    assert r.status_code == 200, r.text
    assert (cart.data_dir / r.json()["path"].split("/")[-1]).is_symlink()
    cart.wait_for(lambda: cart.client.get("/logger").json()["error"], 5)
    _http(cart).post("/log/stop")


def test_an_ljm_write_failure_on_actuator_is_not_2xx(cart):
    """FC.NLFS.LQDDAQ.5 (row 17): a failed output write answers with a failure status."""
    ready(cart)
    cart.t7.fail_writes = 1
    r = _http(cart).post("/actuator", json={"name": "lox_press", "state": 1})
    assert not 200 <= r.status_code < 300


@pytest.mark.xfail(strict=True, reason="found 2026-12-15: a failed /actuator write leaves nothing in /events (handoff: every command is logged)")
def test_an_ljm_write_failure_on_actuator_is_logged(cart):
    """FC.NLFS.LQDDAQ.5 / handoff event log (row 17): the failed command and its error appear in /events."""
    ready(cart)
    n = len(cart.client.get("/events?last_n=500").json()["events"])
    cart.t7.fail_writes = 1
    _http(cart).post("/actuator", json={"name": "lox_press", "state": 1})
    new = cart.client.get("/events?last_n=500").json()["events"][n:]
    assert any("lox_press" in e and ("fail" in e.lower() or "error" in e.lower()) for e in new), new


# -- rows 18, 19 ------------------------------------------------------------

def test_manual_actuator_is_refused_while_abort_runs(cart):
    """Handoff /abort (row 18): /actuator returns 409 until abort.yaml finishes, and the valve doesn't move."""
    cart.client.post("/abort")
    r = cart.client.post("/actuator", json={"name": "lox_press", "state": 1})
    assert r.status_code == 409
    assert cart.t7.valve("lox_press") == "closed"
    finish(cart)


@pytest.mark.parametrize("how", ["/abort", "/deenergize"])
def test_resume_is_refused_after_a_safing_until_a_fresh_fire(cart, how):
    """Handoff /sequence/start (row 19): after abort or deenergize, resume is 409; /fire starts again."""
    fire_at(cart, 1.5)
    cart.client.post(how)
    for mode in ("refuse", "keep", "converge"):
        assert cart.client.post("/sequence/start", json={"on_mismatch": mode}).status_code == 409
    cart.client.post("/deenergize")      # end the abort so /fire is allowed
    time.sleep(0.2)
    cart.wait_for(lambda: not _active(cart), 3)
    assert cart.client.post("/fire").status_code == 200
    finish(cart)


# -- row 20 -----------------------------------------------------------------

def test_pause_turns_off_only_the_igniter_lines(cart):
    """Handoff /sequence/stop (row 20): pause writes the igniter lines off and nothing else."""
    command(cart, "lox_press", 1)
    fire_at(cart, 4.2)
    cart.wait_for(cart.t7.igniter_live, 1)
    valves, steps = cart.t7.valves(), dict(cart.t7.main_steps)
    t0 = time.perf_counter()
    cart.client.post("/sequence/stop")
    time.sleep(0.3)
    assert {n for n, _ in _writes_since(cart, t0) if n in SAFING_PINS or n.startswith("DIO")} <= {IGNITER_FIRE_PIN}
    assert not cart.t7.igniter_live()
    assert cart.t7.valves() == valves and cart.t7.main_steps == steps
    finish(cart)


# -- row 21: #34 ------------------------------------------------------------

def test_play_after_completion_writes_nothing(cart):
    """#34 (row 21): after a fire completes, /sequence/start re-applies no fire action."""
    fire_at(cart, 30)
    wait_state(cart, "completed", 10)
    t0 = time.perf_counter()
    cart.client.post("/sequence/start", json={"on_mismatch": "keep"})
    time.sleep(1.5)
    assert _writes_since(cart, t0, SAFING_PINS) == []
    finish(cart)


@pytest.mark.xfail(strict=True, reason="#34: Play after a Stop reset should be 409 ('use /fire'); decision 2026-12-15")
def test_play_after_a_stop_reset_is_409_and_writes_nothing(cart):
    """#34 decision 2026-12-15 (row 21, Q3): after completion, Stop resets the clock; Play is then 409 and re-runs nothing."""
    fire_at(cart, 30)
    wait_state(cart, "completed", 10)
    cart.client.post("/sequence/stop")
    t0 = time.perf_counter()
    r = cart.client.post("/sequence/start", json={"on_mismatch": "keep"})
    time.sleep(1.5)
    try:
        assert r.status_code == 409
        assert _writes_since(cart, t0, SAFING_PINS) == []
    finally:
        finish(cart)


@pytest.mark.xfail(strict=True, reason="#34: Play after a Stop reset should be 409 ('use /fire'); decision 2026-12-15")
def test_play_after_a_paused_stop_reset_is_409(cart):
    """#34 decision 2026-12-15 (row 21): Stop again on a paused fire resets the clock; Play is then 409."""
    fire_at(cart, 4.2)
    cart.client.post("/sequence/stop")
    cart.client.post("/sequence/time", json={"seconds": 30})
    cart.client.post("/sequence/stop")
    r = cart.client.post("/sequence/start", json={"on_mismatch": "keep"})
    finish(cart)
    assert r.status_code == 409


# -- row 22 -----------------------------------------------------------------


def _shipped(name):
    import os
    return open(os.path.join(os.path.dirname(__file__), "..", "..", "sequences", name)).read()


@pytest.mark.parametrize("old,new", [
    (r'"lox_press",\s*0', '"no_such_valve", 0'),
    (r'"lox_purge",\s*0', '"lox_purge", 2'),
], ids=["unknown_actuator", "state_2"])
def test_fire_with_a_bad_action_is_409_and_writes_nothing(make_cart, old, new):
    """Handoff /fire (row 22): an unknown actuator or a state outside {0,1} refuses the whole fire with 409 and no writes."""
    import re
    text, n = re.subn(old, new, _shipped("fire.yaml"), count=1)
    assert n == 1                # the edit must land, else the test proves nothing
    cart = make_cart({"fire.yaml": text})
    t0 = time.perf_counter()
    r = cart.client.post("/fire")
    time.sleep(1.5)
    assert r.status_code == 409
    assert _writes_since(cart, t0, SAFING_PINS) == []
    assert seq_state(cart.client) == "idle"


# -- rows 23, 24, 25, 26 ----------------------------------------------------

@pytest.mark.skip(reason="row 23: needs a channels.yaml override; make_cart only overrides sequences")
def test_ain16_and_up_are_refused():
    """Igniter on MIO (row 23)."""


@pytest.mark.skipif(not LJM_NAMES_AVAILABLE, reason="LJM library not installed")
def test_every_register_name_used_is_a_real_t7_name(cart):
    """EF bug (row 24): every register the driver reads or writes through a workout passes ljm.nameToAddress."""
    ready(cart)
    command(cart, "lox_press", 1)
    command(cart, "lox_main", 1)
    cart.wait_for(lambda: not cart.client.get("/actuators").json()["lox_main"]["moving"], 2)
    cart.client.post("/actuator/nudge", json={"name": "lox_main", "direction": "close", "steps": 3})
    fire_at(cart, 4.2)
    cart.client.post("/sequence/stop")
    cart.client.post("/abort")
    cart.client.post("/deenergize")
    finish(cart)
    assert cart.t7.bad_names == []


def test_real_driver_reports_using_mock_false(cart):
    """Bench bug (row 25, partial): with the T7 driver loaded, /status.using_mock is false. The --mock flag path is not reachable without starting the DAQ."""
    assert cart.client.get("/status").json()["using_mock"] is False


def test_second_abort_returns_at_once_and_changes_nothing(cart):
    """Handoff /abort (row 26): a second /abort mid-abort answers 200 at once and writes no outputs."""
    make_live(cart)
    cart.client.post("/abort")
    cart.wait_for(lambda: cart.t7.valves() == SAFE_VALVES, 1)
    time.sleep(0.3)
    t0 = time.perf_counter()
    t = time.monotonic()
    assert cart.client.post("/abort").status_code == 200
    assert time.monotonic() - t < 0.5
    time.sleep(1.0)
    assert _writes_since(cart, t0, SAFING_PINS) == []
    finish(cart)
