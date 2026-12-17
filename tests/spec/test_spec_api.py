"""Black-box behaviour, rows 27-47 of LQD-DAQ_test_audit.md section 3."""

import csv
import statistics
import time

import pytest

from daq.api import app
from tests.spec.cart import (
    IGNITER_FIRE_PIN, MAIN_IDS, MAINS, RELAY_VALVES, command, dio_number,
    finish, fire_at, ready, sse_messages, wait_state,
)

SAFING_PINS = [pin for pin, _ in RELAY_VALVES.values()] + [IGNITER_FIRE_PIN]
STEP_EF = [f"DIO{dio_number(step)}_EF_ENABLE" for step, _, _ in MAINS.values()]
SEQ_STATES = {"idle", "running", "paused", "completed", "aborted"}
ANALOG_TYPES = {"pressure", "temperature", "force", "voltage"}


def _writes_since(cart, t0, pins):
    return [(n, v) for t, n, v in list(cart.t7.writes) if t > t0 and n in pins]


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _record(cart, prefix="spec"):
    r = cart.client.post("/log/start", json={"prefix": prefix})
    assert r.status_code == 200, r.text
    return r.json()["path"]


def _manifest():
    return sse_messages(app, 1)[0][1]["payload"]


# -- rows 27-30: recording --------------------------------------------------

def test_time_s_strictly_increases_across_a_reconnect(cart):
    """RQ.NLFS.00027 / #33 (row 27): time_s never repeats or goes back in the data CSV, through a stream reconnect, nor in the events CSV."""
    ready(cart)
    path = _record(cart)
    time.sleep(0.3)
    cart.t7.fail_reads = 4
    cart.wait_for(lambda: cart.t7.fail_reads == 0, 10)
    ready(cart)
    command(cart, "lox_press", 1)
    command(cart, "lox_press", 0)
    time.sleep(0.3)
    cart.client.post("/log/stop")
    t = [float(r["time_s"]) for r in _rows(path)]
    assert len(t) > 100
    assert all(b > a for a, b in zip(t, t[1:]))
    ev = [float(r["time_s"]) for r in _rows(path.replace(".csv", "_events.csv"))]
    assert all(b >= a for a, b in zip(ev, ev[1:]))


def test_recording_is_spaced_at_the_stream_rate_of_at_least_200_hz(cart):
    """RQ.NLFS.00058 (row 28, partial): samples are 1/rate apart and the rate is >= 200 Hz. The < 200 Hz config refusal needs a config override the harness lacks."""
    ready(cart)
    hz = cart.client.get("/status").json()["stream_hz"]
    assert hz >= 200
    path = _record(cart)
    time.sleep(1.0)
    cart.client.post("/log/stop")
    t = [float(r["time_s"]) for r in _rows(path)]
    dt = statistics.median(b - a for a, b in zip(t, t[1:]))
    assert dt == pytest.approx(1 / hz, rel=0.05)


def test_recording_holds_every_active_analog_channel_raw_and_eng(cart):
    """RQ.NLFS.00027/00028 (row 29): one raw-volts and one engineering column per active analog channel, the injected volts recorded as-is, at the stream rate."""
    ready(cart)
    cart.t7.ain["AIN0"] = 1.25       # pt0, hot-fire wiring
    time.sleep(0.2)
    active = [s for s in _manifest()["sensors"] if s["active"] and s["type"] in ANALOG_TYPES]
    path = _record(cart)
    t0 = time.monotonic()
    time.sleep(1.0)
    cart.client.post("/log/stop")
    elapsed = time.monotonic() - t0
    rows = _rows(path)
    header = set(rows[0])
    for s in active:
        assert f"{s['id']}_raw_V" in header, s["id"]
        assert f"{s['id']}_eng_{s['unit']}" in header, s["id"]
    assert float(rows[-1]["pt0_raw_V"]) == pytest.approx(1.25, abs=1e-4)
    hz = cart.client.get("/status").json()["stream_hz"]
    assert len(rows) >= 0.8 * hz * elapsed


def test_commands_and_sequence_steps_go_to_events_and_events_csv(cart):
    """RQ.NLFS.00029 (row 30): each manual command and each fire step applied shows in /events and in the recording's events CSV."""
    ready(cart)
    path = _record(cart)
    command(cart, "lox_press", 1)
    fire_at(cart, 4.2)
    cart.client.post("/sequence/stop")
    time.sleep(0.3)
    cart.client.post("/log/stop")
    events = cart.client.get("/events?last_n=500").json()["events"]
    rows = _rows(path.replace(".csv", "_events.csv"))
    applied = {a for step in cart.client.get("/sequence").json()["steps"]
               for t, a, _ in step["actions"] if t <= 4.2}
    for name in applied | {"lox_press"}:
        assert any(name in e for e in events), name
        assert any(r["actuator"] == name for r in rows), name
    finish(cart)


# -- rows 31-33: /actuator, nudge -------------------------------------------

def test_actuator_rejects_unknown_ids_and_bad_states_with_422(cart):
    """Handoff /actuator (row 31): unknown id or a state outside {0,1} is 422 and writes nothing."""
    ready(cart)
    t0 = time.perf_counter()
    assert cart.client.post("/actuator", json={"name": "no_such_valve", "state": 1}).status_code == 422
    assert cart.client.post("/actuator", json={"name": "lox_press", "state": 2}).status_code == 422
    assert _writes_since(cart, t0, SAFING_PINS + STEP_EF) == []


def test_actuator_on_a_moving_main_is_409(cart):
    """Handoff /actuator (row 31): a command to a main still running its burst is refused with 409."""
    ready(cart)
    command(cart, "lox_main", 1)
    r = cart.client.post("/actuator", json={"name": "lox_main", "state": 0})
    assert r.status_code == 409
    assert len([w for w in cart.t7.writes if w[1] == STEP_EF[0] and w[2] == 1]) == 1
    finish(cart)


def test_actuator_during_a_fire_pauses_the_fire_then_applies(cart):
    """Eli 12-02, accepted (row 32): /actuator mid-fire pauses the fire and then drives the valve."""
    fire_at(cart, 1.5)
    r = cart.client.post("/actuator", json={"name": "lox_press", "state": 1})
    assert r.status_code == 200
    wait_state(cart, "paused")
    assert cart.t7.valve("lox_press") == "open"
    finish(cart)


def test_nudge_moves_a_main_without_changing_its_state(cart):
    """Handoff /actuator/nudge (row 33): N steps move the main by N and leave its reported state alone."""
    ready(cart)
    r = cart.client.post("/actuator/nudge", json={"name": "lox_main", "direction": "open", "steps": 7})
    assert r.status_code == 200
    assert abs(cart.t7.main_steps["lox_main"]) == 7
    assert cart.client.get("/actuators").json()["lox_main"]["state"] == 0
    time.sleep(0.2)
    cart.client.post("/actuator/nudge", json={"name": "lox_main", "direction": "close", "steps": 7})
    assert cart.t7.main_steps["lox_main"] == 0
    finish(cart)


@pytest.mark.parametrize("body,code", [
    ({"name": "lox_main", "direction": "open", "steps": 0}, 422),
    ({"name": "lox_main", "direction": "open", "steps": 51}, 422),
    ({"name": "lox_main", "direction": "sideways", "steps": 5}, 422),
    ({"name": "lox_press", "direction": "open", "steps": 5}, 409),
], ids=["zero_steps", "51_steps", "bad_direction", "not_a_main"])
def test_nudge_refusals(cart, body, code):
    """Handoff /actuator/nudge (row 33): steps outside 1-50 or a bad direction is 422; a non-main is 409; nothing moves."""
    ready(cart)
    assert cart.client.post("/actuator/nudge", json=body).status_code == code
    assert cart.t7.main_steps == {m: 0 for m in MAIN_IDS}


def test_nudge_mid_fire_is_409(cart):
    """Handoff /actuator/nudge (row 33): refused while a sequence runs."""
    fire_at(cart, 1.5)
    r = cart.client.post("/actuator/nudge", json={"name": "lox_main", "direction": "open", "steps": 5})
    assert r.status_code == 409
    assert cart.t7.main_steps["lox_main"] == 0
    finish(cart)


# -- row 34: seeking --------------------------------------------------------

def test_seek_while_paused_moves_the_pointer_only(cart):
    """Handoff /sequence/time, /step (row 34): paused, a seek or step jump writes no output."""
    fire_at(cart, 1.5)
    cart.client.post("/sequence/stop")
    time.sleep(0.2)
    t0 = time.perf_counter()
    r = cart.client.post("/sequence/time", json={"seconds": 5.5})
    assert r.status_code == 200 and r.json()["sequence_time_ms"] == pytest.approx(5500, abs=20)
    r = cart.client.post("/sequence/step", json={"name": "main_valves_open"})
    assert r.status_code == 200
    time.sleep(0.3)
    assert _writes_since(cart, t0, SAFING_PINS + STEP_EF) == []
    finish(cart)


def test_seek_forward_while_running_applies_skipped_actions_once(cart):
    """Handoff /sequence/time (row 34): running, a forward jump writes each skipped action once, landing on the fire's states."""
    assert cart.client.post("/fire").status_code == 200
    t0 = time.perf_counter()
    target = 5.5
    assert cart.client.post("/sequence/time", json={"seconds": target}).status_code == 200
    time.sleep(0.6)
    actions = [(a, s) for step in cart.client.get("/sequence").json()["steps"]
               for t, a, s in step["actions"] if t <= target]
    for main in MAIN_IDS:      # both opened once in the window: one full stroke, not two
        assert cart.t7.main_steps[main] == MAINS[main][2]
    for name, (pin, _) in RELAY_VALVES.items():
        assert len(_writes_since(cart, t0, [pin])) <= sum(1 for a, _ in actions if a == name), name
    finish(cart)


@pytest.mark.xfail(strict=True, reason="decision 2026-12-15: a seek must not replay skipped igniter actions (until the igniter redesign)")
@pytest.mark.parametrize("how", ["time", "step"])
def test_seek_forward_while_running_never_fires_the_igniter(cart, how):
    """Decision 2026-12-15 (row 34): a forward jump over the igniter steps never drives the fire line high."""
    steps = cart.client.get("/sequence").json()["steps"]
    last_ign = max(t for s in steps for t, a, _ in s["actions"] if a.startswith("ignition_"))
    after = next(s for s in steps if min(t for t, _, _ in s["actions"]) > last_ign)
    assert cart.client.post("/fire").status_code == 200
    t0 = time.perf_counter()
    if how == "time":
        r = cart.client.post("/sequence/time", json={"seconds": last_ign + 0.01})
    else:
        r = cart.client.post("/sequence/step", json={"name": after["name"]})
    assert r.status_code == 200
    time.sleep(0.3)
    fired = [v for n, v in _writes_since(cart, t0, [IGNITER_FIRE_PIN]) if v == 1]
    finish(cart)
    assert fired == []


def test_seek_backward_while_running_is_409_and_unknown_step_is_422(cart):
    """Handoff /sequence/time, /step (row 34)."""
    fire_at(cart, 1.5)
    assert cart.client.post("/sequence/time", json={"seconds": 0.5}).status_code == 409
    assert cart.client.post("/sequence/step", json={"name": "no_such_step"}).status_code == 422
    finish(cart)


# -- row 35: resume ---------------------------------------------------------

def _paused_with_purge_changed(cart):
    fire_at(cart, 1.5)                  # purges commanded open (0)
    cart.client.post("/sequence/stop")
    command(cart, "lox_purge", 1)       # operator closes one while paused


def test_resume_refuse_lists_the_differences(cart):
    """Handoff /sequence/start (row 35): refuse answers 409 with the actuators that differ."""
    _paused_with_purge_changed(cart)
    r = cart.client.post("/sequence/start", json={"on_mismatch": "refuse"})
    assert r.status_code == 409
    assert {"actuator": "lox_purge", "expected": 0, "actual": 1} in r.json()["differences"]
    wait_state(cart, "paused", 1.0)      # /status lags a transition by up to one batch
    finish(cart)


def test_resume_keep_leaves_the_difference(cart):
    """Handoff /sequence/start (row 35): keep resumes as is."""
    _paused_with_purge_changed(cart)
    assert cart.client.post("/sequence/start", json={"on_mismatch": "keep"}).status_code == 200
    wait_state(cart, "running")
    assert cart.t7.valve("lox_purge") == "closed"
    finish(cart)


def test_resume_converge_restores_the_fire_states(cart):
    """Handoff /sequence/start (row 35): converge sets the expected states, then resumes."""
    _paused_with_purge_changed(cart)
    assert cart.client.post("/sequence/start", json={"on_mismatch": "converge"}).status_code == 200
    wait_state(cart, "running")
    assert cart.t7.valve("lox_purge") == "open"
    finish(cart)


# -- row 36 -----------------------------------------------------------------

def test_every_sequence_reply_has_step_state_and_clocks(cart):
    """Handoff /sequence/* (row 36): each reply carries step, one of the five states, server_time_ms and sequence_time_ms."""
    ready(cart)
    assert cart.client.post("/fire").status_code == 200
    replies = [
        cart.client.post("/sequence/time", json={"seconds": 1.5}),
        cart.client.post("/sequence/stop"),
        cart.client.post("/sequence/step", json={"name": "purge_open"}),
        cart.client.post("/sequence/start", json={"on_mismatch": "keep"}),
    ]
    for r in replies:
        assert r.status_code == 200, r.text
        body = r.json()
        assert {"step", "state", "server_time_ms", "sequence_time_ms"} <= set(body)
        assert body["state"] in SEQ_STATES
        assert abs(body["server_time_ms"] / 1000 - time.time()) < 5
    finish(cart)


def test_fire_clock_keeps_counting_after_completion(cart):
    """Handoff /sequence/* (row 36): once completed, the fire clock in SSE frames keeps advancing."""
    fire_at(cart, 30)
    wait_state(cart, "completed", 10)
    msgs = sse_messages(app, 12)
    clocks = [m["payload"]["sequence"] for _, m in msgs if m["messageType"] == "system-state"]
    assert all(c["state"] == "completed" for c in clocks)
    assert clocks[-1]["time_ms"] > clocks[0]["time_ms"]
    finish(cart)


# -- row 37: fire recordings ------------------------------------------------

def test_fire_starts_and_later_stops_its_own_hotfire_recording(cart):
    """Handoff /fire (row 37): with nothing recording, /fire starts a hotfire recording and stops it after the post-record window."""
    ready(cart)
    fire_at(cart, 30)
    log = cart.client.get("/logger").json()
    assert log["recording"] and "hotfire" in log["path"].rsplit("/", 1)[-1]
    wait_state(cart, "completed", 15)
    cart.wait_for(lambda: not cart.client.get("/logger").json()["recording"], 5)
    finish(cart)


def test_fire_never_stops_a_manual_recording(cart):
    """Handoff /fire, /log/start (row 37): a running manual recording is kept through the fire and after it."""
    ready(cart)
    path = _record(cart, "manual")
    fire_at(cart, 30)
    assert cart.client.get("/logger").json()["path"] == path
    wait_state(cart, "completed", 15)
    time.sleep(0.5)
    log = cart.client.get("/logger").json()
    assert log["recording"] and log["path"] == path
    cart.client.post("/log/stop")
    finish(cart)


@pytest.mark.skip(reason="row 38: PR #28 sequence select isn't on main; no select endpoint in /openapi.json")
def test_sequence_select_only_when_idle_completed_or_aborted():
    """PR #28 decision 2026-12-15 (row 38)."""


# -- rows 39-41 -------------------------------------------------------------

def _value(cart, ch):
    return cart.client.get("/snapshot").json()["channels"][ch]["value"]


def test_tare_zeroes_both_load_cells_and_is_refused_mid_fire(cart):
    """Handoff /tare (row 39): both load cells read ~0 after a tare; 409 during a fire."""
    ready(cart)
    cart.t7.ain["AIN1"], cart.t7.ain["AIN5"] = 0.5, 0.3     # lc0, lc1
    cart.wait_for(lambda: abs(_value(cart, "lc0")) > 1 and abs(_value(cart, "lc1")) > 1)
    assert cart.client.post("/tare").status_code == 200
    time.sleep(0.2)
    assert _value(cart, "lc0") == pytest.approx(0, abs=0.5)
    assert _value(cart, "lc1") == pytest.approx(0, abs=0.5)
    fire_at(cart, 1.5)
    assert cart.client.post("/tare").status_code == 409
    finish(cart)


def test_calibration_applies_in_memory_and_rejects_unknown_tags(cart):
    """Handoff /calibration (row 40, partial): a new slope/intercept applies from the next batch; unknown tag is 422. /calibration/save is not run: it writes daq/calibration.json in the repo."""
    ready(cart)
    assert cart.client.post("/calibration", json={"tag": "pt0", "slope": 0, "intercept": 0}).status_code == 200
    cart.t7.ain["AIN0"] = 1.0
    time.sleep(0.2)
    a = _value(cart, "pt0")
    cart.t7.ain["AIN0"] = 2.0
    time.sleep(0.2)
    assert _value(cart, "pt0") == pytest.approx(a)          # slope 0: volts no longer matter
    assert cart.client.post("/calibration", json={"tag": "nope", "slope": 1, "intercept": 0}).status_code == 422


@pytest.mark.parametrize("prefix", ["../escape", "/tmp/escape", "a/b"])
def test_log_start_refuses_a_prefix_that_leaves_data(cart, prefix):
    """Handoff /log/start (row 41): a prefix that leaves data/ is 422 and nothing is recorded."""
    r = cart.client.post("/log/start", json={"prefix": prefix})
    assert r.status_code == 422
    assert not cart.client.get("/logger").json()["recording"]


def test_log_start_twice_is_409(cart):
    """Handoff /log/start (row 41)."""
    _record(cart)
    assert cart.client.post("/log/start", json={"prefix": "again"}).status_code == 409
    cart.client.post("/log/stop")


# -- rows 42-44: wire format ------------------------------------------------

def test_wire_units_are_pa_celsius_lbf_and_kg_s(cart):
    """Handoff units / GUI contract (row 42): pressures in Pa, temperatures in celsius, forces in lbf, flows in kg/s, the same in SSE and /snapshot."""
    ready(cart)
    expected = {"pressure": "Pa", "temperature": "celsius", "force": "lbf"}
    snap = cart.client.get("/snapshot").json()
    for s in _manifest()["sensors"]:
        if s["type"] in expected:
            assert s["unit"] == expected[s["type"]], s
        assert snap["channels"][s["id"]]["unit"] == s["unit"], s["id"]
    assert all(k.endswith("_kg_s") for k in snap["derived"] if "flow" in k)


def test_sse_sends_manifest_then_state_then_frames_at_most_60_hz(cart):
    """Handoff SSE / RQ.NLFS.00024 (row 43): manifest first, system-state next, then frames at <= 60 Hz each carrying the fire clock."""
    ready(cart)
    msgs = sse_messages(app, 25)
    kinds = [m["messageType"] for _, m in msgs]
    assert kinds[0] == "manifest" and kinds[1] == "system-state"
    frames = msgs[2:]
    span = frames[-1][0] - frames[0][0]
    assert (len(frames) - 1) / span <= 60
    for _, m in frames:
        assert {"time_ms", "state", "server_time_ms"} <= set(m["payload"]["sequence"])


def _physical(cart):
    return {name: cart.t7.valve(name) for name in RELAY_VALVES}


def _flip(cart):
    for name in ("lox_press", "fuel_purge", "fuel_vent"):
        command(cart, name, 1)
    time.sleep(0.2)


def test_actuators_state_follows_normal_for_each_relay_valve(cart):
    """Handoff valve status (row 44): /actuators state is 0 = open for NO valves and 1 = open for NC valves, matching the physical position."""
    ready(cart)
    for flipped in (False, True):
        if flipped:
            _flip(cart)
        acts = cart.client.get("/actuators").json()
        for name, (_, normal) in RELAY_VALVES.items():
            open_state = 0 if normal == "open" else 1
            assert (acts[name]["state"] == open_state) == (cart.t7.valve(name) == "open"), (name, flipped)
    finish(cart)


def _sse_valves(cart):
    frame = [m for _, m in sse_messages(app, 4) if m["messageType"] == "system-state"][-1]
    return {n: frame["payload"]["valves"][n] for n in RELAY_VALVES}


def _dashboard_position(valve):
    # SSE contract: status = energised; the dashboard XORs it with normal (sseLiquids.ts).
    is_open = (valve["status"] == "open") != (valve["normal"] == "open")
    return "open" if is_open else "closed"


def test_sse_status_and_normal_give_the_physical_position(cart):
    """Handoff valve status (row 44): SSE status (energised) combined with normal is each relay valve's physical position, before and after energising."""
    ready(cart)
    for flipped in (False, True):
        if flipped:
            _flip(cart)
        valves, phys = _sse_valves(cart), _physical(cart)
        assert {n: _dashboard_position(v) for n, v in valves.items()} == phys, flipped
    finish(cart)


# -- rows 45-47 -------------------------------------------------------------

@pytest.mark.skip(reason="row 45: tc0 is inactive in the shipped channels.yaml and make_cart can't override channels; NIST tables stay in test_calculations.py")
def test_type_t_conversion_matches_nist():
    """RQ.NLFS.00057 (row 45)."""


def test_inactive_channels_are_present_with_null_value(cart):
    """Handoff (row 46): every inactive channel appears in /snapshot and SSE with a null value, even with volts on its pin."""
    ready(cart)
    cart.t7.ain["AIN8"] = 1.0        # pt3's pin, nothing connected on the cart
    time.sleep(0.2)
    manifest = _manifest()
    inactive = [s["id"] for s in manifest["sensors"] if not s["active"]]
    assert inactive
    snap = cart.client.get("/snapshot").json()["channels"]
    frame = [m for _, m in sse_messages(app, 3) if m["messageType"] == "system-state"][-1]
    for ch in inactive:
        assert ch in snap and snap[ch]["value"] is None, ch
        assert frame["payload"]["sensors"][ch]["readout"] is None, ch


def test_photogate_reads_1_when_closed_and_0_when_open(cart):
    """A7 (row 47): pos_lox_main is 1 (blocked) with the main closed and 0 once it opens."""
    ready(cart)
    assert _value(cart, "pos_lox_main") == 1
    command(cart, "lox_main", 1)
    cart.wait_for(lambda: _value(cart, "pos_lox_main") == 0, 2)
    finish(cart)
    cart.wait_for(lambda: _value(cart, "pos_lox_main") == 1, 2)


def test_photogate_disagreement_warns_once_per_episode(cart):
    """A7 / hot-fire config (row 47): a main commanded open whose gate still reads blocked logs one warning per episode."""
    ready(cart)
    command(cart, "lox_main", 1)
    time.sleep(0.8)

    def warnings_after(n):
        return [e for e in cart.client.get("/events?last_n=500").json()["events"][n:] if "lox" in e.lower()]

    for _ in range(2):
        n = len(cart.client.get("/events?last_n=500").json()["events"])
        cart.t7.main_steps["lox_main"] = 0         # gate blocked: the main didn't move
        time.sleep(1.0)
        assert len(warnings_after(n)) == 1
        cart.t7.main_steps["lox_main"] = MAINS["lox_main"][2]   # agrees again: episode over
        time.sleep(0.5)
    finish(cart)
