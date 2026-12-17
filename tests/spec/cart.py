"""
tests/spec/cart.py

The hot-fire cart as a spec test sees it: the real T7 driver over a fake LJM,
plus what each pin level means physically. The pin table is written by hand
from the hot-fire wiring (schematic 2026-10-16, decision A7), never read from
actuators.yaml, so a wrong manifest or sequence shows up as a wrong valve.
"""

from __future__ import annotations

import re
import threading
import time

from labjack import ljm

from daq.hardware import interface


# RB12 output modules switch on when their line is driven low.
# (pin, position with the relay off; NO positions confirmed by the user 2026-12-15)
RELAY_VALVES = {
    "fuel_purge":   ("EIO1", "open"),
    "lox_purge":    ("EIO2", "open"),
    "fuel_press":   ("EIO3", "closed"),
    "lox_press":    ("EIO4", "closed"),
    "fuel_vent":    ("EIO7", "open"),
    "tank_depress": ("CIO1", "open"),
}

# Single low-side FET (A4): high fires.
IGNITER_FIRE_PIN = "MIO1"

# (STEP line, DIR line, steps closed -> open). DIR high = toward open, as fired 2026-12-03.
MAINS = {
    "lox_main":  ("FIO3", "FIO2", 230),
    "fuel_main": ("FIO0", "FIO1", 265),
}

# Photogate level 1 = blocked = main closed.
PHOTOGATES = {"lox_main": "FIO6", "fuel_main": "FIO7"}

# RB12 input module on the fuel vent's power: line low while the vent is powered.
VENT_SENSE_PIN = "CIO2"

# Safe state (user, 2026-12-15): the /deenergize state, every relay and igniter line off.
SAFE_VALVES = {name: normal for name, (_, normal) in RELAY_VALVES.items()}

_BANK = {"FIO": 0, "EIO": 8, "CIO": 16, "MIO": 20}
_CJC_VOLTS = 1.83   # AIN14 at about 25 C


def dio_number(pin: str) -> int:
    return _BANK[pin[:3]] + int(pin[3:])


def _probe_ljm_names() -> bool:
    try:
        ljm.nameToAddress("AIN0")
        return True
    except Exception:
        return False


# Register names are checked against LJM's own constants when the library is installed.
LJM_NAMES_AVAILABLE = _probe_ljm_names()
_real_name_to_address = ljm.nameToAddress


class FakeT7:
    """The ljm calls the driver makes, backed by a register dict and a tiny plant model."""

    HANDLE = 1

    def __init__(self) -> None:
        self.registers: dict[str, float] = {}
        self.writes: list[tuple[float, str, float]] = []   # (perf_counter, name, value)
        self.bad_names: list[str] = []
        self.ain: dict[str, float] = {"AIN14": _CJC_VOLTS}  # volts per AIN, 0 if unset
        self.fail_reads = 0          # next N eStreamRead calls raise, as on a cable pull
        self.fail_writes = 0         # next N eWriteName calls raise
        self.stream_started_at: float | None = None   # perf_counter of the first eStreamStart
        self.main_steps = {name: 0 for name in MAINS}   # 0 = closed, re-homed at power-on
        self._addrs: list[int] = []
        self._scans = 1
        self._hz = 500.0
        self._lock = threading.Lock()

    def install(self, monkeypatch) -> None:
        for name in ("openS", "getHandleInfo", "eWriteName", "eReadName",
                     "nameToAddress", "eStreamStart", "eStreamRead",
                     "eStreamStop", "close"):
            monkeypatch.setattr(interface.ljm, name, getattr(self, name))

    # -- LJM calls ----------------------------------------------------

    def openS(self, device_type, connection_type, identifier):
        return self.HANDLE

    def getHandleInfo(self, handle):
        return (7, 3, 470036268, 0, 502, 1040)

    def nameToAddress(self, name):
        self._check(name)
        if LJM_NAMES_AVAILABLE:
            return _real_name_to_address(name)
        return (2 * int(name[3:]), 3)

    def eWriteName(self, handle, name, value):
        self._check(name)
        if self.fail_writes > 0:
            self.fail_writes -= 1
            raise ljm.LJMError(errorCode=1239, errorString="LJME_RECONNECT_FAILED")
        with self._lock:
            self.writes.append((time.perf_counter(), name, value))
            self.registers[name] = value
            ef = re.fullmatch(r"DIO(\d+)_EF_ENABLE", name)
            if ef and value == 1:
                self._pulse(int(ef.group(1)))

    def eReadName(self, handle, name):
        self._check(name)
        if name == "DIO_STATE":
            return self._dio_state()
        return self.registers.get(name, 0)

    def eStreamStart(self, handle, scans_per_read, n_channels, addrs, hz):
        self._addrs, self._scans, self._hz = list(addrs), scans_per_read, float(hz)
        if self.stream_started_at is None:
            self.stream_started_at = time.perf_counter()
        return float(hz)

    def eStreamRead(self, handle):
        time.sleep(self._scans / self._hz)
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise ljm.LJMError(errorCode=1239, errorString="LJME_RECONNECT_FAILED")
        scan = [self.ain.get(f"AIN{addr // 2}", 0.0) for addr in self._addrs]
        return (scan * self._scans, 0, 0)

    def eStreamStop(self, handle):
        pass

    def close(self, handle):
        pass

    # -- physical readout ---------------------------------------------

    def valve(self, name: str) -> str | None:
        """'open' / 'closed' from the pin level; None if the pin was never driven."""
        pin, normal = RELAY_VALVES[name]
        level = self.registers.get(pin)
        if level is None:
            return None
        energised = int(level) == 0
        return normal if not energised else ("closed" if normal == "open" else "open")

    def valves(self) -> dict[str, str | None]:
        return {name: self.valve(name) for name in RELAY_VALVES}

    def igniter_live(self) -> bool:
        return int(self.registers.get(IGNITER_FIRE_PIN, 0)) == 1

    def pin_history(self, pin: str) -> list[tuple[float, float]]:
        """(perf_counter, value) of every write to one pin."""
        return [(t, v) for t, n, v in self.writes if n == pin]

    # -- internals ----------------------------------------------------

    def _check(self, name: str) -> None:
        if not LJM_NAMES_AVAILABLE:
            return
        try:
            _real_name_to_address(name)
        except ljm.LJMError:
            self.bad_names.append(name)
            raise

    def _pulse(self, step_dio: int) -> None:
        # shortcut: a burst counts in full at enable, even if safing cancels it; model burst time if a spec needs it.
        for main, (step, direction, _) in MAINS.items():
            if dio_number(step) == step_dio:
                pulses = int(self.registers.get(f"DIO{step_dio}_EF_CONFIG_C", 0))
                sign = 1 if int(self.registers.get(direction, 0)) == 1 else -1
                self.main_steps[main] += sign * pulses

    def _dio_state(self) -> int:
        bits = 0
        for main, pin in PHOTOGATES.items():
            if self.main_steps[main] <= 0:
                bits |= 1 << dio_number(pin)
        if self.valve("fuel_vent") != "closed":   # vent not powered: input line high
            bits |= 1 << dio_number(VENT_SENSE_PIN)
        return bits


def sse_messages(app, n: int, timeout: float = 5.0) -> list[tuple[float, dict]]:
    """First n SSE data messages as (monotonic, json) from a real server; TestClient buffers endless streams."""
    import json
    import socket

    import httpx
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    out = []
    try:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/stream"
        with httpx.stream("GET", url, timeout=timeout) as r:
            for line in r.iter_lines():
                if line.startswith("data:"):
                    out.append((time.monotonic(), json.loads(line[5:])))
                    if len(out) >= n:
                        break
    finally:
        server.should_exit = True
    return out


# -- spec-test helpers, HTTP only -------------------------------------------

MAIN_IDS = tuple(MAINS)


def seq_state(client) -> str:
    return client.get("/status").json()["sequence_state"]


def wait_state(cart, state: str, timeout: float = 5.0) -> None:
    cart.wait_for(lambda: seq_state(cart.client) == state, timeout)


def ready(cart) -> None:
    """Wait for the first live batch."""
    cart.wait_for(lambda: cart.client.get("/status").json()["stale"] is False)


def command(cart, name: str, state: int) -> None:
    r = cart.client.post("/actuator", json={"name": name, "state": state})
    assert r.status_code == 200, (name, state, r.status_code, r.text)


def make_live(cart) -> None:
    """Every relay valve energised and both mains open: the opposite of safe."""
    for name in RELAY_VALVES:
        command(cart, name, 1)
    for name in MAIN_IDS:
        command(cart, name, 1)
    cart.wait_for(lambda: all(cart.t7.main_steps[m] > 0 for m in MAIN_IDS))


def fire_at(cart, seconds: float) -> None:
    """Start fire.yaml and jump the running clock forward."""
    assert cart.client.post("/fire").status_code == 200
    r = cart.client.post("/sequence/time", json={"seconds": seconds})
    assert r.status_code == 200, r.text


def finish(cart) -> None:
    """Leave the cart de-energised with the mains closed, so teardown has nothing live."""
    cart.client.post("/deenergize")
    time.sleep(0.6)      # a burst started just before is still running: the 265-step stroke at 500 Hz
    for name in MAIN_IDS:
        if cart.t7.main_steps[name] > 0:
            cart.wait_for(lambda: not cart.client.get("/actuators").json()[name]["moving"], 3)
            command(cart, name, 0)
            time.sleep(0.6)
    cart.wait_for(lambda: not any(a["moving"] for a in cart.client.get("/actuators").json().values()), 3)
