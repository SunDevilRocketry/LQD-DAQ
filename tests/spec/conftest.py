"""
tests/spec/conftest.py

Spec tests: written from the requirements, black-box through the HTTP API and
the T7 pins. `cart` is the shipped cart (actuators.yaml, channels.yaml,
config.yaml, sequences/) on the real T7 driver over a fake LJM. `make_cart`
takes sequence overrides, {"abort.yaml": "<yaml text>"}.

    cart.client      fastapi TestClient on daq.api
    cart.t7          FakeT7: .valve(name), .valves(), .igniter_live(),
                     .main_steps[name], .ain[...], .fail_reads, .bad_names,
                     .writes, .pin_history(pin)
    cart.data_dir    where recordings land
    cart.wait_for(pred, timeout)   poll until pred() is true
"""

import os
import shutil
import sys
import time
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from fastapi.testclient import TestClient

import daq.api as api_module
import daq.engine as engine_module
from daq.hardware.interface import LabJackT7
from daq.logger import Logger

from tests.spec.cart import FakeT7

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _wait_for(pred, timeout=5.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    raise AssertionError(f"condition not met within {timeout} s")


@pytest.fixture
def make_cart(monkeypatch, tmp_path):
    started = []

    def build(sequences: dict[str, str] | None = None):
        seq_dir = tmp_path / "sequences"
        shutil.copytree(os.path.join(_REPO, "sequences"), seq_dir)
        for name, text in (sequences or {}).items():
            (seq_dir / name).write_text(text)
        with open(os.path.join(_REPO, "config.yaml")) as f:
            cfg = yaml.safe_load(f)

        t7 = FakeT7()
        t7.install(monkeypatch)
        monkeypatch.setattr(engine_module, "Device", LabJackT7)
        monkeypatch.setattr(engine_module, "USING_MOCK", False)

        engine = engine_module.Engine(
            sequence_dir=str(seq_dir),
            thresholds=cfg.get("thresholds"),
            derived=cfg.get("derived"),
            labels=cfg.get("labels"),
            channels_path=os.path.join(_REPO, "channels.yaml"),
            actuators_path=os.path.join(_REPO, "actuators.yaml"),
            stream_hz=int(cfg["stream"]["target_hz"]),
            t7_ip=cfg["t7"]["ip"],
        )
        data_dir = tmp_path / "data"
        logger = Logger(output_dir=str(data_dir), channels=engine.channel_specs)
        logger.open()
        engine.set_logger(logger)
        api_module.set_engine(engine, logger)
        engine.start()
        started.append((engine, logger))
        _wait_for(lambda: engine.snapshot.streaming)
        return SimpleNamespace(
            client=TestClient(app=api_module.app), t7=t7, data_dir=data_dir,
            wait_for=_wait_for,
        )

    yield build
    for engine, logger in started:
        engine.stop()
        logger.close()


@pytest.fixture
def cart(make_cart):
    return make_cart()
