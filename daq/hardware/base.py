# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Sun Devil Rocketry
"""Shared abstract API for physical and simulated hardware drivers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from daq.manifest import ActuatorReading, ActuatorSpec, ChannelSpec


class HardwareInterface(ABC):
    """Contract implemented by each DAQ hardware backend.

    Abstract members prevent a backend from being instantiated if it omits a
    required operation. Type checkers also validate implementation signatures.
    """

    @abstractmethod
    def __init__(
        self,
        channels: Sequence[ChannelSpec],
        actuators: Sequence[ActuatorSpec],
        stream_hz: int = 500,
        ip: Optional[str] = None,
    ) -> None:
        """Configure a backend from the channel and actuator manifests."""
        raise NotImplementedError

    @abstractmethod
    def open(self) -> None:
        """Open the hardware connection and apply safe startup states."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Safely close the hardware connection."""
        raise NotImplementedError

    @abstractmethod
    def start_stream(self) -> int:
        """Start sensor acquisition and return the actual rate in hertz."""
        raise NotImplementedError

    @abstractmethod
    def stop_stream(self) -> None:
        """Stop sensor acquisition."""
        raise NotImplementedError

    @abstractmethod
    def stream_read(self) -> dict[str, list[float]]:
        """Return the next sensor batch and scan timing metadata."""
        raise NotImplementedError

    @abstractmethod
    def read_cjc_celsius(self) -> float:
        """Read the cold-junction temperature in Celsius."""
        raise NotImplementedError

    @abstractmethod
    def read_dio_inputs(self) -> dict[str, int]:
        """Read digital input levels keyed by channel id."""
        raise NotImplementedError

    @abstractmethod
    def write_actuator(self, name: str, state: int) -> None:
        """Command an actuator to state 0 or 1."""
        raise NotImplementedError

    @abstractmethod
    def nudge_stepper(self, name: str, toward_open: bool, steps: int) -> None:
        """Move a stepper by a relative number of steps."""
        raise NotImplementedError

    @abstractmethod
    def read_actuator(self, name: str) -> int:
        """Return an actuator's last commanded state."""
        raise NotImplementedError

    @abstractmethod
    def all_safe(self) -> None:
        """De-energise safe outputs and cancel any stepper motion."""
        raise NotImplementedError

    @abstractmethod
    def actuator_states(self) -> dict[str, ActuatorReading]:
        """Return current state and movement status for each actuator."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the device connection is open."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_streaming(self) -> bool:
        """Whether sensor acquisition is active."""
        raise NotImplementedError

    @property
    @abstractmethod
    def serial_number(self) -> str:
        """Hardware serial number or a backend-specific identifier."""
        raise NotImplementedError

    @property
    @abstractmethod
    def stream_time_s(self) -> float:
        """Monotonic seconds since the first stream start."""
        raise NotImplementedError

    @property
    @abstractmethod
    def stream_rate_hz(self) -> int:
        """Current or configured stream rate in hertz."""
        raise NotImplementedError

    @property
    @abstractmethod
    def sensor_tags(self) -> list[str]:
        """Sensor channel ids included in stream batches."""
        raise NotImplementedError
