"""Both hardware backends implement the same abstract driver contract."""

import pytest

from daq.hardware.base import HardwareInterface
from daq.hardware.interface import LabJackT7
from daq.hardware.mock import MockLabJack


@pytest.mark.parametrize("backend", [LabJackT7, MockLabJack])
def test_hardware_backends_implement_shared_interface(backend):
    assert issubclass(backend, HardwareInterface)
    assert backend.__abstractmethods__ == frozenset()
