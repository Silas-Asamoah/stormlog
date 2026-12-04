"""Whole-device memory from NVML, read through a fake NVML library."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

import stormlog.nvml_memory as nvml_memory

_SUCCESS = 0
_NOT_FOUND = 6
_GIB = 1024**3
_MIB = 1024**2


class _FakeNvml:
    """The two NVML calls a reader makes, answering from fixed values."""

    def __init__(
        self,
        devices: dict[str, int],
        *,
        total: int = 24 * _GIB,
        reserved: int = 512 * _MIB,
        free: int = 10 * _GIB,
        memory_code: int = _SUCCESS,
    ) -> None:
        self.devices = devices
        self.memory = (total, reserved, free)
        self.memory_code = memory_code
        self.lookups: list[str] = []

    def nvmlDeviceGetHandleByUUID(self, name: bytes, handle: Any) -> int:
        self.lookups.append(name.decode())
        if name.decode() not in self.devices:
            return _NOT_FOUND
        handle._obj.value = self.devices[name.decode()]
        return _SUCCESS

    def nvmlDeviceGetMemoryInfo_v2(self, _handle: Any, info: Any) -> int:
        if self.memory_code != _SUCCESS:
            return self.memory_code
        memory = info._obj
        assert memory.version == ctypes.sizeof(memory) | (2 << 24)
        memory.total, memory.reserved, memory.free = self.memory
        memory.used = memory.total - memory.reserved - memory.free
        return _SUCCESS


def _use(monkeypatch: pytest.MonkeyPatch, library: Any) -> None:
    monkeypatch.setattr(nvml_memory, "_load_library", lambda: library)


def test_total_leaves_out_the_drivers_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = _FakeNvml({"GPU-5f2c": 7})
    _use(monkeypatch, library)

    reader = nvml_memory.open_device_memory("5f2c")

    assert reader is not None
    assert reader.read() == (24 * _GIB - 512 * _MIB, 10 * _GIB)
    assert library.lookups == ["GPU-5f2c"]


def test_a_mig_instance_is_found_by_its_mig_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = _FakeNvml({"MIG-5f2c": 3})
    _use(monkeypatch, library)

    assert nvml_memory.open_device_memory("5f2c") is not None
    assert library.lookups == ["GPU-5f2c", "MIG-5f2c"]


def test_a_prefixed_uuid_is_looked_up_as_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = _FakeNvml({"GPU-5f2c": 7})
    _use(monkeypatch, library)

    assert nvml_memory.open_device_memory("GPU-5f2c") is not None
    assert library.lookups == ["GPU-5f2c"]


def test_no_reader_for_a_uuid_nvml_does_not_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, _FakeNvml({"GPU-other": 7}))

    assert nvml_memory.open_device_memory("5f2c") is None


def test_no_reader_on_a_host_without_nvml(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(_name: str) -> Any:
        raise OSError("libnvidia-ml.so.1: cannot open shared object file")

    monkeypatch.setattr(nvml_memory.ctypes, "CDLL", _missing)

    assert nvml_memory.open_device_memory("5f2c") is None


def test_a_failed_memory_query_raises_with_nvmls_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, _FakeNvml({"GPU-5f2c": 7}, memory_code=15))
    reader = nvml_memory.open_device_memory("5f2c")
    assert reader is not None

    with pytest.raises(nvml_memory.NvmlMemoryError, match="returned 15"):
        reader.read()


def test_free_never_exceeds_the_total(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(
        monkeypatch,
        _FakeNvml({"GPU-5f2c": 7}, total=8 * _GIB, reserved=_GIB, free=8 * _GIB),
    )
    reader = nvml_memory.open_device_memory("5f2c")
    assert reader is not None

    assert reader.read() == (7 * _GIB, 7 * _GIB)
