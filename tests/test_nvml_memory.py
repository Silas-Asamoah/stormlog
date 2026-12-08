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


_CUDA_ERROR_INVALID_DEVICE = 101
_UUID_BYTES = bytes.fromhex("99648f90b323d69af526ac1a70977436")


class _FakeCudaDriver:
    """The CUDA driver calls that name a device, answering from fixed values."""

    def __init__(self, *, has_v2: bool = True, device_code: int = _SUCCESS) -> None:
        self.device_code = device_code
        self.ordinals: list[int] = []
        self.devices: list[int] = []
        if has_v2:
            self.cuDeviceGetUuid_v2 = self._get_uuid
        else:
            self.cuDeviceGetUuid = self._get_uuid

    def cuInit(self, _flags: Any) -> int:
        return _SUCCESS

    def cuDeviceGet(self, device: Any, ordinal: Any) -> int:
        self.ordinals.append(ordinal.value)
        if self.device_code != _SUCCESS:
            return self.device_code
        device._obj.value = 40 + ordinal.value
        return _SUCCESS

    def _get_uuid(self, uuid: Any, device: Any) -> int:
        self.devices.append(device.value)
        uuid._obj.bytes[:] = list(_UUID_BYTES)
        return _SUCCESS


def _use_driver(monkeypatch: pytest.MonkeyPatch, driver: _FakeCudaDriver) -> None:
    monkeypatch.setattr(nvml_memory.ctypes, "CDLL", lambda _name: driver)


@pytest.mark.parametrize("has_v2", [True, False])
def test_the_cuda_driver_names_a_device_as_cuda_does(
    monkeypatch: pytest.MonkeyPatch, has_v2: bool
) -> None:
    driver = _FakeCudaDriver(has_v2=has_v2)
    _use_driver(monkeypatch, driver)

    uuid = nvml_memory.cuda_device_uuid(1)

    assert uuid == "99648f90-b323-d69a-f526-ac1a70977436"
    assert driver.ordinals == [1]
    assert driver.devices == [41]


def test_no_driver_uuid_for_an_ordinal_the_driver_does_not_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_driver(monkeypatch, _FakeCudaDriver(device_code=_CUDA_ERROR_INVALID_DEVICE))

    assert nvml_memory.cuda_device_uuid(3) is None


def test_no_driver_uuid_without_the_cuda_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing(_name: str) -> Any:
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(nvml_memory.ctypes, "CDLL", _missing)

    assert nvml_memory.cuda_device_uuid(0) is None


def test_no_driver_uuid_when_driver_lacks_required_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _IncompleteDriver:
        def cuDeviceGetUuid_v2(self, _uuid: Any, _device: Any) -> int:
            return _SUCCESS

    monkeypatch.setattr(nvml_memory.ctypes, "CDLL", lambda _name: _IncompleteDriver())

    assert nvml_memory.cuda_device_uuid(0) is None


def test_nvml_library_initializes_once_across_open_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls = 0

    class _CountingNvml(_FakeNvml):
        def nvmlInit_v2(self) -> int:
            nonlocal init_calls
            init_calls += 1
            return _SUCCESS

    fake_nvml = _CountingNvml({"GPU-5f2c": 7, "GPU-9a1b": 8})
    cdll_calls = 0

    def _fake_cdll(_name: str) -> _CountingNvml:
        nonlocal cdll_calls
        cdll_calls += 1
        return fake_nvml

    monkeypatch.setattr(nvml_memory, "_NVML_LIBRARY", None)
    monkeypatch.setattr(nvml_memory.ctypes, "CDLL", _fake_cdll)

    first = nvml_memory.open_device_memory("5f2c")
    second = nvml_memory.open_device_memory("9a1b")

    assert first is not None
    assert second is not None
    assert cdll_calls == 1
    assert init_calls == 1
