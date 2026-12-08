"""Whole-device memory of an NVIDIA GPU from NVML, read without a CUDA context.

CUDA reports a device's free memory only through a context on that device,
and the runtime creates one on a device that has none: a few hundred MB of
the device's memory, held until the process exits. NVML, the library behind
``nvidia-smi``, reads the same counters without a context.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Any, Optional, Sequence

_LIBRARY_NAME = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
_CUDA_DRIVER_NAME = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
_NVML_SUCCESS = 0
_CUDA_SUCCESS = 0
# NVML names a GPU "GPU-<uuid>" and a MIG instance "MIG-<uuid>"; CUDA gives
# the bare UUID.
_UUID_PREFIXES = ("GPU-", "MIG-")
_NVML_LOAD_LOCK = threading.Lock()
_NVML_LIBRARY: Optional[Any] = None


def _configure_cfunc(
    fn: Any,
    *,
    argtypes: Optional[Sequence[Any]] = None,
    restype: Any = None,
) -> None:
    """Apply ctypes signatures to native functions without breaking test doubles."""
    if not (hasattr(fn, "argtypes") and hasattr(fn, "restype")):
        return
    if argtypes is not None:
        fn.argtypes = list(argtypes)
    if restype is not None:
        fn.restype = restype


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


_MEMORY_V2_VERSION = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)


class _CudaUuid(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


class NvmlMemoryError(RuntimeError):
    """An NVML memory query that did not succeed, with NVML's return code."""


class NvmlDeviceMemory:
    """One device's total and free memory, from NVML."""

    def __init__(self, library: Any, handle: ctypes.c_void_p) -> None:
        self._library = library
        self._handle = handle

    def read(self) -> tuple[int, int]:
        """Return the device's total and free bytes.

        The total leaves out the memory the driver reserves for itself,
        which no process can use; NVML's v2 query reports it apart from the
        memory in use. Total minus free is then the memory every process on
        the device holds.
        """
        info = _NvmlMemoryV2()
        info.version = _MEMORY_V2_VERSION
        code = self._library.nvmlDeviceGetMemoryInfo_v2(
            self._handle, ctypes.byref(info)
        )
        if code != _NVML_SUCCESS:
            raise NvmlMemoryError(f"nvmlDeviceGetMemoryInfo_v2 returned {code}")
        total = max(int(info.total) - int(info.reserved), 0)
        return total, min(int(info.free), total)


def open_device_memory(cuda_uuid: str) -> Optional[NvmlDeviceMemory]:
    """Return NVML's reader for the device CUDA knows by this UUID, or None.

    None when the host has no NVML, its NVML has no v2 memory query, or no
    device NVML lists has the UUID.
    """
    library = _load_library()
    if library is None:
        return None
    for name in _nvml_names(cuda_uuid):
        handle = ctypes.c_void_p()
        code = library.nvmlDeviceGetHandleByUUID(name.encode(), ctypes.byref(handle))
        if code == _NVML_SUCCESS:
            return NvmlDeviceMemory(library, handle)
    return None


def cuda_device_uuid(ordinal: int) -> Optional[str]:
    """Return the UUID the CUDA driver gives a device ordinal, or None.

    For torch whose device properties carry no UUID. The driver numbers
    devices as the CUDA runtime does, after CUDA_VISIBLE_DEVICES, and reads a
    device's UUID without a context. The result has CUDA's form, the UUID
    without NVML's prefix.
    """
    try:
        library = ctypes.CDLL(_CUDA_DRIVER_NAME)
    except OSError:
        return None
    # The v2 query names a MIG instance as the CUDA runtime does.
    cu_init = getattr(library, "cuInit", None)
    cu_device_get = getattr(library, "cuDeviceGet", None)
    get_uuid = getattr(library, "cuDeviceGetUuid_v2", None)
    if get_uuid is None:
        get_uuid = getattr(library, "cuDeviceGetUuid", None)
    if cu_init is None or cu_device_get is None or get_uuid is None:
        return None
    _configure_cfunc(cu_init, argtypes=[ctypes.c_uint], restype=ctypes.c_int)
    _configure_cfunc(
        cu_device_get,
        argtypes=[ctypes.POINTER(ctypes.c_int), ctypes.c_int],
        restype=ctypes.c_int,
    )
    _configure_cfunc(
        get_uuid,
        argtypes=[ctypes.POINTER(_CudaUuid), ctypes.c_int],
        restype=ctypes.c_int,
    )
    device = ctypes.c_int()
    uuid = _CudaUuid()
    status = cu_init(ctypes.c_uint(0))
    if status == _CUDA_SUCCESS:
        status = cu_device_get(ctypes.byref(device), ctypes.c_int(ordinal))
    if status == _CUDA_SUCCESS:
        status = get_uuid(ctypes.byref(uuid), device)
    if status != _CUDA_SUCCESS:
        return None
    digits = bytes(uuid.bytes).hex()
    groups = (digits[:8], digits[8:12], digits[12:16], digits[16:20], digits[20:])
    return "-".join(groups)


def _nvml_names(cuda_uuid: str) -> tuple[str, ...]:
    if cuda_uuid.startswith(_UUID_PREFIXES):
        return (cuda_uuid,)
    return tuple(prefix + cuda_uuid for prefix in _UUID_PREFIXES)


def _load_library() -> Optional[Any]:
    """Load and initialize NVML once per process, or return None when unavailable.

    NVML counts its initializations; the library stays initialized for the
    life of the process, as each reader may be used until then.
    """
    global _NVML_LIBRARY
    with _NVML_LOAD_LOCK:
        if _NVML_LIBRARY is not None:
            return _NVML_LIBRARY
        try:
            library = ctypes.CDLL(_LIBRARY_NAME)
        except OSError:
            return None
        nvml_init = getattr(library, "nvmlInit_v2", None)
        get_handle = getattr(library, "nvmlDeviceGetHandleByUUID", None)
        get_memory = getattr(library, "nvmlDeviceGetMemoryInfo_v2", None)
        if nvml_init is None or get_handle is None or get_memory is None:
            return None
        _configure_cfunc(nvml_init, argtypes=[], restype=ctypes.c_int)
        _configure_cfunc(
            get_handle,
            argtypes=[ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)],
            restype=ctypes.c_int,
        )
        _configure_cfunc(
            get_memory,
            argtypes=[ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)],
            restype=ctypes.c_int,
        )
        if nvml_init() != _NVML_SUCCESS:
            return None
        _NVML_LIBRARY = library
        return library


__all__ = [
    "NvmlDeviceMemory",
    "NvmlMemoryError",
    "cuda_device_uuid",
    "open_device_memory",
]
